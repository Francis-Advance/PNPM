"""PSG sleep-stage validation with participant-level five-fold SVM evaluation."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import linalg, signal, spatial
from threadpoolctl import threadpool_limits
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from read_edf import read_edf_signal


DATA_ROOT = Path(__file__).resolve().parent / "data" / "PSG"
OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs" / "psg_staging"
FS = 100.0
EPOCH_SECONDS = 30
SOURCE_CHANNELS = ("C4-M1", "E1-M2", "E2-M2", "Chin1-Chin2")
EYE_CHANNELS = ("E1-M2", "E2-M2")
UNKNOWN_LABELS = {"unknown", "9", "l"}
STAGE_TO_ID = {"wake": 0, "n1": 1, "n2": 2, "n3": 3, "rem": 4, "unknown": 5}
N_SPLITS = 5
RANDOM_STATE = 42
SVM_KERNEL = "rbf"
SVM_C = 1.0
SVM_GAMMA = "scale"
AR_ORDER = 10
SAMPLE_ENTROPY_MAX_POINTS = 600

RELATIVE_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "sigma": (12.0, 16.0),
    "beta": (13.0, 30.0),
}
TOTAL_BAND = (0.5, 30.0)
AUTOCORR_LAGS = (1, 2, 5)
COHORT_METRIC_GROUPS = ("overall", "nns", "nar")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SVM baseline for PSG sleep-stage prediction with selected input channels."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="Directory containing PSG EDF and sleep-stage TXT files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to outputs/psg_staging/<channels> beside this script.",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        choices=SOURCE_CHANNELS,
        default=["C4-M1"],
        metavar="CHANNEL",
        help="EDF channels: C4-M1 (default), E1-M2, E2-M2, Chin1-Chin2. "
             "Selecting both eye channels uses their E1-E2 difference.",
    )
    parser.add_argument("--fs", type=float, default=FS, help="Resampling rate in Hz (default: 100).")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--kernel", choices=["linear", "poly", "rbf", "sigmoid"], default=SVM_KERNEL)
    parser.add_argument("--c", type=float, default=SVM_C)
    parser.add_argument("--gamma", default=SVM_GAMMA)
    parser.add_argument("--cache-size", type=float, default=2048.0, help="SVC kernel cache in MB (default: 2048)")
    parser.add_argument("--feature-workers", type=int, default=1, help="Subject feature-extraction processes (default: 1)")
    parser.add_argument("--ar-order", type=int, default=AR_ORDER)
    parser.add_argument(
        "--sample-entropy-max-points",
        type=int,
        default=SAMPLE_ENTROPY_MAX_POINTS,
        help="Downsample long signals before sample entropy to keep runtime manageable.",
    )
    args = parser.parse_args()
    args.channels = list(dict.fromkeys(args.channels))
    if not math.isfinite(args.fs) or args.fs <= 98:
        parser.error("--fs must be greater than 98 Hz for the 49 Hz low-pass cutoff")
    if args.feature_workers < 1:
        parser.error("--feature-workers must be positive")
    if not math.isfinite(args.cache_size) or args.cache_size <= 0:
        parser.error("--cache-size must be finite and positive")
    return args


def default_output_dir(channels: list[str]) -> Path:
    """Return a channel-specific default so experiments never overwrite one another."""
    return OUTPUT_ROOT / "__".join(channels)


def list_subjects(data_root: Path) -> list[Path]:
    subjects = []
    for edf_path in sorted(data_root.glob("*-P.edf")):
        if edf_path.name[:3] in {"nns", "nar"}:
            if label_path_for(edf_path).is_file():
                subjects.append(edf_path)
            else:
                print(f"Skipping {edf_path.name}: missing sleep-stage TXT")
    if not subjects:
        raise FileNotFoundError(f"No PSG EDF/TXT pairs found under {data_root}")
    return subjects


def subject_id(edf_path: Path) -> str:
    return edf_path.stem.removesuffix("-P")


def label_path_for(edf_path: Path) -> Path:
    return edf_path.with_name(edf_path.stem + "-sleep_stages.txt")


def cohort_of(subject: str) -> str:
    return subject[:3]


def make_balanced_subject_folds(
    subjects: list[Path], n_splits: int, random_state: int
) -> list[list[str]]:
    rng = np.random.default_rng(random_state)
    by_cohort: dict[str, list[str]] = {"nns": [], "nar": []}
    for edf_path in subjects:
        sid = subject_id(edf_path)
        by_cohort[cohort_of(sid)].append(sid)

    folds = [[] for _ in range(n_splits)]
    for cohort_subjects in by_cohort.values():
        shuffled = np.array(cohort_subjects, dtype=object)
        rng.shuffle(shuffled)
        for fold_idx, part in enumerate(np.array_split(shuffled, n_splits)):
            folds[fold_idx].extend(part.tolist())

    return [sorted(fold) for fold in folds]


def safe_signal(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def safe_divide(numerator: float, denominator: float) -> float:
    if abs(denominator) < 1e-12:
        return 0.0
    return float(numerator / denominator)


def parse_gamma_value(value: str) -> str | float:
    if value in {"scale", "auto"}:
        return value
    return float(value)


def time_domain_features(x: np.ndarray) -> dict[str, float]:
    diff = np.diff(x)
    sign_changes = np.diff(np.signbit(x))
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "var": float(np.var(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
        "rms": float(np.sqrt(np.mean(x**2))),
        "line_length": float(np.sum(np.abs(diff))),
        "zero_crossing_rate": float(np.mean(sign_changes != 0)),
    }


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    # NumPy < 2.0 exposes the same integration rule as trapz.
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(psd[mask], freqs[mask]))


def frequency_domain_features(x: np.ndarray, fs: float) -> dict[str, float]:
    nperseg = min(512, x.size)
    freqs, psd = signal.welch(x, fs=fs, nperseg=nperseg)
    total_low, total_high = TOTAL_BAND
    total_mask = (freqs >= total_low) & (freqs <= total_high)
    total_power = band_power(freqs, psd, total_low, total_high)

    features: dict[str, float] = {}
    for band_name, (low, high) in RELATIVE_BANDS.items():
        features[f"relative_{band_name}_power"] = safe_divide(
            band_power(freqs, psd, low, high), total_power
        )

    if not np.any(total_mask) or total_power <= 0:
        features.update(
            {
                "dominant_frequency": 0.0,
                "spectral_entropy": 0.0,
                "spectral_centroid": 0.0,
            }
        )
        return features

    freqs_band = freqs[total_mask]
    psd_band = psd[total_mask]
    psd_sum = float(np.sum(psd_band))
    probs = psd_band / max(psd_sum, 1e-12)

    features["dominant_frequency"] = float(freqs_band[np.argmax(psd_band)])
    features["spectral_entropy"] = float(
        -np.sum(probs * np.log2(probs + 1e-12)) / np.log2(probs.size)
    )
    features["spectral_centroid"] = safe_divide(
        float(np.sum(freqs_band * psd_band)), psd_sum
    )
    return features


def downsample_for_entropy(x: np.ndarray, max_points: int) -> np.ndarray:
    if x.size <= max_points:
        return x
    indices = np.linspace(0, x.size - 1, max_points).astype(int)
    return x[indices]


def embed_signal(x: np.ndarray, order: int) -> np.ndarray:
    if x.size < order:
        return np.empty((0, order))
    return np.lib.stride_tricks.sliding_window_view(x, order)


def sample_entropy(x: np.ndarray, order: int = 2, max_points: int = 600) -> float:
    x = downsample_for_entropy(x, max_points)
    std = float(np.std(x))
    if x.size <= order + 1 or std < 1e-12:
        return 0.0

    tolerance = 0.2 * std
    embedded_m = embed_signal(x, order)
    embedded_m1 = embed_signal(x, order + 1)
    if embedded_m.size == 0 or embedded_m1.size == 0:
        return 0.0

    tree_m = spatial.cKDTree(embedded_m)
    tree_m1 = spatial.cKDTree(embedded_m1)
    count_m = len(tree_m.query_pairs(tolerance, p=np.inf))
    count_m1 = len(tree_m1.query_pairs(tolerance, p=np.inf))

    return float(-np.log((count_m1 + 1.0) / (count_m + 1.0)))


def permutation_entropy(x: np.ndarray, order: int = 3, delay: int = 1) -> float:
    span = (order - 1) * delay + 1
    if x.size < span:
        return 0.0

    windows = np.column_stack([x[i : x.size - span + i + 1] for i in range(0, span, delay)])
    patterns = np.argsort(windows, axis=1)
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    probs = counts / counts.sum()
    entropy = -np.sum(probs * np.log2(probs))
    return float(entropy / np.log2(math.factorial(order)))


def autocorrelation(x: np.ndarray, lag: int) -> float:
    centered = x - np.mean(x)
    denom = float(np.dot(centered, centered))
    if lag >= centered.size or denom < 1e-12:
        return 0.0
    return safe_divide(float(np.dot(centered[:-lag], centered[lag:])), denom)


def teager_energy_features(x: np.ndarray) -> dict[str, float]:
    if x.size < 3:
        teo = np.array([0.0])
    else:
        teo = x[1:-1] ** 2 - x[:-2] * x[2:]
    return {
        "teo_mean": float(np.mean(teo)),
        "teo_std": float(np.std(teo)),
        "teo_rms": float(np.sqrt(np.mean(teo**2))),
    }


def ar_coefficients(x: np.ndarray, order: int) -> dict[str, float]:
    centered = x - np.mean(x)
    if centered.size <= order or np.std(centered) < 1e-12:
        coeffs = np.zeros(order)
    else:
        autocov = np.correlate(centered, centered, mode="full")[centered.size - 1 :]
        autocov = autocov[: order + 1] / centered.size
        matrix = linalg.toeplitz(autocov[:-1])
        rhs = autocov[1:]
        try:
            coeffs = linalg.solve(matrix, rhs, assume_a="sym")
        except linalg.LinAlgError:
            coeffs = np.zeros(order)
    return {f"ar_coef_{idx + 1}": float(value) for idx, value in enumerate(coeffs)}


def nonlinear_dynamic_features(
    x: np.ndarray, ar_order: int, sample_entropy_max_points: int
) -> dict[str, float]:
    features = {
        "sample_entropy": sample_entropy(x, max_points=sample_entropy_max_points),
        "permutation_entropy": permutation_entropy(x),
    }
    for lag in AUTOCORR_LAGS:
        features[f"autocorr_lag{lag}"] = autocorrelation(x, lag)
    features.update(teager_energy_features(x))
    features.update(ar_coefficients(x, ar_order))
    return features


def extract_epoch_features(
    epoch_x: np.ndarray,
    channel_names: list[str],
    fs: float,
    ar_order: int,
    sample_entropy_max_points: int,
) -> dict[str, float]:
    features: dict[str, float] = {}
    for channel_idx, channel_name in enumerate(channel_names):
        prefix = str(channel_name).lower()
        x = safe_signal(epoch_x[channel_idx])
        channel_features = {}
        channel_features.update(time_domain_features(x))
        channel_features.update(frequency_domain_features(x, fs))
        channel_features.update(
            nonlinear_dynamic_features(x, ar_order, sample_entropy_max_points)
        )
        for name, value in channel_features.items():
            features[f"{prefix}_{name}"] = value
    return features


def normalize_label(label, unknown_set):
    raw = label
    label = (label or "").strip().lower()
    if label in unknown_set:
        return "unknown"
    if label in ("wake", "w", "0"):
        return "wake"
    if label in ("n1", "nrem1", "1"):
        return "n1"
    if label in ("n2", "nrem2", "2"):
        return "n2"
    if label in ("n3", "nrem3", "3"):
        return "n3"
    if label in ("rem", "r", "4", "5"):
        return "rem"
    raise ValueError(f"Unrecognized sleep stage label: {raw!r}")


def read_psg_epochs(edf_path: Path, label_path: Path, selected_channels: list[str], fs: float):
    # Step 1. Read selected EDF channels at a common sampling rate.
    try:
        _, fs_in, channel_names, signals = read_edf_signal(edf_path, selected_channels, encoding="utf8")
    except UnicodeError:
        _, fs_in, channel_names, signals = read_edf_signal(edf_path, selected_channels, encoding="latin1")

    # Step 2. Filter, resample and standardize each full recording.
    high_b, high_a = signal.butter(5, 0.2 / (0.5 * fs_in), btype="highpass")
    low_b, low_a = signal.butter(5, 49 / (0.5 * fs_in), btype="lowpass")
    ratio = Fraction(fs / fs_in).limit_denominator(2000)
    filtered = {}
    for name, channel in zip(channel_names, signals):
        channel = signal.filtfilt(high_b, high_a, channel)
        channel = signal.filtfilt(low_b, low_a, channel)
        if abs(fs_in - fs) >= 1e-6:
            channel = signal.resample_poly(channel, ratio.numerator, ratio.denominator)
        filtered[name] = channel
    del signals

    input_channels = list(selected_channels)
    left, right = EYE_CHANNELS
    if left in filtered and right in filtered:
        filtered["E1-E2"] = filtered[left] - filtered[right]
        input_channels[input_channels.index(left)] = "E1-E2"
        input_channels.remove(right)
    data = np.vstack([filtered[name] for name in input_channels])
    data = (data - data.mean(axis=-1, keepdims=True)) / np.maximum(
        data.std(axis=-1, keepdims=True), 1e-8
    )

    # Step 3. Align labels by their original EDF epoch indices.
    with label_path.open(encoding="utf-8", errors="ignore") as file:
        labels = [STAGE_TO_ID[normalize_label(line, UNKNOWN_LABELS)] for line in file if line.strip()]
    if not labels:
        raise ValueError(f"Label file is empty: {label_path}")
    samples_per_epoch = int(EPOCH_SECONDS * fs)
    n_epochs = min(len(labels), data.shape[1] // samples_per_epoch)
    epochs = data[:, :n_epochs * samples_per_epoch].reshape(len(input_channels), n_epochs, samples_per_epoch)
    return epochs, labels[:n_epochs], input_channels


def extract_subject_features(
    edf_path: Path, selected_channels: list[str], fs: float,
    ar_order: int, sample_entropy_max_points: int,
) -> tuple[list[dict], list[str] | None]:
    sid = subject_id(edf_path)
    label_path = label_path_for(edf_path)

    rows = []
    feature_names = None
    with threadpool_limits(limits=1):
        epochs, labels, input_channels = read_psg_epochs(edf_path, label_path, selected_channels, fs)
        for epoch_index, label in enumerate(labels):
            if label == STAGE_TO_ID["unknown"]:
                continue
            # Match the float32 signal precision used by the previous segment files.
            epoch_x = epochs[:, epoch_index, :].astype(np.float32)
            epoch_features = extract_epoch_features(
                epoch_x, input_channels, fs, ar_order, sample_entropy_max_points,
            )
            if feature_names is None:
                feature_names = list(epoch_features)
            rows.append({"subject_id": sid, "cohort": cohort_of(sid),
                         "edf_file": edf_path.name, "epoch_index": epoch_index,
                         "label": label, **epoch_features})
    return rows, feature_names


def load_dataset(
    subjects: list[Path], selected_channels: list[str], fs: float,
    ar_order: int, sample_entropy_max_points: int,
    feature_workers: int = 1,
) -> tuple[pd.DataFrame, list[str]]:
    print("\nLoading epochs and extracting features...", flush=True)
    worker_args = (selected_channels, fs, ar_order, sample_entropy_max_points)
    results = [None] * len(subjects)

    def record(index, result, completed):
        results[index] = result
        print(f"  [{completed:03d}/{len(subjects):03d}] {subject_id(subjects[index])}: "
              f"valid_epochs={len(result[0])}", flush=True)

    if feature_workers == 1:
        for index, edf_path in enumerate(subjects):
            record(index, extract_subject_features(edf_path, *worker_args), index + 1)
    else:
        # Spawn children with one numerical thread per process.
        variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        previous = {name: os.environ.get(name) for name in variables}
        try:
            for name in variables:
                os.environ[name] = "1"
            with ProcessPoolExecutor(max_workers=feature_workers,
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = {pool.submit(extract_subject_features, subject, *worker_args): index
                           for index, subject in enumerate(subjects)}
                for completed, future in enumerate(as_completed(futures), start=1):
                    record(futures[future], future.result(), completed)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    # Completion order must never affect training data or fold results.
    rows = []
    feature_names = None
    for subject_rows, names in results:
        if names is not None:
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise ValueError("Inconsistent feature columns between subjects")
        rows.extend(subject_rows)
    if not rows or feature_names is None:
        raise RuntimeError("No valid epochs were loaded.")
    print(f"Finished feature extraction: epochs={len(rows)}, features={len(feature_names)}", flush=True)
    return pd.DataFrame(rows), feature_names


def metric_row(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute requested OVR metrics; Sens, Spec, F1, and AUC are macro averages."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    sensitivity = []
    specificity = []
    for class_idx in range(labels.size):
        tp = cm[class_idx, class_idx]
        fn = cm[class_idx, :].sum() - tp
        fp = cm[:, class_idx].sum() - tp
        tn = total - tp - fn - fp
        sensitivity.append(tp / (tp + fn) if tp + fn else 0.0)
        specificity.append(tn / (tn + fp) if tn + fp else 0.0)

    row = {
        "ACC": accuracy_score(y_true, y_pred),
        "Sens": float(np.mean(sensitivity)),
        "Spec": float(np.mean(specificity)),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    if scores is not None:
        aucs = []
        for class_idx, label in enumerate(labels):
            y_binary = y_true == label
            if np.unique(y_binary).size == 2:
                aucs.append(roc_auc_score(y_binary, scores[:, class_idx]))
        row["AUC"] = float(np.mean(aucs)) if aucs else float("nan")
    else:
        row["AUC"] = float("nan")
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for label, score in zip(labels, per_class_f1):
        row[f"class_{label}_F1"] = score
    return row


def save_cohort_metrics(
    oof: pd.DataFrame, labels: np.ndarray, output_dir: Path
) -> pd.DataFrame:
    """Save required OOF metrics and confusion matrices by cohort."""
    cohort_output_dir = output_dir / "cohort_metrics"
    cohort_output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, float | int | str]] = []

    for group in COHORT_METRIC_GROUPS:
        part = oof if group == "overall" else oof[oof["cohort"] == group]
        if part.empty:
            raise ValueError(f"No OOF predictions found for group: {group}")

        y_true = part["label"].to_numpy()
        y_pred = part["pred_label"].to_numpy()
        scores = part[[f"score_{label}" for label in labels]].to_numpy()
        row: dict[str, float | int | str] = {
            "group": group,
            **metric_row(y_true, y_pred, labels, scores),
        }
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            cohort_output_dir / f"{group}_confusion_matrix.csv"
        )

        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(cohort_output_dir / "metrics_summary.csv", index=False)

    return metrics


def run_cross_validation(
    data: pd.DataFrame,
    feature_names: list[str],
    folds: list[list[str]],
    output_dir: Path,
    random_state: int,
    kernel: str,
    c: float,
    gamma: str | float,
    cache_size: float = 2048.0,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    labels = np.array(sorted(data["label"].unique()))
    x_all = data[feature_names].to_numpy(dtype=np.float32)
    y_all = data["label"].to_numpy()
    subject_all = data["subject_id"].to_numpy()

    fold_metrics: list[dict[str, float]] = []
    oof_pred = np.full(y_all.shape, fill_value=-1, dtype=int)
    oof_scores = np.zeros((y_all.size, labels.size), dtype=np.float64)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    for fold_idx, test_subjects in enumerate(folds, start=1):
        print(f"\nStarting fold {fold_idx}/{len(folds)}...")
        test_subjects_set = set(test_subjects)
        test_mask = np.array([sid in test_subjects_set for sid in subject_all])
        train_mask = ~test_mask

        print(
            f"  train_subjects={len(set(subject_all[train_mask]))}, "
            f"test_subjects={len(test_subjects)}, "
            f"train_epochs={int(train_mask.sum())}, "
            f"test_epochs={int(test_mask.sum())}",
            flush=True,
        )

        clf = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel=kernel,
                        cache_size=cache_size,
                        C=c,
                        gamma=gamma,
                        class_weight="balanced",
                        probability=False,
                        random_state=random_state + fold_idx,
                    ),
                ),
            ]
        )
        print(
            f"  Training SVM kernel={kernel}, C={c}, gamma={gamma}, cache_size={cache_size} MB...",
            flush=True,
        )
        clf.fit(x_all[train_mask], y_all[train_mask])

        print("  Predicting test epochs...", flush=True)
        pred = clf.predict(x_all[test_mask])
        decision_scores = clf.decision_function(x_all[test_mask])
        if decision_scores.ndim == 1:
            decision_scores = np.column_stack((-decision_scores, decision_scores))
        for score_idx, label in enumerate(clf.classes_):
            oof_scores[test_mask, np.where(labels == label)[0][0]] = decision_scores[:, score_idx]
        oof_pred[test_mask] = pred

        model_path = model_dir / f"fold_{fold_idx}_svm.joblib"
        joblib.dump(clf, model_path)
        print(f"  Saved model: {model_path}", flush=True)

        row = metric_row(y_all[test_mask], pred, labels, oof_scores[test_mask])
        row["fold"] = fold_idx
        row["n_train_subjects"] = int(len(set(subject_all[train_mask])))
        row["n_test_subjects"] = int(len(test_subjects))
        row["n_train_epochs"] = int(train_mask.sum())
        row["n_test_epochs"] = int(test_mask.sum())
        row["test_nns_subjects"] = int(sum(sid.startswith("nns") for sid in test_subjects))
        row["test_nar_subjects"] = int(sum(sid.startswith("nar") for sid in test_subjects))
        fold_metrics.append(row)
        print(
            f"  Fold {fold_idx} done: "
            f"ACC={row['ACC']:.4f}, Sens={row['Sens']:.4f}, "
            f"F1={row['F1']:.4f}, AUC={row['AUC']:.4f}",
            flush=True,
        )

    oof = data[["subject_id", "cohort", "edf_file", "epoch_index", "label"]].copy()
    oof["pred_label"] = oof_pred
    for class_idx, label in enumerate(labels):
        oof[f"score_{label}"] = oof_scores[:, class_idx]

    return pd.DataFrame(fold_metrics), oof, y_all, labels


def save_results(
    output_dir: Path,
    oof: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving results to {output_dir}...")

    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    cohort_metrics = save_cohort_metrics(oof, labels, output_dir)

    print("Results saved.")
    print(f"Output directory: {output_dir}")
    print("\nOOF metrics by group:")
    for _, row in cohort_metrics.iterrows():
        print(
            f"  {str(row['group']).upper()}: "
            f"ACC={row['ACC']:.4f}, Sens={row['Sens']:.4f}, "
            f"Spec={row['Spec']:.4f}, F1={row['F1']:.4f}, "
            f"kappa={row['kappa']:.4f}, AUC={row['AUC']:.4f}"
        )


def main() -> None:
    # Step 1. Read settings and find paired PSG recordings.
    args = parse_args()
    gamma = parse_gamma_value(args.gamma)
    args.output_dir = args.output_dir or default_output_dir(args.channels)

    print("PSG SVM sleep-stage baseline")
    print(f"Data root: {args.data_root}")
    print(f"Output dir: {args.output_dir}")
    print(f"Input channels: {', '.join(args.channels)}")
    print(f"Sampling rate: {args.fs} Hz")
    print(f"Random state: {args.random_state}")
    print(f"SVM kernel: {args.kernel}")
    print(f"SVM C: {args.c}")
    print(f"SVM gamma: {gamma}")
    print(f"SVM kernel cache: {args.cache_size} MB")
    print(f"Feature workers: {args.feature_workers}")

    print("\nScanning PSG recordings...")
    subjects = list_subjects(args.data_root)
    print(f"Paired recordings: {len(subjects)}")

    # Step 2. Extract features from valid 30-second epochs.
    data, feature_names = load_dataset(
        subjects,
        selected_channels=args.channels,
        fs=args.fs,
        ar_order=args.ar_order,
        sample_entropy_max_points=args.sample_entropy_max_points,
        feature_workers=args.feature_workers,
    )
    # Step 3. Assign participants with valid epochs to folds and evaluate the SVM.
    included_ids = set(data["subject_id"])
    included = [edf_path for edf_path in subjects if subject_id(edf_path) in included_ids]
    if len(included) < args.n_splits:
        raise ValueError(f"Need at least {args.n_splits} participants with valid epochs")
    folds = make_balanced_subject_folds(included, args.n_splits, args.random_state)
    print(f"Included participants: {len(included)}")
    for fold_idx, fold_subjects in enumerate(folds, start=1):
        n_nns = sum(sid.startswith("nns") for sid in fold_subjects)
        n_nar = sum(sid.startswith("nar") for sid in fold_subjects)
        print(f"Fold {fold_idx}: nns={n_nns}, nar={n_nar}, total={len(fold_subjects)}")

    fold_metrics, oof, y_true, labels = run_cross_validation(
        data,
        feature_names,
        folds,
        output_dir=args.output_dir,
        random_state=args.random_state,
        kernel=args.kernel,
        c=args.c,
        gamma=gamma,
        cache_size=args.cache_size,
    )
    # Step 4. Save predictions, metrics, folds and run settings.
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame([
        {"subject_id": sid, "fold": index}
        for index, fold in enumerate(folds, start=1) for sid in fold
    ]).to_csv(args.output_dir / "subject_folds.csv", index=False)
    (args.output_dir / "feature_names.txt").write_text("\n".join(feature_names) + "\n", encoding="utf-8")
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(feature_count=len(feature_names), included_subjects=data["subject_id"].nunique(),
                    valid_epochs=len(data), validation="participant-level five-fold by default")
    (args.output_dir / "run_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    save_results(
        args.output_dir,
        oof,
        labels,
    )


if __name__ == "__main__":
    main()
