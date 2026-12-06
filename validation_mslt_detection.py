#!/usr/bin/env python3
"""Direct raw-signal MSLT narcolepsy detection with stratified five-fold CV.

The implementation intentionally does not consume MSLT sleep-stage TXT files.
Unknown stage labels therefore cannot leak into the diagnostic classifier.
EDF input channels are selected with ``--channels``; selecting both E1-M2 and
E2-M2 automatically creates their E1-E2 bipolar difference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.spatial import cKDTree
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_FS = 100
# Use one fixed 10-minute window for every nap so recordings remain comparable
# while retaining the final nap of subjects whose EDF ends before 15 minutes.
NAP_SECONDS = 10 * 60
DEFAULT_CHANNELS = ("C4-M1", "E1-M2", "E2-M2")
EOG_PAIR = ("E1-M2", "E2-M2")
FEATURE_NAMES = (
    "rel_delta",
    "rel_theta",
    "rel_alpha",
    "rel_beta",
    "sample_entropy",
    "permutation_entropy",
    "teager_rms",
    "rms",
)
DEFAULT_EDF_DIR = Path(__file__).resolve().parent / "data" / "MSLT"
DEFAULT_PARTICIPANTS_CSV = DEFAULT_EDF_DIR.parent / "participants.csv"
N_SPLITS = 5
RANDOM_STATE = 5


@dataclass(frozen=True)
class EdfSignal:
    label: str
    physical_min: float
    physical_max: float
    digital_min: float
    digital_max: float
    samples_per_record: int
    start_in_record: int


@dataclass(frozen=True)
class EdfHeader:
    path: Path
    start_time: str
    header_bytes: int
    record_duration: float
    n_records: int
    samples_per_record_total: int
    signals: dict[str, EdfSignal]


@dataclass(frozen=True)
class InputSignal:
    """One model input signal, possibly derived from two EDF channels."""

    name: str
    source_channels: tuple[str, ...]


def text_field(raw: bytes) -> str:
    return raw.decode("latin-1", errors="replace").strip()


def parse_int(raw: bytes, name: str) -> int:
    value = text_field(raw)
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid EDF {name}: {value!r}") from exc


def parse_float(raw: bytes, name: str) -> float:
    value = text_field(raw)
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid EDF {name}: {value!r}") from exc


def normalized_channel_name(name: str) -> str:
    return "".join(name.upper().split())


def channel_feature_prefix(name: str) -> str:
    """Make a stable, CSV-friendly feature prefix from an EDF channel label."""
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def make_input_signals(channel_names: list[str]) -> tuple[InputSignal, ...]:
    """Build selected raw inputs and the optional E1-E2 bipolar EOG input.

    Selecting both E1-M2 and E2-M2 produces a single E1-E2 signal.  Selecting
    either channel on its own retains that raw channel as an independent input.
    """
    selected: list[str] = []
    for channel in channel_names:
        normalized = normalized_channel_name(channel)
        if normalized and normalized not in selected:
            selected.append(normalized)
    if not selected:
        raise ValueError("at least one EDF channel must be selected")

    use_eog_difference = all(channel in selected for channel in EOG_PAIR)
    inputs: list[InputSignal] = []
    for channel in selected:
        if use_eog_difference and channel == EOG_PAIR[0]:
            inputs.append(InputSignal("E1-E2", EOG_PAIR))
        elif use_eog_difference and channel == EOG_PAIR[1]:
            continue
        else:
            inputs.append(InputSignal(channel, (channel,)))
    return tuple(inputs)


def input_feature_names(input_signals: tuple[InputSignal, ...]) -> list[str]:
    return [
        f"{channel_feature_prefix(input_signal.name)}_{feature_name}"
        for input_signal in input_signals
        for feature_name in FEATURE_NAMES
    ]


def parse_edf_header(path: Path) -> EdfHeader:
    with path.open("rb") as handle:
        fixed = handle.read(256)
        if len(fixed) != 256:
            raise ValueError("EDF fixed header is incomplete")
        header_bytes = parse_int(fixed[184:192], "header bytes")
        declared_records = parse_int(fixed[236:244], "record count")
        record_duration = parse_float(fixed[244:252], "record duration")
        n_signals = parse_int(fixed[252:256], "signal count")
        variable = handle.read(header_bytes - 256)

    if record_duration <= 0 or n_signals <= 0:
        raise ValueError("EDF record duration or signal count is invalid")

    widths = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)
    expected_length = n_signals * sum(widths)
    if len(variable) < expected_length:
        raise ValueError("EDF signal header is incomplete")

    fields: list[list[bytes]] = []
    cursor = 0
    for width in widths:
        block = variable[cursor : cursor + width * n_signals]
        fields.append([block[index * width : (index + 1) * width] for index in range(n_signals)])
        cursor += width * n_signals

    labels = [normalized_channel_name(text_field(value)) for value in fields[0]]
    physical_min = [parse_float(value, "physical min") for value in fields[3]]
    physical_max = [parse_float(value, "physical max") for value in fields[4]]
    digital_min = [parse_float(value, "digital min") for value in fields[5]]
    digital_max = [parse_float(value, "digital max") for value in fields[6]]
    samples = [parse_int(value, "samples per record") for value in fields[8]]

    bytes_per_record = 2 * sum(samples)
    file_records = (path.stat().st_size - header_bytes) // bytes_per_record
    n_records = file_records if declared_records < 0 else min(declared_records, file_records)
    if n_records <= 0:
        raise ValueError("EDF contains no complete data records")

    signals: dict[str, EdfSignal] = {}
    offset = 0
    for index, label in enumerate(labels):
        signals[label] = EdfSignal(
            label=label,
            physical_min=physical_min[index],
            physical_max=physical_max[index],
            digital_min=digital_min[index],
            digital_max=digital_max[index],
            samples_per_record=samples[index],
            start_in_record=offset,
        )
        offset += samples[index]

    return EdfHeader(
        path=path,
        start_time=text_field(fixed[176:184]),
        header_bytes=header_bytes,
        record_duration=record_duration,
        n_records=n_records,
        samples_per_record_total=sum(samples),
        signals=signals,
    )


def seconds_from_edf_start(edf_start_time: str, nap_time: str) -> float:
    start = datetime.strptime(edf_start_time, "%H.%M.%S")
    nap = datetime.strptime(nap_time, "%H:%M:%S")
    delta = (nap - start).total_seconds()
    if delta < -12 * 60 * 60:
        delta += 24 * 60 * 60
    return delta


def read_channel_window(header: EdfHeader, channel_name: str, start_seconds: float) -> tuple[np.ndarray, float]:
    channel = header.signals[channel_name]
    source_fs = channel.samples_per_record / header.record_duration
    required_samples = round(NAP_SECONDS * source_fs)
    first_record = int(math.floor(start_seconds / header.record_duration))
    seconds_into_record = start_seconds - first_record * header.record_duration
    sample_offset = round(seconds_into_record * source_fs)
    records_needed = math.ceil((sample_offset + required_samples) / channel.samples_per_record)
    last_record_exclusive = first_record + records_needed

    if first_record < 0 or last_record_exclusive > header.n_records:
        available_seconds = header.n_records * header.record_duration - start_seconds
        raise ValueError(f"less than {NAP_SECONDS}s available (available {available_seconds:.1f}s)")

    mapped = np.memmap(
        header.path,
        mode="r",
        dtype="<i2",
        offset=header.header_bytes,
        shape=(header.n_records, header.samples_per_record_total),
    )
    start = channel.start_in_record
    end = start + channel.samples_per_record
    digital = np.asarray(mapped[first_record:last_record_exclusive, start:end], dtype=np.float64).reshape(-1)
    del mapped
    digital = digital[sample_offset : sample_offset + required_samples]

    scale = (channel.physical_max - channel.physical_min) / (channel.digital_max - channel.digital_min)
    physical = (digital - channel.digital_min) * scale + channel.physical_min
    return physical, source_fs


def filter_and_resample(values: np.ndarray, source_fs: float) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError("non-finite samples")
    sos = signal.butter(4, (0.2, 45), btype="bandpass", fs=source_fs, output="sos")
    filtered = signal.sosfiltfilt(sos, values)
    # Polyphase resampling includes low-pass anti-alias filtering.
    ratio = Fraction(TARGET_FS / source_fs).limit_denominator(1000)
    resampled = signal.resample_poly(filtered, ratio.numerator, ratio.denominator)
    target_samples = TARGET_FS * NAP_SECONDS
    if len(resampled) != target_samples:
        resampled = signal.resample(resampled, target_samples)
    return resampled


def relative_band_power(values: np.ndarray, low: float, high: float) -> float:
    frequencies, power = signal.welch(values, fs=TARGET_FS, nperseg=min(256, len(values)), detrend="constant")
    total_mask = (frequencies >= 0.3) & (frequencies <= 35)
    band_mask = (frequencies >= low) & (frequencies < high)
    total = np.trapz(power[total_mask], frequencies[total_mask])
    band = np.trapz(power[band_mask], frequencies[band_mask])
    return float(band / total) if total > 0 else 0.0


def sample_entropy(values: np.ndarray) -> float:
    """Sample entropy with m=2, r=0.2*SD on a 1 Hz decimation."""
    reduced = values[::100]
    deviation = float(np.std(reduced))
    if deviation == 0 or len(reduced) < 10:
        return 0.0
    radius = 0.2 * deviation

    def match_count(order: int) -> float:
        vectors = np.lib.stride_tricks.sliding_window_view(reduced, order)
        tree = cKDTree(vectors)
        counts = tree.query_ball_point(vectors, radius, p=np.inf, return_length=True)
        return float(np.sum(counts - 1))

    count_m = match_count(2)
    count_m1 = match_count(3)
    if count_m <= 0 or count_m1 <= 0:
        return float("nan")
    return float(-np.log(count_m1 / count_m))


def permutation_entropy(values: np.ndarray, order: int = 3) -> float:
    reduced = values[::100]
    patterns = np.lib.stride_tricks.sliding_window_view(reduced, order)
    if len(patterns) == 0:
        return float("nan")
    ranks = np.argsort(patterns, axis=1, kind="stable")
    _, counts = np.unique(ranks, axis=0, return_counts=True)
    probabilities = counts / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / np.log(math.factorial(order)))


def teager_rms(values: np.ndarray) -> float:
    kernel = np.ones(20, dtype=float) / 20
    smoothed = np.convolve(values, kernel, mode="same")
    teo = smoothed[1:-1] ** 2 - smoothed[:-2] * smoothed[2:]
    return float(np.sqrt(np.mean(teo**2)))


def signal_features(values: np.ndarray) -> dict[str, float]:
    """Compute the same time-frequency and complexity features for one input."""
    return {
        "rel_delta": relative_band_power(values, 0.3, 4),
        "rel_theta": relative_band_power(values, 4, 8),
        "rel_alpha": relative_band_power(values, 8, 12),
        "rel_beta": relative_band_power(values, 12, 30),
        "sample_entropy": sample_entropy(values),
        "permutation_entropy": permutation_entropy(values),
        "teager_rms": teager_rms(values),
        "rms": float(np.sqrt(np.mean(values**2))),
    }


def nap_feature_row(input_values: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute one fixed-length feature vector for every selected input signal."""
    return {
        f"{channel_feature_prefix(name)}_{feature_name}": value
        for name, values in input_values.items()
        for feature_name, value in signal_features(values).items()
    }


def read_nap_times(path: Path) -> dict[str, list[dict[str, object]]]:
    """Read recorded starts and infer gaps from the nearest recorded nap."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        participants = list(csv.DictReader(handle))
    times_by_subject = {}
    for participant in participants:
        recorded = {}
        for index in range(1, 6):
            value = participant[f"MSLT Nap {index} Start"].strip()
            if value and value.lower() != "not recorded":
                hour, minute, second = map(int, value.split(":"))
                recorded[index] = hour * 3600 + minute * 60 + second
        naps = []
        for index in range(1, 6):
            original = participant[f"MSLT Nap {index} Start"].strip()
            anchor = index if index in recorded else (
                min(recorded, key=lambda candidate: (abs(candidate - index), candidate))
                if recorded else None
            )
            seconds = (recorded[anchor] + (index - anchor) * 7200) % 86400 if anchor is not None else None
            naps.append({
                "nap_index": index,
                "nap_time": f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds is not None else "",
                "nap_time_source": "read" if index in recorded else ("inferred" if anchor is not None else "missing_no_anchor"),
                "nap_time_original": original,
                "anchor_nap_index": anchor if anchor is not None else "",
                "anchor_nap_time": participant[f"MSLT Nap {anchor} Start"].strip() if anchor is not None else "",
                "inference_offset_minutes": (index - anchor) * 120 if anchor is not None else "",
            })
        times_by_subject[participant["ID"].strip()] = naps
    return times_by_subject


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-dir", type=Path, default=DEFAULT_EDF_DIR)
    parser.add_argument("--participants-csv", type=Path, default=DEFAULT_PARTICIPANTS_CSV)
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: outputs/mslt_detection/<input signals> beside this script")
    parser.add_argument(
        "--channels",
        nargs="+",
        default=list(DEFAULT_CHANNELS),
        metavar="CHANNEL",
        help=(
            "EDF channel labels to use (default: C4-M1 E1-M2 E2-M2). "
            "When E1-M2 and E2-M2 are both selected, they are replaced by E1-E2."
        ),
    )
    parser.add_argument("--limit", type=int, help="Process only the first N EDF files (smoke-test helper).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel subject-extraction workers (default: 4).")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="Number of stratified subject folds (default: 5).")
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed for fold assignment (default: {RANDOM_STATE}).",
    )
    return parser.parse_args()


def extract_subject(
    edf_path: Path,
    times_by_subject: dict[str, list[dict[str, object]]],
    input_signals: tuple[InputSignal, ...],
    feature_names: list[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object] | None]:
    """Extract one complete subject, returning rows even when extraction fails."""
    subject_id = edf_path.stem
    cohort = subject_id[:3].lower()
    if cohort not in {"nar", "nns"}:
        return [], [], None
    label = int(cohort == "nar")
    participant_id = subject_id.removesuffix("-M")
    nap_times = times_by_subject.get(participant_id)
    if nap_times is None:
        return [], [{"subject_id": subject_id, "nap_index": "", "status": "FAIL", "issue": "missing_participant"}], None
    if any(not nap["nap_time"] for nap in nap_times):
        return [], [{"subject_id": subject_id, **nap, "status": "FAIL", "issue": "missing_no_anchor"} for nap in nap_times], None

    quality_rows: list[dict[str, object]] = []
    try:
        header = parse_edf_header(edf_path)
        required_channels = sorted(
            {channel for input_signal in input_signals for channel in input_signal.source_channels}
        )
        missing = [name for name in required_channels if name not in header.signals]
        if missing:
            raise ValueError(f"missing channels: {', '.join(missing)}")
        subject_features: dict[str, object] = {"subject_id": subject_id, "cohort": cohort, "label": label}
        subject_nap_rows: list[dict[str, object]] = []

        for nap in nap_times:
            nap_index = nap["nap_index"]
            nap_time = nap["nap_time"]
            start_seconds = seconds_from_edf_start(header.start_time, nap_time)
            try:
                input_values: dict[str, np.ndarray] = {}
                source_rates: dict[str, float] = {}
                for input_signal in input_signals:
                    source_values: list[np.ndarray] = []
                    source_frequencies: list[float] = []
                    for channel_name in input_signal.source_channels:
                        raw, source_fs = read_channel_window(header, channel_name, start_seconds)
                        source_values.append(raw)
                        source_frequencies.append(source_fs)

                    if len(source_values) == 2:
                        if not np.isclose(source_frequencies[0], source_frequencies[1]):
                            raise ValueError(
                                f"sampling-rate mismatch for {input_signal.name}: "
                                f"{source_frequencies[0]} vs {source_frequencies[1]}"
                            )
                        raw_values = source_values[0] - source_values[1]
                    else:
                        raw_values = source_values[0]

                    values = filter_and_resample(raw_values, source_frequencies[0])
                    if np.std(values) == 0:
                        raise ValueError(f"flat signal: {input_signal.name}")
                    input_values[input_signal.name] = values
                    source_rates[input_signal.name] = source_frequencies[0]

                features = nap_feature_row(input_values)
                source_rate_text = "; ".join(
                    f"{name}={frequency:g}" for name, frequency in source_rates.items()
                )
                row: dict[str, object] = {
                    "subject_id": subject_id,
                    "cohort": cohort,
                    "label": label,
                    "nap_index": nap_index,
                    "nap_time": nap_time, **nap,
                    "source_fs": source_rate_text,
                    **features,
                }
                subject_nap_rows.append(row)
                quality_rows.append({
                    "subject_id": subject_id,
                    "nap_index": nap_index,
                    "status": "PASS",
                    "issue": "",
                    "nap_time": nap_time, **nap,
                    "source_fs": source_rate_text,
                    **{
                        f"{channel_feature_prefix(name)}_std": float(np.std(values))
                        for name, values in input_values.items()
                    },
                })
            except Exception as exc:
                quality_rows.append({"subject_id": subject_id, "nap_index": nap_index, "status": "FAIL", "issue": str(exc), "nap_time": nap_time, **nap})
                raise

        for row in subject_nap_rows:
            for feature_name in feature_names:
                subject_features[f"nap_{row['nap_index']}_{feature_name}"] = row[feature_name]
        return subject_nap_rows, quality_rows, subject_features
    except Exception as exc:
        quality_rows.append({"subject_id": subject_id, "nap_index": "", "status": "FAIL", "issue": str(exc)})
        return [], quality_rows, None


def main() -> None:
    # Step 1. Select inputs and reconstruct the five nap start times.
    args = parse_args()
    input_signals = make_input_signals(args.channels)
    args.output_dir = args.output_dir or (
        Path(__file__).resolve().parent / "outputs" / "mslt_detection" /
        "__".join(channel_feature_prefix(item.name) for item in input_signals)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = input_feature_names(input_signals)
    print(
        "Model input signals: " + ", ".join(input_signal.name for input_signal in input_signals),
        flush=True,
    )

    times_by_subject = read_nap_times(args.participants_csv)

    nap_rows: list[dict[str, object]] = []
    quality_rows: list[dict[str, object]] = []
    subject_rows: list[dict[str, object]] = []

    edf_paths = sorted(args.edf_dir.glob("*.edf"))
    if args.limit is not None:
        edf_paths = edf_paths[: args.limit]
    if not edf_paths:
        raise FileNotFoundError(f"No EDF files found in: {args.edf_dir}")
    time_audit = [
        {"subject_id": path.stem, **nap}
        for path in edf_paths
        for nap in times_by_subject.get(path.stem.removesuffix("-M"), [])
    ]
    write_csv(args.output_dir / "nap_time_audit.csv", time_audit)
    print("Nap time sources:", dict(Counter(row["nap_time_source"] for row in time_audit)), flush=True)
    # Step 2. Read 10-minute windows, filter, resample and extract features.
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(
            lambda path: extract_subject(path, times_by_subject, input_signals, feature_names),
            edf_paths,
        )
        for subject_number, (subject_naps, subject_quality, subject_features) in enumerate(results, start=1):
            print(f"[{subject_number}/{len(edf_paths)}] {edf_paths[subject_number - 1].stem}", flush=True)
            nap_rows.extend(subject_naps)
            quality_rows.extend(subject_quality)
            if subject_features is not None:
                subject_rows.append(subject_features)

    write_csv(args.output_dir / "nap_features.csv", nap_rows)
    write_csv(args.output_dir / "quality_report.csv", quality_rows)
    write_csv(args.output_dir / "subject_features.csv", subject_rows)
    if len(subject_rows) < 3:
        raise RuntimeError("Fewer than three complete subjects were extracted; see quality_report.csv")

    feature_columns = [f"nap_{index}_{feature}" for index in range(1, 6) for feature in feature_names]
    X = np.asarray([[row[column] for column in feature_columns] for row in subject_rows], dtype=float)
    y = np.asarray([row["label"] for row in subject_rows], dtype=int)
    class_counts = Counter(y)
    if len(class_counts) != 2 or min(class_counts.values()) < args.n_splits:
        raise ValueError(
            f"stratified {args.n_splits}-fold CV requires at least {args.n_splits} subjects per class; "
            f"found {dict(class_counts)}"
        )
    # Step 3. Fit imputation, scaling and logistic regression within each fold.
    print(f"Feature matrix: {X.shape}; class counts: {dict(class_counts)}", flush=True)
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, penalty="l2", class_weight="balanced", max_iter=10_000, random_state=0)),
        ]
    )

    probabilities = np.zeros(len(subject_rows), dtype=float)
    fold_numbers = np.zeros(len(subject_rows), dtype=int)
    fold_rows: list[dict[str, object]] = []
    splitter = StratifiedKFold(
        n_splits=args.n_splits,
        shuffle=True,
        random_state=args.random_state,
    )
    for fold_index, (train_indices, test_indices) in enumerate(splitter.split(X, y), start=1):
        pipeline.fit(X[train_indices], y[train_indices])
        test_probabilities = pipeline.predict_proba(X[test_indices])[:, 1]
        test_predictions = (test_probabilities >= 0.5).astype(int)
        probabilities[test_indices] = test_probabilities
        fold_numbers[test_indices] = fold_index

        tn, fp, fn, tp = confusion_matrix(y[test_indices], test_predictions, labels=[0, 1]).ravel()
        fold_rows.append(
            {
                "fold": fold_index,
                "train_subjects": int(len(train_indices)),
                "test_subjects": int(len(test_indices)),
                "test_nar": int(np.sum(y[test_indices] == 1)),
                "test_nns": int(np.sum(y[test_indices] == 0)),
                "accuracy": float(accuracy_score(y[test_indices], test_predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test_indices], test_predictions)),
                "sensitivity": float(recall_score(y[test_indices], test_predictions, pos_label=1)),
                "specificity": float(recall_score(y[test_indices], test_predictions, pos_label=0)),
                "f1": float(f1_score(y[test_indices], test_predictions, pos_label=1)),
                "cohen_kappa": float(cohen_kappa_score(y[test_indices], test_predictions)),
                "roc_auc": float(roc_auc_score(y[test_indices], test_probabilities)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    predictions = (probabilities >= 0.5).astype(int)

    # Step 4. Save held-out predictions and evaluation metrics.
    prediction_rows = [
        {
            "subject_id": row["subject_id"],
            "cohort": row["cohort"],
            "fold": int(fold_numbers[index]),
            "true_label": int(y[index]),
            "predicted_label": int(predictions[index]),
            "nar_probability": float(probabilities[index]),
        }
        for index, row in enumerate(subject_rows)
    ]
    write_csv(args.output_dir / "predictions_5fold.csv", prediction_rows)
    write_csv(args.output_dir / "fold_metrics.csv", fold_rows)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    metrics = {
        "edf_dir": str(args.edf_dir.resolve()),
        "participants_csv": str(args.participants_csv.resolve()),
        "preprocessing": (
            "fourth-order 0.2-45 Hz zero-phase Butterworth bandpass at the source sampling rate, "
            "followed by polyphase resampling with anti-alias filtering to 100 Hz"
        ),
        "classifier": "median imputation; StandardScaler; class-balanced L2 logistic regression, C=1",
        "decision_threshold": 0.5,
        "nap_time_inference": "nearest recorded nap index; ties prefer earlier; 120 minutes per nap",
        "nap_time_sources": dict(Counter(row["nap_time_source"] for row in time_audit)),
        "included_subjects": len(subject_rows),
        "included_by_cohort": dict(Counter(row["cohort"] for row in subject_rows)),
        "feature_count": len(feature_columns),
        "selected_edf_channels": [normalized_channel_name(name) for name in args.channels],
        "input_signals": [input_signal.name for input_signal in input_signals],
        "features_per_input_signal": len(FEATURE_NAMES),
        "nap_seconds": NAP_SECONDS,
        "target_sampling_rate_hz": TARGET_FS,
        "validation": f"stratified-{args.n_splits}-fold",
        "n_splits": args.n_splits,
        "random_state": args.random_state,
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "sensitivity": float(recall_score(y, predictions, pos_label=1)),
        "specificity": float(recall_score(y, predictions, pos_label=0)),
        "f1": float(f1_score(y, predictions, pos_label=1)),
        "cohen_kappa": float(cohen_kappa_score(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
