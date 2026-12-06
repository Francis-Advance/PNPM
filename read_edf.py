#!/usr/bin/env python3
"""Inspect native EDF channels or read a selected signal window."""

import argparse
from pathlib import Path

import numpy as np


def read_edf_info(edf_path):
    """Read channel labels and native rates directly from the EDF header."""
    with Path(edf_path).open("rb") as file:
        fixed = file.read(256)
        count = int(fixed[252:256])
        duration = float(fixed[244:252])
        header = file.read(count * 256)
    names = [header[i * 16:(i + 1) * 16].decode("latin1").strip() for i in range(count)]
    samples = [int(header[count * 216 + i * 8:count * 216 + (i + 1) * 8]) for i in range(count)]
    return names, np.asarray(samples, dtype=float) / duration


def read_edf_signal(edf_path, targets, preload=True, encoding="utf8",
                    start_seconds=0.0, duration_seconds=None):
    """Read exact channel names in requested order; return MNE values in SI units.

    Read from start_seconds for duration_seconds seconds. If duration_seconds
    is None (the function default), read from start_seconds to the end of the
    recording. With start_seconds=0.0, this reads the entire recording.

    MNE represents selected mixed-rate signals at a common sampling rate.
    Native rates are available separately through read_edf_info().
    """
    import mne

    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR", encoding=encoding)
    original_names = list(raw.ch_names)
    raw.pick(list(targets))
    sampling_rate = float(raw.info["sfreq"])
    if start_seconds or duration_seconds is not None:
        end_seconds = raw.times[-1] if duration_seconds is None else (
            start_seconds + duration_seconds - 1.0 / sampling_rate
        )
        raw.crop(tmin=start_seconds, tmax=end_seconds)
    if preload:
        raw.load_data()
    values = raw.get_data()
    selected_names = list(raw.ch_names)
    raw.close()
    return original_names, sampling_rate, selected_names, values


if __name__ == "__main__":
    # Step 1. Read the native channel metadata.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edf", type=Path)
    parser.add_argument("--channels", nargs="+", help="Exact EDF labels; omit to inspect only the header")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    # The CLI defaults to a 30-second window. Python callers can pass None to read to the end.
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--encoding", default="utf8", help="Use latin1 if annotation decoding requires it")
    args = parser.parse_args()
    names, rates = read_edf_info(args.edf)
    print(f"EDF: {args.edf}; header channels: {len(names)}")
    for name, rate in zip(names, rates):
        suffix = " (annotation storage, not a physiological sample rate)" if "annotation" in name.lower() else " Hz"
        print(f"  {name}: {rate:g}{suffix}")

    # Step 2. Read the requested signal window.
    if args.channels:
        _, fs, selected, values = read_edf_signal(
            args.edf, args.channels, encoding=args.encoding,
            start_seconds=args.start_seconds, duration_seconds=args.duration_seconds,
        )
        print(f"Selected channels: {selected}")
        print(f"Common sampling rate: {fs:g} Hz; signal shape: {values.shape}")
        print("MNE returns voltage channels in volts.")
