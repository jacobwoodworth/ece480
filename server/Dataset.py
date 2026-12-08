"""
dataset.py  -  loads the CSV files written by motor_logger.py

Reads every CSV file and returns:
    X       feature table (one row per 1-second epoch)
    y       fault label for each row (stable / overload / airflow_blocked / misalignment)
    groups  run ID for each row

Feature sets (see Features.py):
    base      the 7 original time-domain features
    base+fft  + waveform asymmetry, spectral noise floor, spectral peak (computed on the ESP32)
    all       + spectrum band energies and harmonics (computed on the PC)   <- default
Runs recorded with the old logger have no FFT columns: they are only usable with --features base.
"""
import argparse
from pathlib import Path

import pandas as pd

from Features import DEFAULT_SET, FEATURE_SETS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Features the random forest uses (default set)
FEATURES = FEATURE_SETS[DEFAULT_SET]


def load_dataset(data_dir=DATA_DIR, features=None, verbose=True):
    features = list(features or FEATURES)

    # Find every CSV inside the label folders (spectra/ subfolders are not included)
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*/*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in the label folders under {data_dir}")

    # Read each run, skipping empty or unrelated files
    frames = []
    for f in files:
        df = pd.read_csv(f)
        if df.empty or "label" not in df.columns:
            if verbose:
                print(f"  skipping {f.relative_to(data_dir)} (empty or not a logger file)")
            continue
        missing = [c for c in features if c not in df.columns]
        if missing:
            if verbose:
                print(f"  skipping {f.relative_to(data_dir)} (recorded without {', '.join(missing[:3])}"
                      f"{'...' if len(missing) > 3 else ''}; use --features base to include it)")
            continue
        frames.append(df)

    # Stack all runs into one table
    if not frames:
        raise ValueError(f"No usable CSV files under {data_dir}. Record some runs first.")
    df = pd.concat(frames, ignore_index=True)

    # Remove rows with missing values (e.g. no valid spectrum yet) or a clipped sensor signal
    before = len(df)
    df = df.dropna(subset=features)
    no_spec = before - len(df)
    if "clip_I" in df.columns:
        df = df[(df["clip_I"] == 0) & (df["clip_V"] == 0)]
    clipped = before - no_spec - len(df)

    # Print how much data there is for each label
    if verbose:
        notes = []
        if no_spec:
            notes.append(f"{no_spec} rows missing a feature")
        if clipped:
            notes.append(f"{clipped} clipped rows")
        print(f"Loaded {len(df)} rows from {len(frames)} runs in {data_dir}"
              + (f"  ({', '.join(notes)} dropped)" if notes else ""))
        summary = df.groupby("label").agg(rows=("run_id", "size"), runs=("run_id", "nunique"))
        print(summary.to_string(), "\n")

    # Features, labels and run IDs for training
    return df[features], df["label"], df["run_id"]


# Running this file directly shows a quick summary of the data
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Summarize the logged data.")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default=DEFAULT_SET)
    a = ap.parse_args()
    X, y, groups = load_dataset(features=FEATURE_SETS[a.features])
    pd.set_option("display.width", 200)
    print(X.describe().round(4).to_string())
    print("\nMean of each feature per label:")
    print(X.groupby(y).mean().T.round(4).to_string())
