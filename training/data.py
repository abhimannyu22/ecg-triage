"""Load PTB-XL: labels, folds and signals, and save them to one cache file."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
NOISE_COLUMNS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]

DATA_DIR = Path("data/ptb-xl")
CACHE_FILE = Path("data/processed/ptbxl_100hz.npz")


def load_metadata(data_dir=DATA_DIR):
    """Read the spreadsheet and add a 'superclasses' column."""
    df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]

    def to_superclasses(codes):
        return sorted({scp.loc[c, "diagnostic_class"] for c in codes if c in scp.index})

    df["superclasses"] = df["scp_codes"].apply(to_superclasses)
    df = df[df["superclasses"].apply(len) > 0]   # drop ECGs with no diagnosis label
    return df


def labels_to_matrix(superclasses):
    """Turn lists like ['MI', 'HYP'] into rows of 0s and 1s."""
    y = np.zeros((len(superclasses), len(CLASSES)), dtype=np.float32)
    for i, classes in enumerate(superclasses):
        for c in classes:
            y[i, CLASSES.index(c)] = 1.0
    return y


def load_signals(df, data_dir=DATA_DIR):
    """Read every ECG file. Returns an array of shape (number_of_ECGs, 1000, 12)."""
    signals = []
    for filename in tqdm(df["filename_lr"], desc="Reading ECGs"):
        signal, _ = wfdb.rdsamp(str(data_dir / filename))
        signals.append(signal.astype(np.float32))
    return np.stack(signals)


def build_cache():
    df = load_metadata()
    X = load_signals(df)
    y = labels_to_matrix(df["superclasses"])
    noisy = df[NOISE_COLUMNS].notna().to_numpy()   # True = a technician noted noise

    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_FILE,
        X=X,
        y=y,
        fold=df["strat_fold"].to_numpy(),
        noisy=noisy,
        age=df["age"].to_numpy(),
        sex=df["sex"].to_numpy(),
        ecg_id=df.index.to_numpy(),
    )
    print("Saved", CACHE_FILE, "| signals:", X.shape, "| labels:", y.shape)


def load_cache():
    """Load the saved file. Use this everywhere instead of re-reading 21k files."""
    return dict(np.load(CACHE_FILE))


if __name__ == "__main__":
    build_cache()