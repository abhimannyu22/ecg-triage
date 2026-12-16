"""Run the ECG model with only NumPy and ONNX Runtime (no PyTorch, no dataset)."""
import csv
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ecg_triage.preprocess import normalize_fixed
from ecg_triage.quality import NOISE_LIMIT_MV, check_quality

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_NAMES = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}
N_SAMPLES = 1000                     # 10 seconds at 100 Hz

MODEL_URL = "https://github.com/abhimannyu22/ecg-triage/releases/download/v0.1.0/ecg_int8.onnx"
REPO = Path(__file__).resolve().parents[2]
LOCAL_MODELS = [REPO / "models" / "ecg_int8.onnx",          # your own export (not in Git)
                REPO / "web" / "model" / "ecg_int8.onnx"]   # the copy the website uses (in Git)
CACHE_MODEL = Path.home() / ".cache" / "ecg-triage" / "ecg_int8.onnx"


def find_model():
    """Use a model already in the repo if there is one; otherwise download it once and cache it."""
    for path in LOCAL_MODELS:
        if path.exists():
            return path
    if not CACHE_MODEL.exists():
        CACHE_MODEL.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model weights (1.4 MB) from {MODEL_URL} ...")
        urllib.request.urlretrieve(MODEL_URL, CACHE_MODEL)
    return CACHE_MODEL


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def load_csv(path):
    """Read a CSV with 1000 rows x 12 columns (leads I..V6, millivolts, 100 Hz). A header row is optional."""
    with open(path, newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    if rows and not _is_number(rows[0][0]):
        rows = rows[1:]                                   # skip the header row
    signal = np.array(rows, dtype=np.float32)
    if signal.shape != (N_SAMPLES, 12):
        raise ValueError(f"{path}: expected 1000 rows x 12 columns, got shape {signal.shape}")
    return signal


class ECGTriage:
    """Load the model once, then call predict() on as many ECGs as you like."""

    def __init__(self, model_path=None):
        path = model_path or find_model()
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, signal, mode="12-lead"):
        """signal: (1000, 12) array in mV.  mode: "12-lead" or "lead-I".

        Returns a dict: ok, reason, noise_mv, missing_leads, mode,
        and probabilities ({class: 0..1}, or None if the model abstained).
        """
        if mode not in NOISE_LIMIT_MV:
            raise ValueError(f"mode must be one of {list(NOISE_LIMIT_MV)}")
        result, signal = check_quality(signal, mode)
        result["mode"] = mode
        result["probabilities"] = None
        if not result["ok"]:
            return result                                 # abstain: don't run the model at all
        x = np.ascontiguousarray(normalize_fixed(signal).T[None, :, :])   # (1, 12, 1000)
        probs = self.session.run(None, {"ecg": x})[0][0]
        result["probabilities"] = {c: float(p) for c, p in zip(CLASSES, probs)}
        return result