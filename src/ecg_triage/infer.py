"""Run the ECG model with only NumPy and ONNX Runtime (no PyTorch, no dataset)."""
import csv
import hashlib
import io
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

# Where the model is downloaded from when it is not in the repository (for example after
# `pip install` without cloning). Mirrors are tried in order. The SHA-256 fingerprint
# guarantees that what arrives is exactly the model this code was tested with.
MODEL_URLS = [
    "https://github.com/abhimannyu22/ecg-triage/releases/download/v0.1.0/ecg_int8.onnx",
    "https://huggingface.co/abhimannyu22/ecg-triage/resolve/main/ecg_int8.onnx",
]
MODEL_SHA256 = "edad0840d24d74afb1a4442f282e8e6d2df1cad5f55f8312737318ccdde57247"

REPO = Path(__file__).resolve().parents[2]
LOCAL_MODELS = [REPO / "models" / "ecg_int8.onnx",          # your own export (not in Git)
                REPO / "web" / "model" / "ecg_int8.onnx"]   # the copy the website uses (in Git)
CACHE_MODEL = Path.home() / ".cache" / "ecg-triage" / "ecg_int8.onnx"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_model(target=CACHE_MODEL):
    """Download the model from the first mirror that works, and check its fingerprint."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    errors = []
    for url in MODEL_URLS:
        try:
            print(f"Downloading model weights (1.4 MB) from {url} ...")
            urllib.request.urlretrieve(url, partial)
            if sha256(partial) != MODEL_SHA256:
                raise ValueError("the file's SHA-256 fingerprint does not match")
            partial.replace(target)                       # only a verified file gets the real name
            return target
        except Exception as error:                        # try the next mirror
            errors.append(f"{url}: {error}")
            partial.unlink(missing_ok=True)
    raise RuntimeError("Could not download the model.\n" + "\n".join(errors))


def find_model():
    """Use a model already in the repository if there is one; otherwise download it once and cache it."""
    for path in LOCAL_MODELS:
        if path.exists():
            return path
    if CACHE_MODEL.exists() and sha256(CACHE_MODEL) == MODEL_SHA256:
        return CACHE_MODEL
    return download_model()


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def parse_csv(text, source="CSV"):
    """Parse CSV text with 1000 rows x 12 columns (leads I..V6, millivolts, 100 Hz). A header row is optional."""
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if rows and not _is_number(rows[0][0]):
        rows = rows[1:]                                   # skip the header row
    try:
        signal = np.array(rows, dtype=np.float32)
    except ValueError:
        raise ValueError(f"{source}: expected 1000 rows x 12 columns of numbers") from None
    if signal.shape != (N_SAMPLES, 12):
        raise ValueError(f"{source}: expected 1000 rows x 12 columns, got shape {signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError(f"{source}: contains NaN or infinite values")
    return signal


def load_csv(path):
    """Read a CSV file with 1000 rows x 12 columns (leads I..V6, millivolts, 100 Hz). A header row is optional."""
    with open(path, newline="") as f:
        return parse_csv(f.read(), source=str(path))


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