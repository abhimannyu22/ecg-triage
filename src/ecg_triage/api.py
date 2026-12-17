"""HTTP API for the ECG model. Interactive documentation at /docs.

Run locally:   uvicorn ecg_triage.api:app --port 8000
Run in Docker: docker run -p 8000:8000 ghcr.io/abhimannyu22/ecg-triage:latest

Environment variables (both optional):
    ECG_TRIAGE_MODEL    path to ecg_int8.onnx (default: found or downloaded as in infer.py)
    ECG_TRIAGE_SAMPLES  folder with the example CSVs and manifest.json (enables /samples)
"""
import json
import os
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from ecg_triage import infer
from ecg_triage.quality import LEAD_NAMES, NOISE_LIMIT_MV

DISCLAIMER = ("Research and educational use only. Not a medical device, "
              "not for clinical decisions, not validated for diagnosis.")
MAX_UPLOAD_BYTES = 1_000_000          # a 1000 x 12 CSV is about 100 kB


class Mode(str, Enum):
    twelve_lead = "12-lead"
    lead_i = "lead-I"


class ECGInput(BaseModel):
    signal: list[list[float]] = Field(
        description="1000 rows (10 s at 100 Hz) x 12 columns (leads I, II, III, aVR, aVL, aVF, V1-V6), "
                    "in millivolts. For Lead I only, fill the other 11 columns with 0 and use mode lead-I.")
    mode: Mode = Mode.twelve_lead


class Prediction(BaseModel):
    ok: bool = Field(description="False means the quality check refused to read this ECG (see reason).")
    reason: str
    noise_mv: float = Field(description="Estimated noise level in millivolts.")
    missing_leads: list[str] = Field(description="Flat leads that were ignored.")
    mode: Mode
    probabilities: dict[str, float] | None = Field(
        description="Probability per class (NORM, MI, STTC, CD, HYP); null when ok is false.")
    disclaimer: str = DISCLAIMER


state = {}


def _samples_dir():
    folder = os.environ.get("ECG_TRIAGE_SAMPLES")
    if folder and (Path(folder) / "manifest.json").exists():
        return Path(folder)
    return None


@asynccontextmanager
async def lifespan(app):
    state["model"] = infer.ECGTriage(os.environ.get("ECG_TRIAGE_MODEL"))
    yield
    state.clear()


app = FastAPI(
    title="ECG Triage API",
    version="0.1.0",
    summary="Five-class ECG screening (NORM, MI, STTC, CD, HYP) from 12 leads or Lead I only.",
    description=f"**{DISCLAIMER}**\n\nA 1D ResNet trained on PTB-XL, quantised to int8 and run with "
                "ONNX Runtime on the CPU. A rule-based quality check runs first and refuses to read "
                "saturated, flat or very noisy recordings.\n\nQuickest try: open **POST /samples/{ecg_id}** "
                "below, click *Try it out*, enter 17577 and press *Execute*.\n\n"
                "Code and model card: https://github.com/abhimannyu22/ecg-triage",
    license_info={"name": "Model: CC BY 4.0 (trained on PTB-XL)"},
    lifespan=lifespan,
)


def _predict(signal, mode):
    result = state["model"].predict(signal, mode=mode.value)
    return Prediction(**result)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", tags=["service"])
def health():
    """Returns ok once the model is loaded."""
    return {"status": "ok"}


@app.get("/info", tags=["service"])
def info():
    """What the model expects and returns."""
    return {
        "disclaimer": DISCLAIMER,
        "classes": infer.CLASS_NAMES,
        "input": {"rows": infer.N_SAMPLES, "sampling_rate_hz": 100, "leads": LEAD_NAMES, "unit": "mV"},
        "modes": list(NOISE_LIMIT_MV),
        "noise_limit_mv": NOISE_LIMIT_MV,
        "model_sha256": infer.MODEL_SHA256,
    }


@app.post("/predict", response_model=Prediction, tags=["predict"])
def predict(ecg: ECGInput):
    """Predict from an ECG sent as JSON."""
    signal = np.asarray(ecg.signal, dtype=np.float32)
    if signal.shape != (infer.N_SAMPLES, 12):
        raise HTTPException(422, f"signal must be 1000 rows x 12 columns, got shape {signal.shape}")
    if not np.isfinite(signal).all():
        raise HTTPException(422, "signal contains NaN or infinite values")
    return _predict(signal, ecg.mode)


@app.post("/predict/csv", response_model=Prediction, tags=["predict"])
async def predict_csv(file: UploadFile = File(description="CSV, 1000 rows x 12 columns, mV, optional header"),
                      mode: Mode = Query(Mode.twelve_lead)):
    """Predict from an uploaded CSV file (the same format as the files in samples/)."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file is larger than 1 MB; expected about 100 kB")
    try:
        signal = infer.parse_csv(data.decode("utf-8-sig"), source=file.filename or "upload")
    except (UnicodeDecodeError, ValueError) as error:
        raise HTTPException(422, str(error)) from None
    return _predict(signal, mode)


@app.get("/samples", tags=["examples"])
def list_samples():
    """The 12 example ECGs from the PTB-XL test set (CC BY 4.0) built into the image."""
    folder = _samples_dir()
    if folder is None:
        raise HTTPException(404, "examples are not available (set ECG_TRIAGE_SAMPLES)")
    manifest = json.loads((folder / "manifest.json").read_text())
    return [{"ecg_id": s["ecg_id"], "labels": s["labels"], "age": s["age"], "sex": s["sex"],
             "note": s["note"]} for s in manifest]


@app.post("/samples/{ecg_id}", response_model=Prediction, tags=["examples"])
def predict_sample(ecg_id: int, mode: Mode = Query(Mode.twelve_lead)):
    """Run the model on one of the built-in examples, for example 17577 (normal) or 11124 (refused)."""
    folder = _samples_dir()
    if folder is None:
        raise HTTPException(404, "examples are not available (set ECG_TRIAGE_SAMPLES)")
    path = folder / f"record_{ecg_id:05d}.csv"
    if not path.exists():
        raise HTTPException(404, f"no example with ecg_id {ecg_id}; see GET /samples")
    return _predict(infer.load_csv(path), mode)
