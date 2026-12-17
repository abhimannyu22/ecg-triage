"""Inference tests: the committed model, run on the committed samples, must reproduce the
expected outputs recorded in samples/manifest.json (which the browser parity test also uses).

Run: pytest
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ecg_triage.infer import CLASSES, ECGTriage, load_csv

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
MODEL = REPO / "web" / "model" / "ecg_int8.onnx"
# The int8 model's output is 8-bit (steps of 1/255), and different CPUs run int8 maths with different
# instructions, so the same input can land a few steps apart. Preprocessing is checked strictly
# elsewhere (test_preprocessing_matches_fixture); probabilities get room for the hardware.
TOLERANCE = 0.03


@pytest.fixture(scope="module")
def model():
    return ECGTriage(MODEL)


@pytest.mark.parametrize("sample", MANIFEST, ids=lambda s: str(s["ecg_id"]))
@pytest.mark.parametrize("mode", ["12-lead", "lead-I"])
def test_matches_expected_output(model, sample, mode):
    result = model.predict(load_csv(SAMPLES / sample["file"]), mode)
    expected = sample["expected"][mode]
    assert result["ok"] == expected["ok"]
    assert result["noise_mv"] == pytest.approx(expected["noise_mv"], abs=1e-3)
    if expected["ok"]:
        for c in CLASSES:
            assert result["probabilities"][c] == pytest.approx(expected["probabilities"][c], abs=TOLERANCE)


def test_output_shape_and_range(model):
    result = model.predict(load_csv(SAMPLES / "record_17577.csv"))
    assert list(result["probabilities"]) == CLASSES
    assert all(0.0 <= p <= 1.0 for p in result["probabilities"].values())
    assert result["probabilities"]["NORM"] > 0.9                # a known normal ECG reads as normal


def test_wrong_shape_csv_is_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2,3\n4,5,6\n")
    with pytest.raises(ValueError, match="1000 rows x 12 columns"):
        load_csv(bad)


def test_predict_cli_smoke():
    """What a visitor runs right after cloning: no PyTorch, no dataset, no download."""
    out = subprocess.run([sys.executable, str(REPO / "predict.py"), str(SAMPLES / "record_11124.csv"), "--json"],
                         capture_output=True, text=True, check=True, cwd=REPO)
    result = json.loads(out.stdout)
    (only,) = result.values()
    assert only["ok"] is False                                  # the noise-burst sample is refused


def test_committed_model_matches_fingerprint():
    """If the model is ever re-exported, MODEL_SHA256 and the release must be updated too."""
    from ecg_triage import infer
    assert infer.sha256(MODEL) == infer.MODEL_SHA256


def test_download_skips_a_bad_mirror_and_verifies(tmp_path, monkeypatch):
    """No network needed: 'download' from local files, the first one corrupted."""
    from ecg_triage import infer
    corrupted = tmp_path / "corrupted.onnx"
    corrupted.write_bytes(b"not a model")
    monkeypatch.setattr(infer, "MODEL_URLS", [corrupted.as_uri(), MODEL.as_uri()])
    target = infer.download_model(tmp_path / "cache" / "ecg_int8.onnx")
    assert infer.sha256(target) == infer.MODEL_SHA256
    assert not target.with_suffix(".part").exists()
