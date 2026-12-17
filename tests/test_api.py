"""Tests for the HTTP API (src/ecg_triage/api.py). Skipped if FastAPI is not installed."""
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "samples"
MANIFEST = {s["ecg_id"]: s for s in json.loads((SAMPLES / "manifest.json").read_text())}
TOLERANCE = 0.03                       # int8 kernels differ slightly between CPUs (see test_inference.py)


@pytest.fixture(scope="module")
def client():
    mp = pytest.MonkeyPatch()
    mp.setenv("ECG_TRIAGE_SAMPLES", str(SAMPLES))
    from ecg_triage.api import app
    with TestClient(app) as c:         # "with" runs startup, which loads the model
        yield c
    mp.undo()


def assert_matches(result, ecg_id, mode):
    want = MANIFEST[ecg_id]["expected"][mode]
    assert result["ok"] == want["ok"]
    assert result["reason"] == want["reason"]
    assert "not a medical device" in result["disclaimer"].lower()
    if want["ok"]:
        for name, p in want["probabilities"].items():
            assert abs(result["probabilities"][name] - p) <= TOLERANCE
    else:
        assert result["probabilities"] is None


def test_root_opens_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
    assert client.get("/docs").status_code == 200


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/info").json()
    assert info["modes"] == ["12-lead", "lead-I"]
    assert len(info["model_sha256"]) == 64


@pytest.mark.parametrize("mode", ["12-lead", "lead-I"])
def test_json_matches_manifest(client, mode):
    rows = (SAMPLES / "record_17577.csv").read_text().splitlines()
    signal = [[float(v) for v in row.split(",")] for row in rows if row and row[0] not in "IiLl"]
    r = client.post("/predict", json={"signal": signal, "mode": mode})
    assert r.status_code == 200, r.text
    assert_matches(r.json(), 17577, mode)


@pytest.mark.parametrize("ecg_id", sorted(MANIFEST))
def test_csv_upload_matches_manifest(client, ecg_id):
    path = SAMPLES / MANIFEST[ecg_id]["file"]
    with open(path, "rb") as f:
        r = client.post("/predict/csv?mode=12-lead", files={"file": (path.name, f, "text/csv")})
    assert r.status_code == 200, r.text
    assert_matches(r.json(), ecg_id, "12-lead")


def test_samples_endpoints(client):
    assert len(client.get("/samples").json()) == len(MANIFEST)
    assert_matches(client.post("/samples/11124").json(), 11124, "12-lead")       # refused: saturated
    assert_matches(client.post("/samples/1394?mode=lead-I").json(), 1394, "lead-I")
    assert client.post("/samples/1").status_code == 404


def test_bad_inputs_are_rejected(client):
    assert client.post("/predict", json={"signal": [[0.0] * 12] * 10}).status_code == 422
    assert client.post("/predict", json={"signal": [[0.0] * 12] * 1000, "mode": "lead-II"}).status_code == 422
    r = client.post("/predict/csv", files={"file": ("x.csv", b"1,2,3\n4,5,6\n", "text/csv")})
    assert r.status_code == 422 and "1000 rows x 12 columns" in r.json()["detail"]
    r = client.post("/predict/csv", files={"file": ("x.csv", b"a,b\nfoo,bar\n", "text/csv")})
    assert r.status_code == 422
