"""Rebuild tests/fixtures/preprocessed.json: a fingerprint of the exact model input that Python's
preprocessing produces for every sample in both modes. The browser parity test compares web/ecg.js
against it. Run from the repository root after changing preprocessing or the samples:

    python tests/fixtures/make_preprocessed.py
"""
import json
from pathlib import Path
import numpy as np
from ecg_triage.infer import load_csv
from ecg_triage.preprocess import normalize_fixed
from ecg_triage.quality import check_quality

POINTS = [0, 137, 500, 862, 999]
out = {"points": POINTS, "samples": {}}
for s in json.loads(Path("samples/manifest.json").read_text(encoding="utf-8")):
    entry = {}
    for mode in ["12-lead", "lead-I"]:
        result, signal = check_quality(load_csv(Path("samples") / s["file"]), mode)
        x = normalize_fixed(signal).T.astype(np.float64)          # (12, 1000), leads first, as the model sees it
        entry[mode] = {"sum": x.sum(axis=1).round(6).tolist(),
                       "sum_sq": (x ** 2).sum(axis=1).round(4).tolist(),
                       "values": x[:, POINTS].round(6).tolist()}
    out["samples"][s["file"]] = entry
Path("tests/fixtures/preprocessed.json").write_text(json.dumps(out), encoding="utf-8")
print("written", Path("tests/fixtures/preprocessed.json").stat().st_size, "bytes")
