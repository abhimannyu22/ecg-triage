"""Pick sample ECGs for the demo, save them as CSV, and record the expected model outputs.

python -m training.make_samples
Writes samples/record_XXXXX.csv and samples/manifest.json
"""
import json
from pathlib import Path

import numpy as np

from ecg_triage.infer import CLASSES, ECGTriage, load_csv
from ecg_triage.quality import LEAD_NAMES
from training.data import NOISE_COLUMNS, load_cache, load_metadata

OUT = Path("samples")
PER_CLASS = 2
SPECIAL = {
    11124: "Real recording with a large noise burst: the quality check should abstain.",
    10563: "Known failure: left anterior fascicular block, which the model mistakes for MI.",
}


def main():
    OUT.mkdir(exist_ok=True)
    data = load_cache()
    test = data["fold"] == 10
    signals = dict(zip(data["ecg_id"][test].tolist(), data["X"][test]))
    del data
    meta = load_metadata()
    m = meta[meta["strat_fold"] == 10]

    # Typical examples: single label, no noise notes, human-validated, picked at random
    eligible = (m[NOISE_COLUMNS].isna().all(axis=1)
                & m["validated_by_human"]
                & (m["superclasses"].apply(len) == 1))
    rng = np.random.default_rng(0)
    chosen = []
    for c in CLASSES:
        ids = sorted(m.index[eligible & m["superclasses"].apply(lambda s: s == [c])])
        for ecg_id in rng.choice(ids, PER_CLASS, replace=False):
            chosen.append((int(ecg_id), f"Typical {c} example (single label, no noise notes, picked at random)."))
    chosen += list(SPECIAL.items())

    model = ECGTriage()
    manifest = []
    for ecg_id, note in chosen:
        path = OUT / f"record_{ecg_id:05d}.csv"
        np.savetxt(path, signals[ecg_id], fmt="%.3f", delimiter=",",
                   header=",".join(LEAD_NAMES), comments="")
        signal = load_csv(path)                           # expected outputs come from the saved file itself
        info = meta.loc[ecg_id]
        manifest.append({
            "file": path.name,
            "ecg_id": ecg_id,
            "labels": info["superclasses"],
            "age": "90+" if info["age"] >= 300 else int(info["age"]),
            "sex": "M" if info["sex"] == 0 else "F",
            "report": " ".join(str(info["report"]).split()),
            "note": note,
            "expected": {mode: model.predict(signal, mode) for mode in ["12-lead", "lead-I"]},
        })
        print(f"saved {path.name}  labels={info['superclasses']}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {len(manifest)} samples and samples/manifest.json")


if __name__ == "__main__":
    main()