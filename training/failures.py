"""Failure gallery: the model's worst mistakes on the test set, drawn and listed.

python -m training.failures
Writes results/failures/*.png and results/failure_gallery.md
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_triage.quality import LEAD_NAMES, check_quality
from training.data import CLASSES, load_cache, load_metadata
from training.report import load_model
from training.train import predict

N_WORST = 15
OUT = Path("results/failures")


def per_ecg_loss(y, p, eps=1e-7):
    """Binary cross-entropy per ECG, summed over the 5 classes. Big = confidently wrong."""
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum(axis=1)


def true_text(y_row):
    return ", ".join(c for c, v in zip(CLASSES, y_row) if v) or "none"


def predicted_text(p_row):
    shown = [f"{c} {v:.2f}" for c, v in zip(CLASSES, p_row) if v >= 0.5]
    return ", ".join(shown) or "nothing above 0.5"


def biggest_error(y_row, p_row):
    i = int(np.argmax(np.abs(p_row - y_row)))
    if abs(p_row[i] - y_row[i]) < 0.5:
        return "correct (all classes within 0.5)"
    if y_row[i]:
        return f"missed {CLASSES[i]} (said {p_row[i]:.2f})"
    return f"false {CLASSES[i]} (said {p_row[i]:.2f})"


def clean_text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(str(value).replace("|", "/").split())


def draw(signal, title, path):
    fig, axes = plt.subplots(12, 1, figsize=(10, 12), sharex=True)
    t = np.arange(signal.shape[0]) / 100
    for i, ax in enumerate(axes):
        ax.plot(t, signal[:, i], linewidth=0.7, color="black")
        ax.set_ylabel(LEAD_NAMES[i], rotation=0, labelpad=15)
        ax.set_yticks([])
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_cache()
    meta = load_metadata()
    test = data["fold"] == 10
    X, y, ids = data["X"][test], data["y"][test], data["ecg_id"][test]

    model = load_model("dropout", 12)
    p = predict(model, X, "cpu")
    loss = per_ecg_loss(y, p)

    worst = [int(i) for i in np.argsort(loss)[::-1][:N_WORST]]
    saturated = [i for i in range(len(X)) if not check_quality(X[i], "12-lead")[0]["ok"]]
    selected = [(f"{n:02d}", i) for n, i in enumerate(worst, start=1)]
    selected += [(f"S{n}", i) for n, i in enumerate(saturated, start=1)]

    # Hand-written explanations live in their own file so that re-running this script keeps them.
    notes_file = Path("results/failure_notes.json")
    written = json.loads(notes_file.read_text(encoding="utf-8")) if notes_file.exists() else {}
    reasons = written.get("reasons", {})

    rows = [
        "| # | ECG id | True | Predicted | Biggest error | Age / Sex | Cardiologist report | Notes | Likely reason |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, i in selected:
        ecg_id = int(ids[i])
        info = meta.loc[ecg_id]
        sex = "M" if info["sex"] == 0 else "F"
        notes = []
        if clean_text(info.get("pacemaker")):
            notes.append("pacemaker")
        for col in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]:
            if clean_text(info.get(col)):
                notes.append(col.replace("_", " "))
        if not info.get("validated_by_human", True):
            notes.append("label NOT checked by a human")
        if label.startswith("S"):
            notes.append(f"over 10 mV (max {np.abs(X[i]).max():.1f} mV)")

        rows.append(
            f"| {label} | {ecg_id} | {true_text(y[i])} | {predicted_text(p[i])} | "
            f"{biggest_error(y[i], p[i])} | {int(info['age'])} / {sex} | "
            f"{clean_text(info['report'])} | {', '.join(notes)} | {clean_text(reasons.get(str(ecg_id), ''))} |"
        )
        title = f"#{label}  ECG {ecg_id}  |  true: {true_text(y[i])}  |  predicted: {predicted_text(p[i])}"
        draw(X[i], title, OUT / f"{label}_ecg{ecg_id}.png")

    if written.get("summary"):
        rows += [""] + written["summary"]
    Path("results/failure_gallery.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    print(f"\nSaved {len(selected)} pictures in {OUT}")


if __name__ == "__main__":
    main()