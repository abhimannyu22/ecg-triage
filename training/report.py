"""Final test-set report: AUROC with 95% bootstrap CIs, paired comparisons, calibration.

python -m training.report
Writes results/results.md, results/results.json and results/reliability_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # save plots to files, don't open windows
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from training.data import CLASSES, load_cache
from training.model import ECGResNet
from training.train import only_lead_I, predict

N_BOOT = 1000
RESULTS = Path("results")


def load_model(name, n_leads):
    model = ECGResNet(n_leads=n_leads)
    weights = torch.load(f"models/resnet_{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model


def per_class_auroc(y, p):
    return np.array([roc_auc_score(y[:, i], p[:, i]) for i in range(len(CLASSES))])


def bootstrap(y, p, p_other=None, seed=0):
    """Resample the test ECGs with replacement N_BOOT times.
    Returns per-class AUROCs for each resample, shape (N_BOOT, 5).
    If p_other is given, returns the DIFFERENCE p minus p_other on the same resamples (paired)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        scores = per_class_auroc(y[idx], p[idx])
        if p_other is not None:
            scores = scores - per_class_auroc(y[idx], p_other[idx])
        out.append(scores)
    return np.array(out)


def ece(y, p, n_bins=10):
    """Expected Calibration Error for one class."""
    bins = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = which == b
        if in_bin.any():
            total += in_bin.mean() * abs(y[in_bin].mean() - p[in_bin].mean())
    return total


def reliability_plot(y, p, title, path, n_bins=10):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    bins = np.linspace(0, 1, n_bins + 1)
    for i, c in enumerate(CLASSES):
        which = np.clip(np.digitize(p[:, i], bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = which == b
            if m.sum() >= 10:                 # skip bins with too few ECGs to trust
                xs.append(p[m, i].mean())
                ys.append(y[m, i].mean())
        ax.plot(xs, ys, marker="o", label=c)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    data = load_cache()
    test = data["fold"] == 10
    X, y = data["X"][test], data["y"][test]
    X_lead_I = only_lead_I(X)
    print("Test ECGs:", len(X))

    m_all = load_model("all", 12)
    m_I = load_model("I", 1)
    m_drop = load_model("dropout", 12)

    print("Predicting...")
    preds = {
        "12-lead model | 12 leads": predict(m_all, X, "cpu"),
        "12-lead model | Lead I only": predict(m_all, X_lead_I, "cpu"),
        "Lead-I model | Lead I": predict(m_I, X[:, :, [0]], "cpu"),
        "Dropout model | 12 leads": predict(m_drop, X, "cpu"),
        "Dropout model | Lead I only": predict(m_drop, X_lead_I, "cpu"),
    }

    results = {}
    lines = [
        "| Model | Input | Macro AUROC (95% CI) | " + " | ".join(CLASSES) + " | Brier | ECE |",
        "|---|---|---|" + "---|" * (len(CLASSES) + 2),
    ]
    for name, p in preds.items():
        print("Bootstrapping:", name)
        point = per_class_auroc(y, p)
        lo, hi = np.percentile(bootstrap(y, p).mean(axis=1), [2.5, 97.5])
        brier = float(np.mean((p - y) ** 2))
        ece_mean = float(np.mean([ece(y[:, i], p[:, i]) for i in range(len(CLASSES))]))
        results[name] = {
            "macro_auroc": float(point.mean()),
            "ci95": [float(lo), float(hi)],
            "per_class": dict(zip(CLASSES, point.round(4).tolist())),
            "brier": brier,
            "ece": ece_mean,
        }
        model_name, input_name = name.split(" | ")
        lines.append(
            f"| {model_name} | {input_name} | {point.mean():.3f} ({lo:.3f} to {hi:.3f}) | "
            + " | ".join(f"{v:.3f}" for v in point)
            + f" | {brier:.3f} | {ece_mean:.3f} |"
        )

    comparisons = [
        ("Dropout vs 12-lead model (12 leads)", "Dropout model | 12 leads", "12-lead model | 12 leads"),
        ("Dropout vs Lead-I model (Lead I)", "Dropout model | Lead I only", "Lead-I model | Lead I"),
        ("12 leads vs Lead I (dropout model)", "Dropout model | 12 leads", "Dropout model | Lead I only"),
    ]
    lines += ["", "| Comparison | Macro AUROC difference (95% CI) | Real difference? |", "|---|---|---|"]
    for title, a, b in comparisons:
        print("Paired bootstrap:", title)
        diff = bootstrap(y, preds[a], preds[b]).mean(axis=1)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        point = results[a]["macro_auroc"] - results[b]["macro_auroc"]
        verdict = "no - CI includes 0" if lo <= 0 <= hi else "yes"
        results[title] = {"difference": point, "ci95": [float(lo), float(hi)]}
        lines.append(f"| {title} | {point:+.3f} ({lo:+.3f} to {hi:+.3f}) | {verdict} |")

    reliability_plot(y, preds["Dropout model | 12 leads"], "Dropout model, 12 leads",
                     RESULTS / "reliability_12lead.png")
    reliability_plot(y, preds["Dropout model | Lead I only"], "Dropout model, Lead I only",
                     RESULTS / "reliability_leadI.png")

    (RESULTS / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()