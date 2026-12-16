"""Normalization experiment (done in Step 21): per-lead vs fixed scaling, dropout model, test set.

python -m training.compare_norm
"""
import numpy as np
import torch

from ecg_triage.preprocess import normalize, normalize_fixed
from training.data import CLASSES, load_cache
from training.model import ECGResNet
from training.report import N_BOOT, load_model, per_class_auroc
from training.train import only_lead_I, predict


def main():
    data = load_cache()
    test = data["fold"] == 10
    X, y = data["X"][test], data["y"][test]

    old = ECGResNet(n_leads=12)
    old.load_state_dict(torch.load("models/per-lead/resnet_dropout.pt", map_location="cpu", weights_only=True))
    new = load_model("dropout", 12)

    for mode, X_input in [("12 leads", X), ("Lead I only", only_lead_I(X))]:
        p_old = predict(old, X_input, "cpu", norm=normalize)
        p_new = predict(new, X_input, "cpu", norm=normalize_fixed)
        a_old, a_new = per_class_auroc(y, p_old), per_class_auroc(y, p_new)

        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(y), len(y))
            diffs.append(per_class_auroc(y[idx], p_new[idx]) - per_class_auroc(y[idx], p_old[idx]))
        diffs = np.array(diffs)

        print(f"\n{mode}")
        print("  class  | per-lead | fixed | difference (95% CI)      | real?")
        rows = list(zip(CLASSES, a_old, a_new, diffs.T))
        rows.append(("MACRO", a_old.mean(), a_new.mean(), diffs.mean(axis=1)))
        for name, o, n, d in rows:
            lo, hi = np.percentile(d, [2.5, 97.5])
            real = "no" if lo <= 0 <= hi else ("yes, better" if lo > 0 else "yes, WORSE")
            print(f"  {name:6s} |  {o:.3f}   | {n:.3f} | {n - o:+.3f} ({lo:+.3f} to {hi:+.3f}) | {real}")


if __name__ == "__main__":
    main()