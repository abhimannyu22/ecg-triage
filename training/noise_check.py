"""Does noise hurt the model? Measure the problem before building abstention.

python -m training.noise_check
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from training.data import NOISE_COLUMNS, load_cache
from training.report import load_model
from training.train import only_lead_I, predict


def macro(y, p):
    return roc_auc_score(y, p, average="macro")


def main():
    data = load_cache()
    test = data["fold"] == 10
    X, y, noisy = data["X"][test], data["y"][test], data["noisy"][test]
    model = load_model("dropout", 12)

    print("PART 1: Real noise, as noted by PTB-XL technicians (test set)")
    any_noise = noisy.any(axis=1)
    for name, X_input in [("12 leads", X), ("Lead I only", only_lead_I(X))]:
        p = predict(model, X_input, "cpu")
        print(f"\n  Input: {name}")
        print(f"    clean ECGs ({(~any_noise).sum():4d}): AUROC {macro(y[~any_noise], p[~any_noise]):.3f}")
        print(f"    noisy ECGs ({any_noise.sum():4d}): AUROC {macro(y[any_noise], p[any_noise]):.3f}")
        for j, col in enumerate(NOISE_COLUMNS):
            m = noisy[:, j]
            if m.sum() >= 50 and (y[m].sum(axis=0) > 0).all():
                print(f"      {col:20s} ({m.sum():4d}): AUROC {macro(y[m], p[m]):.3f}")
            else:
                print(f"      {col:20s} ({m.sum():4d}): too few ECGs to score")

    print("\nPART 2: Add artificial noise and watch the score")
    rng = np.random.default_rng(0)
    for level in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
        X_noisy = X + rng.normal(0, level, X.shape).astype(np.float32)
        auc_12 = macro(y, predict(model, X_noisy, "cpu"))
        auc_I = macro(y, predict(model, only_lead_I(X_noisy), "cpu"))
        print(f"  noise {level:4.2f} mV | 12 leads AUROC {auc_12:.3f} | Lead I AUROC {auc_I:.3f}")


if __name__ == "__main__":
    main()