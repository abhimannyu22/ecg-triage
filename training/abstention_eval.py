"""Does abstaining help? Compare AUROC on all ECGs vs only the ones we accept.

python -m training.abstention_eval
"""
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from ecg_triage.quality import check_quality
from training.data import load_cache
from training.report import load_model
from training.train import predict


def macro(y, p):
    return roc_auc_score(y, p, average="macro")


def evaluate(model, X, y, mode, title):
    checked = [check_quality(ecg, mode) for ecg in X]
    ok = np.array([result["ok"] for result, _ in checked])
    X_used = np.stack([signal for _, signal in checked])
    p = predict(model, X_used, "cpu")

    print(f"\n{title}  [{mode} mode]")
    print(f"  all ECGs   ({len(y):4d}): AUROC {macro(y, p):.3f}")
    print(f"  accepted   ({ok.sum():4d}): AUROC {macro(y[ok], p[ok]):.3f}   coverage {ok.mean():.1%}")
    if (~ok).sum() >= 50:
        print(f"  abstained  ({(~ok).sum():4d}): AUROC {macro(y[~ok], p[~ok]):.3f}")
    else:
        print(f"  abstained  ({(~ok).sum():4d})")
    reasons = Counter(result["reason"].split(":")[0] for result, _ in checked if not result["ok"])
    for reason, count in reasons.items():
        print(f"     {count:4d} x {reason}")


def main():
    data = load_cache()
    test = data["fold"] == 10
    X, y = data["X"][test], data["y"][test]
    model = load_model("dropout", 12)

    # Realistic mix: half the ECGs stay clean, half get 0 to 0.5 mV of noise
    rng = np.random.default_rng(0)
    levels = np.where(rng.random(len(X)) < 0.5, 0.0, rng.uniform(0, 0.5, len(X)))
    X_mixed = X + rng.normal(0, 1, X.shape).astype(np.float32) * levels[:, None, None].astype(np.float32)

    for mode in ["12-lead", "lead-I"]:
        evaluate(model, X, y, mode, "CLEAN test set")
        evaluate(model, X_mixed, y, mode, "MIXED test set (half noisy)")


if __name__ == "__main__":
    main()