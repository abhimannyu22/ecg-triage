"""Score a saved model on the validation and test sets.

python -m training.evaluate --leads all
python -m training.evaluate --leads I
python -m training.evaluate --leads dropout
"""
import argparse

import torch
from sklearn.metrics import roc_auc_score

from training.data import CLASSES, load_cache
from training.model import ECGResNet
from training.train import only_lead_I, predict


def report(model, X, y, title):
    probs = predict(model, X, "cpu")
    print(f"\n{title}: macro AUROC {roc_auc_score(y, probs, average='macro'):.4f}")
    for i, c in enumerate(CLASSES):
        print(f"   {c:5s} {roc_auc_score(y[:, i], probs[:, i]):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--leads", choices=["all", "I", "dropout"], default="all")
    args = parser.parse_args()

    data = load_cache()
    X, y, fold = data["X"], data["y"], data["fold"]
    if args.leads == "I":
        X = X[:, :, [0]]

    model = ECGResNet(n_leads=X.shape[2])
    weights = torch.load(f"models/resnet_{args.leads}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)

    for split, mask in [("Validation (fold 9)", fold == 9), ("Test (fold 10)", fold == 10)]:
        X_split, y_split = X[mask], y[mask]
        report(model, X_split, y_split, f"{split} - input: {X.shape[2]} lead(s)")
        if X.shape[2] == 12:
            report(model, only_lead_I(X_split), y_split, f"{split} - input: Lead I only (11 leads zeroed)")


if __name__ == "__main__":
    main()