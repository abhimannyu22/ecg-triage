"""Score a saved model on the validation and test sets.

python -m training.evaluate --leads all
python -m training.evaluate --leads I
"""
import argparse

import torch
from sklearn.metrics import roc_auc_score

from training.data import CLASSES, load_cache
from training.model import ECGResNet
from training.train import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--leads", choices=["all", "I"], default="all")
    args = parser.parse_args()

    data = load_cache()
    X, y, fold = data["X"], data["y"], data["fold"]
    if args.leads == "I":
        X = X[:, :, [0]]

    model = ECGResNet(n_leads=X.shape[2])
    weights = torch.load(f"models/resnet_{args.leads}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)

    for name, mask in [("Validation (fold 9)", fold == 9), ("Test (fold 10)", fold == 10)]:
        probs = predict(model, X[mask], "cpu")
        macro = roc_auc_score(y[mask], probs, average="macro")
        print(f"\n{name}: macro AUROC {macro:.4f}")
        for i, c in enumerate(CLASSES):
            print(f"   {c:5s} {roc_auc_score(y[mask][:, i], probs[:, i]):.4f}")


if __name__ == "__main__":
    main()