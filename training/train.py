"""Train the ECG ResNet.

Quick test:    python -m training.train --epochs 1 --limit 2000
Full run:      python -m training.train --epochs 30
Lead I only:   python -m training.train --epochs 30 --leads I
Lead dropout:  python -m training.train --epochs 30 --leads dropout
Fixed scaling: python -m training.train --epochs 30 --leads dropout --norm fixed
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ecg_triage.preprocess import NORMALIZERS, normalize_fixed
from training.data import load_cache
from training.model import ECGResNet


def set_seed(seed):
    """Same seed = same random choices = same results every run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(X, y, batch_size, norm=normalize_fixed):
    """Shuffle, then hand out the data in small groups (batches)."""
    order = np.random.permutation(len(X))
    for start in range(0, len(X), batch_size):
        idx = np.sort(order[start:start + batch_size])
        xb = torch.from_numpy(norm(X[idx])).transpose(1, 2)   # (batch, leads, time)
        yb = torch.from_numpy(y[idx])
        yield xb, yb


def random_lead_mask(xb):
    """Randomly hide leads (set them to 0). xb: (batch, 12, time), already normalized.
    1/3 of ECGs keep all leads, 1/3 keep only Lead I, 1/3 keep Lead I + a random half of the rest."""
    batch_size = xb.shape[0]
    mask = torch.ones(batch_size, 12, 1)
    dice = torch.rand(batch_size)

    only_lead_I = dice < 1 / 3
    mask[only_lead_I, 1:] = 0

    random_subset = dice >= 2 / 3
    keep = (torch.rand(batch_size, 12, 1) >= 0.5).float()
    keep[:, 0] = 1                                   # Lead I is always kept
    mask[random_subset] = keep[random_subset]

    return xb * mask


def only_lead_I(X):
    """Copy of X with every lead except Lead I set to zero."""
    X = X.copy()
    X[:, :, 1:] = 0
    return X


@torch.no_grad()
def predict(model, X, device, batch_size=256, norm=normalize_fixed):
    """Return probabilities (0 to 1) for every ECG in X."""
    model.eval()
    probs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(norm(X[start:start + batch_size])).transpose(1, 2)
        probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(probs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--leads", choices=["all", "I", "dropout"], default="all")
    parser.add_argument("--norm", choices=["per-lead", "fixed"], default="fixed")   # NEW
    parser.add_argument("--limit", type=int, default=None, help="train on only N ECGs (quick test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = NORMALIZERS[args.norm]                                   # NEW
    suffix = "" if args.norm == "per-lead" else "_perlead"            # NEW
    print("Device:", device, "| normalization:", args.norm)

    data = load_cache()
    X, y, fold = data["X"], data["y"], data["fold"]
    if args.leads == "I":
        X = X[:, :, [0]]                      # keep only Lead I (column 0)

    X_train, y_train = X[fold <= 8], y[fold <= 8]
    X_val, y_val = X[fold == 9], y[fold == 9]
    if args.limit:
        X_train, y_train = X_train[:args.limit], y_train[:args.limit]
    print(f"Train ECGs: {len(X_train)} | Validation ECGs: {len(X_val)} | Leads: {X.shape[2]}")

    X_val_lead_I = only_lead_I(X_val) if args.leads == "dropout" else None

    model = ECGResNet(n_leads=X.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"resnet_{args.leads}{suffix}.pt"         # NEW: never overwrites old models
    best_auc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_time = time.time()
        total_loss = 0.0

        for xb, yb in batches(X_train, y_train, args.batch_size, norm=norm):
            if args.leads == "dropout":
                xb = random_lead_mask(xb)      # hide random leads
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)      # 1. how wrong are we?
            optimizer.zero_grad()              # 2. clear old corrections
            loss.backward()                    # 3. work out corrections
            optimizer.step()                   # 4. apply them
            total_loss += loss.item() * len(xb)

        val_auc = roc_auc_score(y_val, predict(model, X_val, device, norm=norm), average="macro")
        message = f"val AUROC {val_auc:.4f}"
        score = val_auc

        if args.leads == "dropout":            # also score with Lead I only
            val_auc_I = roc_auc_score(y_val, predict(model, X_val_lead_I, device, norm=norm), average="macro")
            score = (val_auc + val_auc_I) / 2
            message = f"val AUROC 12-lead {val_auc:.4f} | Lead I {val_auc_I:.4f} | avg {score:.4f}"

        print(f"Epoch {epoch:2d} | loss {total_loss / len(X_train):.4f} "
              f"| {message} | {time.time() - start_time:.0f}s")

        if score > best_auc:
            best_auc = score
            torch.save(model.state_dict(), out_file)
            print(f"   -> saved new best model to {out_file}")

    print(f"Best validation score: {best_auc:.4f}")


if __name__ == "__main__":
    main()