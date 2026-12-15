"""Train the ECG ResNet.

Quick test:   python -m training.train --epochs 1 --limit 2000
Full run:     python -m training.train --epochs 30
Lead I only:  python -m training.train --epochs 30 --leads I
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ecg_triage.preprocess import normalize
from training.data import load_cache
from training.model import ECGResNet


def set_seed(seed):
    """Same seed = same random choices = same results every run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(X, y, batch_size):
    """Shuffle, then hand out the data in small groups (batches)."""
    order = np.random.permutation(len(X))
    for start in range(0, len(X), batch_size):
        idx = np.sort(order[start:start + batch_size])
        xb = torch.from_numpy(normalize(X[idx])).transpose(1, 2)   # (batch, leads, time)
        yb = torch.from_numpy(y[idx])
        yield xb, yb


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    """Return probabilities (0 to 1) for every ECG in X."""
    model.eval()
    probs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(normalize(X[start:start + batch_size])).transpose(1, 2)
        probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(probs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--leads", choices=["all", "I"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="train on only N ECGs (quick test)")
    parser.add_argument("--patience", type=int, default=8, help="stop after N epochs with no improvement")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    data = load_cache()
    X, y, fold = data["X"], data["y"], data["fold"]
    if args.leads == "I":
        X = X[:, :, [0]]                      # keep only Lead I (column 0)

    X_train, y_train = X[fold <= 8], y[fold <= 8]
    X_val, y_val = X[fold == 9], y[fold == 9]
    if args.limit:
        X_train, y_train = X_train[:args.limit], y_train[:args.limit]
    print(f"Train ECGs: {len(X_train)} | Validation ECGs: {len(X_val)} | Leads: {X.shape[2]}")

    model = ECGResNet(n_leads=X.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    # NEW: learning rate rises, then falls smoothly to almost zero by the last epoch
    steps_per_epoch = math.ceil(len(X_train) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch
    )

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)
    best_auc = 0.0
    epochs_without_improvement = 0            # NEW: for early stopping

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_time = time.time()
        total_loss = 0.0

        for xb, yb in batches(X_train, y_train, args.batch_size):
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)      # 1. how wrong are we?
            optimizer.zero_grad()              # 2. clear old corrections
            loss.backward()                    # 3. work out corrections
            optimizer.step()                   # 4. apply them
            scheduler.step()                   # NEW: 5. adjust the learning rate
            total_loss += loss.item() * len(xb)

        val_probs = predict(model, X_val, device)
        val_auc = roc_auc_score(y_val, val_probs, average="macro")
        lr_now = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:2d} | loss {total_loss / len(X_train):.4f} "
              f"| val AUROC {val_auc:.4f} | lr {lr_now:.1e} | {time.time() - start_time:.0f}s")

        if val_auc > best_auc:
            best_auc = val_auc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), out_dir / f"resnet_{args.leads}.pt")
            print("   -> saved new best model")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:     # NEW: early stopping
                print(f"No improvement for {args.patience} epochs - stopping early.")
                break

    print(f"Best validation AUROC: {best_auc:.4f}")


if __name__ == "__main__":
    main()