"""Training script for the EmotionCNN.

Usage:
    python src/train.py
    python src/train.py --epochs 50 --batch-size 64 --lr 1e-3
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import get_loaders, FERDataset, compute_class_weights, EMOTIONS
from model import EmotionCNN, count_parameters

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Training / validation loops
# ---------------------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(dim=1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(dim=1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_curves(train_losses, val_losses, train_accs, val_accs):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses, label="train")
    ax1.plot(epochs, val_losses,   label="val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, train_accs, label="train")
    ax2.plot(epochs, val_accs,   label="val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(epochs=50, batch_size=64, lr=1e-3, patience=7):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    train_loader, val_loader = get_loaders(batch_size)

    # Class weights to handle imbalance
    train_ds      = train_loader.dataset
    class_weights = compute_class_weights(train_ds).to(device)

    # Model
    model = EmotionCNN().to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Loss: CrossEntropy with class weights
    # The weights penalise mistakes on rare classes (like disgust) more heavily
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimiser: Adam with weight decay (L2 regularisation, reduces overfitting)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Scheduler: halve LR if val accuracy doesn't improve for 3 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # Training loop
    best_val_acc  = 0.0
    epochs_no_imp = 0
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    print(f"\nTraining for up to {epochs} epochs (early stop patience={patience})\n")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = val_epoch(model, val_loader, criterion, device)

        scheduler.step(vl_acc)

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        train_accs.append(tr_acc)
        val_accs.append(vl_acc)

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val loss={vl_loss:.4f} acc={vl_acc:.3f} | "
            f"lr={lr_now:.6f} | {elapsed:.1f}s"
        )

        # Save best checkpoint
        if vl_acc > best_val_acc:
            best_val_acc  = vl_acc
            epochs_no_imp = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "val_acc": vl_acc, "epoch": epoch},
                RESULTS_DIR / "best_model.pth",
            )
            print(f"  ** New best val acc: {best_val_acc:.3f} — checkpoint saved")
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= patience:
                print(f"\nEarly stopping after {epoch} epochs (no improvement for {patience} epochs)")
                break

    print(f"\nBest validation accuracy: {best_val_acc:.3f}")
    save_curves(train_losses, val_losses, train_accs, val_accs)
    print(f"Training curves saved to results/training_curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--patience",   type=int,   default=7)
    args = parser.parse_args()

    main(args.epochs, args.batch_size, args.lr, args.patience)
