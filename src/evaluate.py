"""Evaluation script — confusion matrix and per-class accuracy.

Usage:
    python src/evaluate.py
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from dataset import get_loaders, EMOTIONS, NUM_CLASSES
from model import EmotionCNN

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT  = RESULTS_DIR / "best_model.pth"


def load_model() -> EmotionCNN:
    model = EmotionCNN()
    ckpt  = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def get_predictions(model, loader):
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        preds = model(imgs).argmax(dim=1)
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds)

    # Normalise each row to show recall per class (what % of each true class was predicted correctly)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Recall")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right")
    ax.set_yticklabels(EMOTIONS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (row-normalised recall)")

    # Annotate each cell with the raw count
    thresh = 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=8, color=color)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=120)
    plt.close()
    print("Saved: results/confusion_matrix.png")


def main():
    print("Loading model...")
    model = load_model()
    print(f"  checkpoint: epoch {torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['epoch']}, "
          f"val_acc={torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['val_acc']:.3f}")

    print("Running inference on test set...")
    _, test_loader = get_loaders(batch_size=128)
    labels, preds  = get_predictions(model, test_loader)

    overall_acc = (labels == preds).mean()
    print(f"\nOverall accuracy: {overall_acc:.3f}\n")

    print("Per-class results:")
    print(classification_report(labels, preds, target_names=EMOTIONS, digits=3))

    plot_confusion_matrix(labels, preds)


if __name__ == "__main__":
    main()
