"""FER-2013 dataset loader.

The dataset is organised as:
    data/
        train/
            angry/   *.jpg
            disgust/ *.jpg
            ...
        test/
            angry/   *.jpg
            ...

Images are 48×48 grayscale face crops.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ── Class definitions ──────────────────────────────────────────────────────────

EMOTIONS    = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(EMOTIONS)            # 7

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ── Transforms ────────────────────────────────────────────────────────────────

# Training: light augmentation to help generalise
#   - Random horizontal flip: faces are symmetric, so flipping is always valid
#   - Small rotation (±10°): accounts for slightly tilted heads
#   - Colour jitter on brightness/contrast: handles different lighting conditions
#   - Normalise to mean=0.5, std=0.5 (maps [0,1] pixel values → [-1, 1])
TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Grayscale(),                              # ensure single channel
    transforms.Resize((48, 48)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),                               # [0,255] → [0,1]
    transforms.Normalize(mean=[0.5], std=[0.5]),         # [0,1]  → [-1,1]
])

# Validation/test: no augmentation, just resize + normalise
VAL_TRANSFORMS = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ── Dataset ───────────────────────────────────────────────────────────────────

class FERDataset(Dataset):
    """Loads FER-2013 images from a split folder (train or test)."""

    def __init__(self, split: str = "train"):
        """
        Args:
            split: "train" or "test"
        """
        assert split in ("train", "test"), f"Unknown split: {split}"
        self.transform = TRAIN_TRANSFORMS if split == "train" else VAL_TRANSFORMS

        self.samples: list[tuple[Path, int]] = []

        split_dir = DATA_DIR / split
        for label, emotion in enumerate(EMOTIONS):
            emotion_dir = split_dir / emotion
            if not emotion_dir.exists():
                raise FileNotFoundError(f"Missing folder: {emotion_dir}")
            for img_path in emotion_dir.iterdir():
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.samples.append((img_path, label))

        print(f"[{split}] Loaded {len(self.samples)} samples across {NUM_CLASSES} classes")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("L")    # force grayscale
        img = self.transform(img)
        return img, label


# ── Class weights ─────────────────────────────────────────────────────────────

def compute_class_weights(dataset: FERDataset) -> torch.Tensor:
    """Compute inverse-frequency weights to counter class imbalance.

    The weight for class c is:  total_samples / (num_classes × count_c)

    This means rare classes (like 'disgust') get a higher weight in the
    loss function, so the model is penalised more for misclassifying them.
    The result is a [7] tensor passed to nn.CrossEntropyLoss(weight=...).
    """
    counts = torch.zeros(NUM_CLASSES)
    for _, label in dataset.samples:
        counts[label] += 1

    total   = counts.sum()
    weights = total / (NUM_CLASSES * counts)

    print("Class weights:")
    for i, (emotion, w) in enumerate(zip(EMOTIONS, weights)):
        print(f"  {emotion:<10} count={int(counts[i]):5d}  weight={w:.3f}")

    return weights


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_loaders(batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
    train_ds = FERDataset("train")
    test_ds  = FERDataset("test")

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = 0,       # 0 = load on main process (safer on Windows)
        pin_memory  = False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = False,
    )

    return train_loader, test_loader
