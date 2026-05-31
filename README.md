# Facial Emotion Detection

Real-time facial emotion recognition from a webcam feed. Detects faces using MTCNN and classifies each one into 7 emotions using a CNN trained from scratch on FER-2013.

![Confusion Matrix](results/confusion_matrix.png)

## Emotions detected

`angry` · `disgust` · `fear` · `happy` · `neutral` · `sad` · `surprise`

## Results

Trained for 50 epochs on CPU. Best validation accuracy: **66.1%** — on par with human-level performance on FER-2013 (~65–68%).

| Emotion  | F1 score |
|----------|----------|
| happy    | 0.852    |
| surprise | 0.785    |
| disgust  | 0.737    |
| neutral  | 0.620    |
| angry    | 0.588    |
| sad      | 0.533    |
| fear     | 0.484    |

Fear and sad are the hardest — they share visual features with surprise and neutral respectively. This mirrors human difficulty with the same pairs.

---

## Architecture

Two-stage pipeline:

**Stage 1 — Face detection (MTCNN)**
Detects and crops all faces in the frame, returning bounding boxes regardless of scale or position.

**Stage 2 — Emotion classification (custom CNN)**
A lightweight CNN trained from scratch on 48×48 grayscale face crops:

```
Input [1, 48, 48]
    ↓
Block 1: Conv(32) → BN → ReLU → Conv(32) → BN → ReLU → MaxPool  →  [32, 24, 24]
Block 2: Conv(64) → BN → ReLU → Conv(64) → BN → ReLU → MaxPool  →  [64, 12, 12]
Block 3: Conv(128)→ BN → ReLU → Conv(128)→ BN → ReLU → MaxPool  →  [128, 6,  6]
Block 4: Conv(256)→ BN → ReLU → Conv(256)→ BN → ReLU → MaxPool  →  [256, 3,  3]
    ↓
Flatten → FC(512) → ReLU → Dropout(0.5) → FC(7)
```

2.36M parameters. Fast enough for real-time inference on CPU.

**Why not transfer learning?**
ResNet and similar models were pretrained on ImageNet — colour photos of objects. FER-2013 is 48×48 grayscale face crops. The low-level features don't transfer well, and a small custom CNN trained directly on this domain matches or beats fine-tuned ResNet at a fraction of the size.

**Class imbalance handling**
The dataset has a 16× imbalance (disgust: 436 samples vs happy: 7215). Inverse-frequency class weights are applied to `CrossEntropyLoss` so rare classes are penalised proportionally more.

---

## Dataset

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) — Kaggle

- ~28,700 train / ~7,200 test images
- 48×48 grayscale face crops, pre-aligned
- 7 emotion classes

---

## Project structure

```
emotion-detection/
├── src/
│   ├── dataset.py      — FER-2013 loader, augmentation, class weights
│   ├── model.py        — EmotionCNN architecture
│   ├── train.py        — training loop with LR scheduling + early stopping
│   ├── evaluate.py     — confusion matrix, per-class metrics
│   └── demo.py         — real-time webcam demo
├── results/
│   ├── best_model.pth         — trained checkpoint (epoch 48, val_acc=0.661)
│   ├── confusion_matrix.png   — per-class recall heatmap
│   └── training_curves.png    — loss and accuracy over epochs
└── requirements.txt
```

---

## Try it with your webcam

```bash
git clone https://github.com/marina15rodriguez/emotion-detection
cd emotion-detection
pip install -r requirements.txt
pip install "numpy<2"
python src/demo.py
```

The trained model is included — no training needed. Press **Q** to quit, **S** to save a snapshot.

---

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install "numpy<2"
```

### 2. Run the webcam demo

```bash
python src/demo.py
```

Press **Q** to quit, **S** to save a snapshot.

If your default camera is not index 0:
```bash
python src/demo.py --camera 1
```

Run on a static image instead:
```bash
python src/demo.py --image path/to/photo.jpg
```

---

## Training from scratch

### 1. Download the dataset

```bash
kaggle datasets download -d msambare/fer2013 --path data --unzip
```

### 2. Train

```bash
python src/train.py
```

Optional arguments:
```
--epochs     int    default 50
--batch-size int    default 64
--lr         float  default 1e-3
--patience   int    default 7
```

### 3. Evaluate

```bash
python src/evaluate.py
```

Prints per-class precision, recall, F1 and saves `results/confusion_matrix.png`.

---

## Training details

- Optimiser: Adam (lr=1e-3, weight decay=1e-4)
- LR scheduler: ReduceLROnPlateau — halves LR after 3 epochs without improvement
- Early stopping: patience 7 epochs
- Augmentation: random horizontal flip, ±10° rotation, brightness/contrast jitter
- Normalisation: mean=0.5, std=0.5 (maps pixels to [-1, 1])
