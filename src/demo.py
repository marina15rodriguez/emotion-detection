"""Real-time webcam emotion detection demo.

Usage:
    python src/demo.py
    python src/demo.py --camera 1        # use second camera
    python src/demo.py --image path.jpg  # run on a static image

Controls (webcam mode):
    Q  — quit
    S  — save current frame to results/snapshot.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mtcnn import MTCNN
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import EMOTIONS, NUM_CLASSES
from model import EmotionCNN

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT  = RESULTS_DIR / "best_model.pth"

# Colours per emotion (BGR for OpenCV)
EMOTION_COLORS = {
    "angry":    (0,   0,   220),
    "disgust":  (0,   140, 0  ),
    "fear":     (130, 0,   130),
    "happy":    (0,   200, 200),
    "neutral":  (180, 180, 180),
    "sad":      (200, 100, 0  ),
    "surprise": (0,   165, 255),
}

# Preprocessing: same normalisation used during training
PREPROCESS = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model() -> EmotionCNN:
    model = EmotionCNN()
    ckpt  = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference on a single face crop
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model: EmotionCNN, face_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
    """Predict emotion from a BGR face crop.

    Returns:
        emotion     : predicted emotion label
        confidence  : probability of the top prediction (0–1)
        probs       : full probability array [7]
    """
    # Convert BGR (OpenCV) → RGB → PIL → tensor
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img  = Image.fromarray(face_rgb)
    tensor   = PREPROCESS(pil_img).unsqueeze(0)        # [1, 1, 48, 48]

    logits = model(tensor)                             # [1, 7]
    probs  = F.softmax(logits, dim=1).squeeze().numpy()  # [7]

    idx        = probs.argmax()
    emotion    = EMOTIONS[idx]
    confidence = float(probs[idx])

    return emotion, confidence, probs


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_face(frame: np.ndarray, box: list, emotion: str,
              confidence: float, probs: np.ndarray) -> None:
    """Draw bounding box, label, and probability bars on the frame in-place."""
    x, y, w, h = [int(v) for v in box]
    color = EMOTION_COLORS[emotion]

    # Bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Label above the box
    label = f"{emotion}  {confidence:.0%}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
    cv2.putText(frame, label, (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Probability bars for all 7 emotions (drawn to the right of the face)
    bar_x     = x + w + 10
    bar_y     = y
    bar_w_max = 120
    bar_h     = 14
    gap       = 18

    for i, (emo, prob) in enumerate(zip(EMOTIONS, probs)):
        emo_color  = EMOTION_COLORS[emo]
        filled_w   = int(prob * bar_w_max)
        top_left   = (bar_x, bar_y + i * gap)
        bot_right  = (bar_x + bar_w_max, bar_y + i * gap + bar_h)
        fill_right = (bar_x + filled_w,  bar_y + i * gap + bar_h)

        # Background bar (dark)
        cv2.rectangle(frame, top_left, bot_right, (50, 50, 50), -1)
        # Filled portion
        if filled_w > 0:
            cv2.rectangle(frame, top_left, fill_right, emo_color, -1)
        # Label
        cv2.putText(frame, f"{emo[:3]} {prob:.0%}",
                    (bar_x + bar_w_max + 5, bar_y + i * gap + bar_h - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_webcam(camera_idx: int = 0) -> None:
    print("Loading model...")
    model    = load_model()
    detector = MTCNN()
    print("Model ready. Press Q to quit, S to save snapshot.")

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Could not open camera {camera_idx}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # MTCNN expects RGB
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces  = detector.detect_faces(rgb)   # list of dicts with 'box', 'confidence'

        for face in faces:
            if face["confidence"] < 0.90:
                continue

            x, y, w, h = face["box"]
            # Clamp to frame bounds (MTCNN can return negative coords)
            x, y = max(0, x), max(0, y)
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)

            if w < 20 or h < 20:
                continue

            crop            = frame[y:y+h, x:x+w]
            emotion, conf, probs = predict(model, crop)
            draw_face(frame, [x, y, w, h], emotion, conf, probs)

        cv2.imshow("Emotion Detection  |  Q=quit  S=save", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            snap = RESULTS_DIR / "snapshot.png"
            cv2.imwrite(str(snap), frame)
            print(f"Snapshot saved: {snap}")

    cap.release()
    cv2.destroyAllWindows()


def run_image(image_path: Path) -> None:
    print("Loading model...")
    model    = load_model()
    detector = MTCNN()

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Could not read image: {image_path}")
        return

    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    for face in faces:
        x, y, w, h = face["box"]
        x, y = max(0, x), max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        crop = frame[y:y+h, x:x+w]
        emotion, conf, probs = predict(model, crop)
        draw_face(frame, [x, y, w, h], emotion, conf, probs)
        print(f"  {emotion} ({conf:.0%})")

    out = RESULTS_DIR / f"result_{image_path.stem}.png"
    cv2.imwrite(str(out), frame)
    print(f"Saved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int,   default=0)
    parser.add_argument("--image",  type=Path,  default=None)
    args = parser.parse_args()

    if args.image:
        run_image(args.image)
    else:
        run_webcam(args.camera)
