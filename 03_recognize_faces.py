"""
=============================================================
  STEP 3: REAL-TIME FACE RECOGNITION
  ------------------------------------
  This script loads the trained model and performs real-time
  face recognition through your webcam.

  - KNOWN faces   → Shows the person's name (green box)
  - UNKNOWN faces → Shows "UNKNOWN" (red box)

  Usage:
      python 03_recognize_faces.py

  Prerequisites:
      - Run 01_collect_faces.py (to collect training data)
      - Run 02_train_model.py   (to train the model)
=============================================================
"""

import cv2
import os
import json
import time
from datetime import datetime

# ─── Configuration ───────────────────────────────────────────
MODEL_PATH = "trained_model.yml"
LABELS_PATH = "labels.json"
CONFIDENCE_THRESHOLD = 65   # Lower = stricter matching
                             # Faces with confidence > this are "UNKNOWN"
                             # Typical range: 50-80 (adjust based on your results)

# Haar Cascade
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def load_model_and_labels():
    """Load the trained model and label mappings."""
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file '{MODEL_PATH}' not found!")
        print("        Run '02_train_model.py' first.")
        return None, None

    if not os.path.exists(LABELS_PATH):
        print(f"[ERROR] Labels file '{LABELS_PATH}' not found!")
        print("        Run '02_train_model.py' first.")
        return None, None

    # Load recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    # Load name labels
    with open(LABELS_PATH, "r") as f:
        name_map = json.load(f)

    # Convert string keys back to int
    name_map = {int(k): v for k, v in name_map.items()}

    return recognizer, name_map


def draw_fancy_box(frame, x, y, w, h, color, name, confidence):
    """Draw a styled bounding box with name and confidence."""
    # Main rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Corner accents (makes it look more techy)
    corner_len = 20
    t = 3  # thickness
    # Top-left
    cv2.line(frame, (x, y), (x + corner_len, y), color, t)
    cv2.line(frame, (x, y), (x, y + corner_len), color, t)
    # Top-right
    cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, t)
    cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, t)
    # Bottom-left
    cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, t)
    cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, t)
    # Bottom-right
    cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, t)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, t)

    # Name label background
    label = f"{name} ({confidence:.0f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    # Draw label background
    cv2.rectangle(frame, (x, y - text_h - 15), (x + text_w + 10, y), color, -1)
    # Draw label text
    cv2.putText(frame, label, (x + 5, y - 8), font, font_scale, (255, 255, 255), thickness)


def recognize_faces():
    """Main real-time face recognition loop."""
    print("\n" + "=" * 55)
    print("   REAL-TIME FACE RECOGNITION")
    print("=" * 55 + "\n")

    # ─── Load model ──────────────────────────────────────────
    recognizer, name_map = load_model_and_labels()
    if recognizer is None:
        return

    print(f"  [INFO] Model loaded: {MODEL_PATH}")
    print(f"  [INFO] Known persons: {', '.join(name_map.values())}")
    print(f"  [INFO] Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"\n  >> Press 'q' to quit <<")
    print(f"  >> Press 's' to take a screenshot <<")
    print(f"  >> Press '+'/'-' to adjust threshold <<\n")

    # ─── Open webcam ─────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    threshold = CONFIDENCE_THRESHOLD
    fps_time = time.time()
    fps = 0
    frame_count = 0

    # Recognition log
    recognition_log = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror frame
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            # Crop and resize face for recognition
            face_roi = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face_roi, (200, 200))

            # Predict
            label_id, confidence = recognizer.predict(face_resized)

            # LBPH confidence: lower = better match
            # Convert to a "match percentage" for display
            match_percent = max(0, 100 - confidence)

            if confidence < threshold:
                # ─── KNOWN PERSON ─────────────────────────────
                name = name_map.get(label_id, f"ID:{label_id}")
                color = (0, 255, 0)  # Green
                draw_fancy_box(frame, x, y, w, h, color, name, match_percent)
            else:
                # ─── UNKNOWN PERSON ───────────────────────────
                name = "UNKNOWN"
                color = (0, 0, 255)  # Red
                draw_fancy_box(frame, x, y, w, h, color, name, match_percent)

        # ─── Calculate FPS ───────────────────────────────────
        frame_count += 1
        if time.time() - fps_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_time = time.time()

        # ─── HUD (Heads Up Display) ─────────────────────────
        # Top info bar
        cv2.rectangle(frame, (0, 0), (640, 35), (30, 30, 30), -1)
        cv2.putText(frame, f"FPS: {fps}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.putText(frame, f"Threshold: {threshold}", (150, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        cv2.putText(frame, f"Faces: {len(faces)}", (370, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), (530, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Bottom help bar
        cv2.rectangle(frame, (0, 450), (640, 480), (30, 30, 30), -1)
        cv2.putText(frame, "[q]uit  [s]creenshot  [+/-] threshold", (10, 472),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        # Known persons list
        y_offset = 55
        cv2.putText(frame, "Known:", (520, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        for uid, uname in name_map.items():
            y_offset += 18
            cv2.putText(frame, f"  {uname}", (520, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)

        cv2.imshow("Face Recognition System", frame)

        # ─── Key handling ────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            # Screenshot
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"  [SCREENSHOT] Saved: {filename}")
        elif key == ord('+') or key == ord('='):
            threshold = min(threshold + 5, 150)
            print(f"  [THRESHOLD] Increased to {threshold}")
        elif key == ord('-'):
            threshold = max(threshold - 5, 10)
            print(f"  [THRESHOLD] Decreased to {threshold}")

    # ─── Cleanup ─────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print("\n  [DONE] Face recognition stopped.\n")


if __name__ == "__main__":
    recognize_faces()
