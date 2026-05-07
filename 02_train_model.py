"""
=============================================================
  STEP 2: TRAIN FACE RECOGNITION MODEL
  --------------------------------------
  This script reads all collected face images from the
  'dataset/' folder and trains an LBPH Face Recognizer.

  Usage:
      python 02_train_model.py

  Output:
      - trained_model.yml   (the trained recognizer model)
      - labels.json         (mapping of IDs to names)
=============================================================
"""

import cv2
import os
import json
import numpy as np
from PIL import Image

# ─── Configuration ───────────────────────────────────────────
DATASET_DIR = "dataset"
MODEL_OUTPUT = "trained_model.yml"
LABELS_OUTPUT = "labels.json"


def load_training_data():
    """
    Load all face images and their labels from the dataset directory.

    Returns:
        faces: list of numpy arrays (grayscale face images)
        labels: list of integer labels
        name_map: dict mapping label_id -> person_name
    """
    faces = []
    labels = []
    name_map = {}

    if not os.path.exists(DATASET_DIR):
        print("[ERROR] Dataset directory not found!")
        print("        Run '01_collect_faces.py' first.")
        return faces, labels, name_map

    # Parse the names.txt mapping file
    mapping_file = os.path.join(DATASET_DIR, "names.txt")
    if os.path.exists(mapping_file):
        with open(mapping_file, "r") as f:
            for line in f:
                line = line.strip()
                if "," in line:
                    uid, uname = line.split(",", 1)
                    name_map[int(uid)] = uname

    # Walk through dataset folders
    for folder_name in sorted(os.listdir(DATASET_DIR)):
        folder_path = os.path.join(DATASET_DIR, folder_name)
        if not os.path.isdir(folder_path):
            continue

        # Extract user_id from folder name (format: "id_name")
        try:
            user_id = int(folder_name.split("_")[0])
        except ValueError:
            continue

        print(f"  [LOADING] ID={user_id}, Name={name_map.get(user_id, 'Unknown')}, Folder={folder_name}")
        img_count = 0

        for img_name in sorted(os.listdir(folder_path)):
            img_path = os.path.join(folder_path, img_name)

            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue

            try:
                # Load as grayscale
                pil_img = Image.open(img_path).convert("L")
                img_array = np.array(pil_img, dtype=np.uint8)

                faces.append(img_array)
                labels.append(user_id)
                img_count += 1
            except Exception as e:
                print(f"  [WARN] Could not load {img_path}: {e}")

        print(f"           -> Loaded {img_count} images")

    return faces, labels, name_map


def train_model():
    """Train the LBPH face recognizer and save the model."""
    print("\n" + "=" * 55)
    print("   FACE RECOGNITION MODEL TRAINER")
    print("=" * 55 + "\n")

    # ─── Load data ───────────────────────────────────────────
    print("  [STEP 1] Loading training data...\n")
    faces, labels, name_map = load_training_data()

    if len(faces) == 0:
        print("\n  [ERROR] No training data found!")
        print("          Run '01_collect_faces.py' first to collect face data.")
        return

    print(f"\n  [INFO] Total images loaded: {len(faces)}")
    print(f"  [INFO] Total persons: {len(name_map)}")
    print(f"  [INFO] Persons: {', '.join(name_map.values())}")

    # ─── Train recognizer ────────────────────────────────────
    print(f"\n  [STEP 2] Training LBPH Face Recognizer...")

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )

    labels_array = np.array(labels)
    recognizer.train(faces, labels_array)

    # ─── Save model ──────────────────────────────────────────
    print(f"  [STEP 3] Saving model...")

    recognizer.save(MODEL_OUTPUT)
    print(f"           -> Model saved to: {MODEL_OUTPUT}")

    # Save name labels as JSON
    # Convert int keys to string for JSON compatibility
    json_map = {str(k): v for k, v in name_map.items()}
    with open(LABELS_OUTPUT, "w") as f:
        json.dump(json_map, f, indent=2)
    print(f"           -> Labels saved to: {LABELS_OUTPUT}")

    # ─── Summary ─────────────────────────────────────────────
    print(f"\n  {'─' * 50}")
    print(f"  TRAINING COMPLETE!")
    print(f"  {'─' * 50}")
    print(f"  Model    : {MODEL_OUTPUT}")
    print(f"  Labels   : {LABELS_OUTPUT}")
    print(f"  Persons  : {len(name_map)}")
    print(f"  Images   : {len(faces)}")
    print(f"\n  >> Next: Run '03_recognize_faces.py' to test recognition <<\n")


if __name__ == "__main__":
    train_model()
