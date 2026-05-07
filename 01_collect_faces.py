"""
=============================================================
  STEP 1: FACE DATA COLLECTOR
  ----------------------------
  This script captures face images from your webcam
  and saves them for training.

  Usage:
      python 01_collect_faces.py

  It will ask for a person's name, then capture 100 face
  images and store them in the 'dataset/' folder.
=============================================================
"""

import cv2 #used for webcam, image processing and face detection
import os #used for file and directory operations
import time # control time intervals between face captures

# ─── Configuration ───────────────────────────────────────────
DATASET_DIR = "dataset"
NUM_SAMPLES = 100          # Number of face images to capture per person
CAPTURE_DELAY = 0.1        # Seconds between captures (to get varied angles)
FACE_SIZE = (200, 200)     # Resize all face crops to this size

# Load Haar Cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def create_dataset_dir():
    """Create the dataset directory if it doesn't exist."""
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"[INFO] Created directory: {DATASET_DIR}/")


def get_next_user_id():
    """Determine the next user ID based on existing folders."""
    existing = [
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ]
    return len(existing) + 1


def collect_faces():
    """Main function to collect face data from webcam."""
    create_dataset_dir()

    # ─── Get user info ───────────────────────────────────────
    print("\n" + "=" * 55)
    print("   FACE DATA COLLECTOR")
    print("=" * 55)
    name = input("\n  Enter the person's name: ").strip()
    if not name:
        print("[ERROR] Name cannot be empty!")
        return

    user_id = get_next_user_id()
    user_dir = os.path.join(DATASET_DIR, f"{user_id}_{name}")
    os.makedirs(user_dir, exist_ok=True)

    # Save name mapping
    mapping_file = os.path.join(DATASET_DIR, "names.txt")
    with open(mapping_file, "a") as f:
        f.write(f"{user_id},{name}\n")

    print(f"\n  [INFO] User ID: {user_id}")
    print(f"  [INFO] Saving to: {user_dir}/")
    print(f"  [INFO] Will capture {NUM_SAMPLES} face samples")
    print(f"\n  >> Look at the camera and slowly move your head <<")
    print(f"  >> Press 'q' to quit early <<\n")

    # ─── Open webcam ─────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    count = 0
    last_capture = 0

    while count < NUM_SAMPLES:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame!")
            break

        # Mirror the frame for natural interaction
        frame = cv2.flip(frame, 1)

        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3, # zoom 
            minNeighbors=5, # 
            minSize=(80, 80)
        )

        current_time = time.time()

        for (x, y, w, h) in faces:
            # Draw rectangle around detected face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Capture at intervals for variety
            if current_time - last_capture >= CAPTURE_DELAY:
                count += 1
                last_capture = current_time

                # Crop and resize face
                face_crop = gray[y:y + h, x:x + w]
                face_resized = cv2.resize(face_crop, FACE_SIZE)

                # Save the face image
                filename = os.path.join(user_dir, f"face_{count:04d}.jpg")
                cv2.imwrite(filename, face_resized)

                # Flash effect when capturing
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)

        # ─── Display UI ──────────────────────────────────────
        # Progress bar
        progress = int((count / NUM_SAMPLES) * 300)
        cv2.rectangle(frame, (20, 20), (320, 50), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 20), (20 + progress, 50), (0, 255, 0), -1)
        cv2.rectangle(frame, (20, 20), (320, 50), (255, 255, 255), 1)

        # Text overlays
        cv2.putText(frame, f"Capturing: {name}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Samples: {count}/{NUM_SAMPLES}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (20, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)

        cv2.imshow("Face Data Collector", frame)

        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print(f"\n  [INFO] Stopped early at {count} samples.")
            break

    # ─── Cleanup ─────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    print(f"\n  [DONE] Captured {count} face images for '{name}'")
    print(f"  [DONE] Saved to: {user_dir}/")
    print(f"\n  >> Next: Run '02_train_model.py' to train the recognizer <<\n")


if __name__ == "__main__":
    collect_faces()
