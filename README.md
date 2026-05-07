# Face Recognition System

A complete face recognition system built with Python and OpenCV that can collect face data, train a model, and recognize faces in real-time — identifying known people by name and flagging unknown ones.

---

## How It Works

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────────┐
│  01_collect_faces │ ──▶ │  02_train_model   │ ──▶ │  03_recognize_faces  │
│                  │     │                  │     │                      │
│  Captures face   │     │  Trains LBPH     │     │  Real-time webcam    │
│  images via      │     │  recognizer on   │     │  recognition:        │
│  webcam          │     │  collected data   │     │  KNOWN → name        │
│                  │     │                  │     │  UNKNOWN → alert      │
└──────────────────┘     └──────────────────┘     └──────────────────────┘
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `opencv-contrib-python` is required for the LBPH Face Recognizer. If you already have `opencv-python` installed, uninstall it first to avoid conflicts:
> ```bash
> pip uninstall opencv-python
> pip install opencv-contrib-python
> ```

### 2. Verify Installation

```bash
python -c "import cv2; print(cv2.__version__); print(cv2.face)"
```

---

## Usage

### Step 1: Collect Face Data

```bash
python 01_collect_faces.py
```

- Enter the person's **name** when prompted
- Look at the camera — it captures **100 face images**
- Move your head slowly (left, right, up, down) for varied angles
- Press **q** to stop early
- **Repeat for each person** you want the system to recognize

This creates a `dataset/` folder with subfolders for each person.

### Step 2: Train the Model

```bash
python 02_train_model.py
```

- Reads all images from `dataset/`
- Trains an **LBPH (Local Binary Patterns Histogram)** face recognizer
- Saves `trained_model.yml` and `labels.json`

### Step 3: Recognize Faces

```bash
python 03_recognize_faces.py
```

- Opens your webcam for **real-time recognition**
- **Green box + Name** → Known person
- **Red box + "UNKNOWN"** → Unrecognized person

#### Controls:
| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save screenshot |
| `+` | Increase threshold (more lenient) |
| `-` | Decrease threshold (stricter) |

---

## Project Structure

```
face_recognition_system/
├── 01_collect_faces.py      # Step 1: Capture face images
├── 02_train_model.py        # Step 2: Train the recognizer
├── 03_recognize_faces.py    # Step 3: Real-time recognition
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── dataset/                 # (auto-created) Training images
│   ├── names.txt            # ID-to-name mapping
│   ├── 1_Alice/             # Face images for Alice
│   └── 2_Bob/               # Face images for Bob
│
├── trained_model.yml        # (auto-created) Trained model
└── labels.json              # (auto-created) Label mappings
```

## Tips for Better Accuracy

1. **More data = better results** — Capture 100+ images per person
2. **Vary conditions** — Collect with different lighting, angles, and expressions
3. **Adjust threshold** — Use `+`/`-` keys during recognition to tune sensitivity
4. **Re-train after adding people** — Always run Step 2 again after collecting new data
5. **Consistent lighting** — Try to match training and testing lighting conditions

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: cv2.face` | Install `opencv-contrib-python` instead of `opencv-python` |
| Webcam not opening | Check camera permissions, try a different camera index in code |
| Everyone shows as UNKNOWN | Lower the threshold with `-` key, or recollect training data |
| False positives | Increase the threshold with `+` key |
