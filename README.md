<div align="center">

# FaceLock

**Real-time face detection and recognition from your webcam**

[![Python](https://img.shields.io/badge/Python-3.9–3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-camera%20%26%20drawing-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-face%20detection-orange)](https://developers.google.com/mediapipe)
[![dlib](https://img.shields.io/badge/dlib-face%20recognition-green)](http://dlib.net/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

FaceLock watches your webcam and reacts to faces in real time:

| Situation | On-screen output |
|---|---|
| A human face is visible | Green box + **"Human face detected"** |
| The face matches a trained person | **"Face recognized: \<name>"** |
| The face matches nobody | **"Error: person not found"** |
| No trained model yet | Detection-only mode (green boxes, no recognition) |

## Demo

Sample outputs of the pipeline. The photos below are stylized with an OpenCV cartoon effect for presentation; the green boxes and labels are the real output of the detection and recognition pipeline.

### Known person

| | | |
|---|---|---|
| ![Demo 1](assets/demo_1.jpg) | ![Demo 2](assets/demo_2.jpg) | ![Demo 3](assets/demo_3.jpg) |
| ![Demo 4](assets/demo_4.jpg) | ![Demo 5](assets/demo_5.jpg) | ![Demo 7](assets/demo_7.jpg) |

### Unknown person

When a face does not match anyone in the trained model, the pipeline rejects it. The examples below use public domain official portraits (from the [face_recognition example set](https://github.com/ageitgey/face_recognition/tree/master/examples)); their closest match distances (0.72 and 0.79) are far above the 0.50 threshold:

| | |
|---|---|
| ![Unknown 1](assets/unknown_1.jpg) | ![Unknown 2](assets/unknown_2.jpg) |

## How it works

```
camera frame ──► MediaPipe BlazeFace ──► green box (every frame)
                      │
                      ▼  every N frames
               face_recognition (dlib)
               128-d encoding ──► nearest neighbor vs. encodings.pickle
                      │
                      ▼
        "Face recognized: <name>"  /  "Error: person not found"
```

- **Detection** (cheap) runs on every frame; **recognition** (expensive) runs once every `RECOGNITION_INTERVAL` frames, keeping the FPS smooth. In-between frames show the last known result.
- Training keeps **all** encodings per person (no averaging) and matching uses the nearest neighbor, so different angles and lighting conditions all contribute.

## Quick start

> **Requires Python 3.9 – 3.13.** Do **not** use Python 3.14 — MediaPipe has no wheels for it yet. If your default `python3` points to 3.14, call a specific version explicitly (e.g. `python3.13`).

```bash
# 1. Create a virtual environment and install dependencies
python3.13 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) Test your camera before training — detection-only mode
python main.py

# 3. Add 20-30 photos per person (folder name = person name)
#    dataset/Gorkem/photo1.jpg, dataset/Gorkem/photo2.jpg, ...

# 4. Train
python train_model.py

# 5. Run live recognition — press 'q' to quit
python main.py
```

## Configuration

All knobs live at the top of `main.py`:

| Constant | Default | Description |
|---|---|---|
| `MATCH_THRESHOLD` | 0.50 | Face distance threshold. Lower = stricter (fewer false positives), higher = more tolerant. |
| `RECOGNITION_INTERVAL` | 8 | Run recognition once every N frames. Increase if FPS is low. |
| `CAMERA_INDEX` | 0 | Try 1, 2… if you have multiple cameras. |
| `DETECTION_CONFIDENCE` | 0.5 | MediaPipe minimum face detection confidence. |

## Project structure

```
facelock/
├── assets/             # demo images used in this README
├── dataset/
│   ├── Gorkem/         # 20-30 face photos (folder name = person name)
│   └── Person2/        # second person...
├── models/             # MediaPipe .tflite model (auto-downloaded on first run)
├── encodings.pickle    # created automatically by training
├── train_model.py      # training: photos to 128-d encodings
├── main.py             # live detection + recognition
└── requirements.txt
```

## Installation notes and troubleshooting

<details>
<summary><b>dlib / face_recognition build requirements</b></summary>

`face_recognition` uses **dlib** under the hood, which needs **CMake** to build (recent versions usually ship prebuilt wheels, so this may not be needed at all).

**macOS**
```bash
brew install cmake
pip install face_recognition
```

**Windows**
1. Install [CMake](https://cmake.org/download/) and add it to PATH.
2. Install "Visual Studio Build Tools" (C++ compiler).
3. `pip install face_recognition`
4. If the build still fails, try a prebuilt wheel: `pip install dlib-bin`

**Linux (Debian/Ubuntu)**
```bash
sudo apt install cmake build-essential
pip install face_recognition
```
</details>

<details>
<summary><b>Known pitfalls (already handled by this repo)</b></summary>

- **Python 3.14** — MediaPipe has no wheels for it; create the venv with 3.13 or older.
- **`No module named 'pkg_resources'`** — `face_recognition_models` still imports `pkg_resources`, which was removed in setuptools 81+. That is why `setuptools<81` is pinned in `requirements.txt`.
- **`module 'mediapipe' has no attribute 'solutions'`** — recent MediaPipe releases removed the legacy API; `main.py` uses the **Tasks API** and auto-downloads the BlazeFace model (~230 KB) into `models/` on first run.
- **Phone photos not recognized during training** — iPhone photos are often stored rotated (EXIF); `train_model.py` applies `exif_transpose` and retries small faces with 2x upsampling automatically.
</details>

<details>
<summary><b>macOS camera permission</b></summary>

On first run, macOS will ask for camera permission for your terminal app (System Settings → Privacy & Security → Camera).
</details>

## License

[MIT](LICENSE) © Görkem
