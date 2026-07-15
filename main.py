# -*- coding: utf-8 -*-
"""
main.py
Captures live video from the camera, detects faces with MediaPipe (green box)
and compares the detected face against known people using face_recognition.

- When a face is detected:  "Human face detected"
- When a person matches:    "Face recognized: <name>"
- When there is no match:   "Error: person not found"

If encodings.pickle does not exist yet (model not trained), the app runs
in DETECTION-ONLY mode: the camera opens and faces are marked with a green
box, but no recognition is attempted.

Uses the MediaPipe Tasks API (the legacy mp.solutions API was removed in
mediapipe >= 0.10.x releases). The detection model (.tflite) is downloaded
automatically on first run.

Usage:
    python main.py
Exit: press 'q'
"""

import os
import pickle
import urllib.request

import cv2
import numpy as np
import face_recognition
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# --- Settings ---
ENCODINGS_PATH = "encodings.pickle"  # Output of train_model.py
CAMERA_INDEX = 0                     # Default camera
MATCH_THRESHOLD = 0.50               # Match threshold (lower = stricter, ~0.5-0.6 recommended).
                                     # 0.50 chosen because the closest cross-person distance in
                                     # this dataset is ~0.49; raise it if you are not recognized.
RECOGNITION_INTERVAL = 8             # Run recognition (encoding) once every N frames
DETECTION_CONFIDENCE = 0.5           # MediaPipe minimum face detection confidence

# MediaPipe face detection model (BlazeFace short-range, ~230 KB)
MODEL_PATH = os.path.join("models", "blaze_face_short_range.tflite")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)

# Colors (BGR)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def load_encodings(file_path=ENCODINGS_PATH):
    """
    Loads the saved encodings and names from the pickle file.

    Returns empty lists when no trained model exists yet, so the app
    can still run in detection-only mode.
    """
    if not os.path.isfile(file_path):
        print(f"[WARNING] '{file_path}' not found. Running in DETECTION-ONLY mode.")
        print("[WARNING] Add photos under dataset/ and run 'python train_model.py' to enable recognition.")
        return [], []

    with open(file_path, "rb") as f:
        data = pickle.load(f)

    encodings = data["encodings"]
    names = data["names"]
    print(f"[INFO] Loaded {len(encodings)} encodings. Known people: {sorted(set(names))}")
    return encodings, names


def ensure_detection_model(model_path=MODEL_PATH, model_url=MODEL_URL):
    """Downloads the MediaPipe face detection model if it is not present."""
    if os.path.isfile(model_path):
        return model_path

    print(f"[INFO] Downloading face detection model to '{model_path}'...")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    urllib.request.urlretrieve(model_url, model_path)
    print("[INFO] Model downloaded.")
    return model_path


def create_detector(model_path):
    """Creates a MediaPipe Tasks FaceDetector."""
    base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=DETECTION_CONFIDENCE,
    )
    return mp_vision.FaceDetector.create_from_options(options)


def detect_faces(detector, frame_rgb, frame_width, frame_height):
    """
    Runs MediaPipe face detection on the frame.

    Returns:
        List of face boxes in pixels: [(x1, y1, x2, y2), ...]
    """
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = detector.detect(mp_image)
    boxes = []

    for detection in result.detections:
        # The Tasks API returns the bounding box directly in pixels
        bbox = detection.bounding_box
        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)
        x2 = min(frame_width, bbox.origin_x + bbox.width)
        y2 = min(frame_height, bbox.origin_y + bbox.height)

        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

    return boxes


def recognize_face(frame_rgb, box, known_encodings, known_names, threshold=MATCH_THRESHOLD):
    """
    Extracts the encoding of the detected face region and compares it
    against the known vectors (nearest-neighbor approach).

    Returns:
        Name of the matched person (str), or None if there is no match.
    """
    x1, y1, x2, y2 = box
    # face_recognition expects locations in (top, right, bottom, left) format
    face_location = [(y1, x2, y2, x1)]

    encodings = face_recognition.face_encodings(frame_rgb, known_face_locations=face_location)
    if not encodings:
        return None

    distances = face_recognition.face_distance(known_encodings, encodings[0])
    if len(distances) == 0:
        return None

    closest_index = int(np.argmin(distances))
    if distances[closest_index] <= threshold:
        return known_names[closest_index]

    return None


def draw_result(frame, box, name, recognition_enabled=True):
    """
    Draws the green box and status texts on the frame.

    name: matched person's name, or None to show "person not found".
    recognition_enabled: when False (no trained model), only the
    detection box and text are drawn.
    """
    x1, y1, x2, y2 = box

    # Face detected -> green rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    cv2.putText(frame, "Human face detected", (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

    if not recognition_enabled:
        return

    # Recognition result (below the box)
    if name is not None:
        cv2.putText(frame, f"Face recognized: {name}", (x1, y2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    else:
        cv2.putText(frame, "Error: person not found", (x1, y2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)


def camera_loop(known_encodings, known_names):
    """Main camera loop: detection runs every frame, recognition every RECOGNITION_INTERVAL frames."""
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("[ERROR] Could not open camera. Check the camera connection and permissions.")
        return

    model_path = ensure_detection_model()
    detector = create_detector(model_path)

    # Without a trained model the app still works, but only detects faces
    recognition_enabled = len(known_encodings) > 0

    print("[INFO] Camera opened. Press 'q' to quit.")

    frame_counter = 0
    last_name = None  # Last recognition result (shown on the in-between frames)

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("[ERROR] Could not read frame from camera.")
                break

            height, width = frame.shape[:2]
            # MediaPipe and face_recognition both expect a contiguous RGB image
            frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # Detection runs every frame (it is fast)
            boxes = detect_faces(detector, frame_rgb, width, height)

            if boxes:
                # Recognition is expensive, so it runs once every
                # RECOGNITION_INTERVAL frames; the in-between frames
                # keep showing the last known result.
                if recognition_enabled and frame_counter % RECOGNITION_INTERVAL == 0:
                    last_name = recognize_face(frame_rgb, boxes[0],
                                               known_encodings, known_names)

                for box in boxes:
                    draw_result(frame, box, last_name, recognition_enabled)
            else:
                # Reset the last result when the face disappears
                last_name = None

            if not recognition_enabled:
                cv2.putText(frame, "DETECTION-ONLY MODE (no trained model)", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)

            cv2.imshow("Face Recognition - press 'q' to quit", frame)
            frame_counter += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Exiting...")
                break
    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()


def main():
    known_encodings, known_names = load_encodings()
    camera_loop(known_encodings, known_names)


if __name__ == "__main__":
    main()
