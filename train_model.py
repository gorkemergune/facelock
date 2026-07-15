# -*- coding: utf-8 -*-
"""
train_model.py
Walks through the person folders under dataset/, extracts a 128-dimensional
face vector (encoding) from each photo and saves them to encodings.pickle.

Folder structure:
    dataset/
        Gorkem/     -> photos of Gorkem
        Person2/    -> photos of the second person

Usage:
    python train_model.py
"""

import os
import pickle

import numpy as np
import face_recognition
from PIL import Image, ImageOps

# --- Settings ---
DATASET_DIR = "dataset"              # Root directory containing person folders
ENCODINGS_PATH = "encodings.pickle"  # Output file
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")  # Accepted image extensions


def extract_encoding_from_photo(photo_path):
    """
    Extracts a face encoding (128-dimensional vector) from a single photo.

    Returns:
        encoding (numpy array), or None if no face is found or an error occurs.
    """
    try:
        # Load with PIL and apply the EXIF orientation tag; phone photos are
        # often stored rotated and dlib would otherwise see them sideways.
        pil_image = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
        image = np.array(pil_image)

        # Find face locations first (HOG based, CPU friendly)
        face_locations = face_recognition.face_locations(image, model="hog")

        if len(face_locations) == 0:
            # Retry with upsampling for photos where the face is small
            face_locations = face_recognition.face_locations(
                image, number_of_times_to_upsample=2, model="hog")

        if len(face_locations) == 0:
            print(f"  [WARNING] No face found, skipping: {photo_path}")
            return None

        if len(face_locations) > 1:
            # Keep only the largest face; the main subject is usually
            # the biggest one in the photo (e.g. bystanders in background)
            print(f"  [WARNING] Multiple faces found, using the largest one: {photo_path}")
            face_locations = [max(
                face_locations,
                key=lambda loc: (loc[2] - loc[0]) * (loc[1] - loc[3]),
            )]

        encodings = face_recognition.face_encodings(image, known_face_locations=face_locations)
        if len(encodings) == 0:
            print(f"  [WARNING] Could not extract encoding, skipping: {photo_path}")
            return None

        return encodings[0]

    except Exception as error:
        print(f"  [ERROR] Failed to process photo ({photo_path}): {error}")
        return None


def train_dataset(dataset_dir=DATASET_DIR):
    """
    Walks through all person folders under dataset/, extracts an encoding
    for each photo and returns the (encodings, names) lists.

    ALL vectors per person are kept (no averaging); the recognition step
    compares them using a nearest-neighbor approach.
    """
    all_encodings = []
    all_names = []

    if not os.path.isdir(dataset_dir):
        print(f"[ERROR] Directory '{dataset_dir}' not found. Create the dataset folder first.")
        return all_encodings, all_names

    person_folders = sorted(
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )

    if not person_folders:
        print(f"[ERROR] No person folders found under '{dataset_dir}'.")
        return all_encodings, all_names

    for person_name in person_folders:
        person_dir = os.path.join(dataset_dir, person_name)
        photos = sorted(
            f for f in os.listdir(person_dir)
            if f.lower().endswith(VALID_EXTENSIONS)
        )

        print(f"\n[INFO] Processing '{person_name}' ({len(photos)} photos)...")

        successful = 0
        for photo_name in photos:
            photo_path = os.path.join(person_dir, photo_name)
            encoding = extract_encoding_from_photo(photo_path)
            if encoding is not None:
                all_encodings.append(encoding)
                all_names.append(person_name)
                successful += 1

        print(f"[INFO] Successfully processed {successful}/{len(photos)} photos for '{person_name}'.")

    return all_encodings, all_names


def save_encodings(encodings, names, output_path=ENCODINGS_PATH):
    """Saves the encoding and name lists to a pickle file."""
    data = {"encodings": encodings, "names": names}
    with open(output_path, "wb") as f:
        pickle.dump(data, f)
    print(f"\n[INFO] Saved {len(encodings)} encodings to '{output_path}'.")


def main():
    print("[INFO] Training started...")
    encodings, names = train_dataset()

    if not encodings:
        print("[ERROR] No encodings extracted. Check the dataset folder and photos.")
        return

    save_encodings(encodings, names)
    print(f"[INFO] Training completed. Known people: {sorted(set(names))}")


if __name__ == "__main__":
    main()
