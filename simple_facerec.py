"""
simple_facerec.py
-----------------
Core face recognition module.
Handles loading known face encodings and detecting faces in video frames.
"""

import os
import glob
import logging

import cv2
import numpy as np
import face_recognition

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class SimpleFacerec:
    """
    A lightweight face recognition engine built on top of the face_recognition library.

    Attributes:
        known_face_encodings (list): 128-d face encodings for all known individuals.
        known_face_names (list): Names corresponding to each encoding.
        frame_resizing (float): Scale factor applied before detection (speeds up processing).
        tolerance (float): Match threshold — lower = stricter. Default 0.5 works well.
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, frame_resizing: float = 0.25, tolerance: float = 0.5):
        self.known_face_encodings: list = []
        self.known_face_names: list = []
        self.frame_resizing = frame_resizing
        self.tolerance = tolerance

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_encoding_images(self, images_path: str) -> None:
        """
        Scan *images_path* for face images, encode each face, and store
        the encoding together with the filename (used as the person's name).

        Args:
            images_path: Directory containing one reference image per person.
                         The filename (without extension) becomes the displayed name.

        Raises:
            FileNotFoundError: If *images_path* does not exist.
        """
        if not os.path.isdir(images_path):
            raise FileNotFoundError(f"Image directory not found: {images_path}")

        all_files = glob.glob(os.path.join(images_path, "*.*"))
        image_files = [
            f for f in all_files
            if os.path.splitext(f)[1].lower() in self.SUPPORTED_EXTENSIONS
        ]

        if not image_files:
            logger.warning("No supported image files found in '%s'.", images_path)
            return

        logger.info("Found %d image(s) to encode.", len(image_files))
        loaded, skipped = 0, 0

        for img_path in image_files:
            name = os.path.splitext(os.path.basename(img_path))[0]
            img = cv2.imread(img_path)

            if img is None:
                logger.warning("Could not read image: %s — skipping.", img_path)
                skipped += 1
                continue

            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_img)

            if not encodings:
                logger.warning("No face detected in '%s' — skipping.", img_path)
                skipped += 1
                continue

            self.known_face_encodings.append(encodings[0])
            self.known_face_names.append(name)
            loaded += 1
            logger.info("  ✓ Encoded: %s", name)

        logger.info("Done — %d loaded, %d skipped.", loaded, skipped)

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect_known_faces(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, list[str], list[float]]:
        """
        Detect and identify all faces in *frame*.

        The frame is downscaled by *self.frame_resizing* before detection for
        speed, then face coordinates are rescaled back to the original resolution.

        Args:
            frame: BGR image (as returned by cv2.VideoCapture.read()).

        Returns:
            face_locations : (N, 4) int array — each row is (top, right, bottom, left).
            face_names     : list of N name strings ("Unknown" for unrecognised faces).
            confidences    : list of N floats — similarity score (1 − face_distance).
        """
        if not self.known_face_encodings:
            logger.warning("No known faces loaded. Call load_encoding_images() first.")
            return np.array([]), [], []

        # --- Downscale for speed ---
        small_frame = cv2.resize(
            frame, (0, 0), fx=self.frame_resizing, fy=self.frame_resizing
        )
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # --- Locate & encode faces in the small frame ---
        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        face_names: list[str] = []
        confidences: list[float] = []

        for face_encoding in face_encodings:
            distances = face_recognition.face_distance(
                self.known_face_encodings, face_encoding
            )
            best_idx = int(np.argmin(distances))
            best_distance = float(distances[best_idx])
            confidence = round(1.0 - best_distance, 2)

            if best_distance <= self.tolerance:
                name = self.known_face_names[best_idx]
            else:
                name = "Unknown"
                confidence = 0.0

            face_names.append(name)
            confidences.append(confidence)

        # --- Rescale coordinates back to original frame size ---
        face_locations_arr = np.array(face_locations, dtype=float)
        if face_locations_arr.size:
            face_locations_arr /= self.frame_resizing

        return face_locations_arr.astype(int), face_names, confidences
