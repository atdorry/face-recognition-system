"""
image_comparison.py
-------------------
Compare two face images and report whether they belong to the same person,
along with a similarity confidence score.

Usage:
    python image_comparison.py
    python image_comparison.py --img1 path/to/a.jpg --img2 path/to/b.jpg

Press any key to close the display window.
"""

import argparse
import sys

import cv2
import numpy as np
import face_recognition


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_and_encode(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load an image from *image_path* and return (bgr_image, face_encoding).

    Raises:
        FileNotFoundError : if the file cannot be read by OpenCV.
        ValueError        : if no face is detected in the image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: '{image_path}'")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)

    if not encodings:
        raise ValueError(f"No face detected in '{image_path}'. "
                         "Please use a clear, front-facing photo.")

    if len(encodings) > 1:
        print(f"[Warning] Multiple faces found in '{image_path}'. "
              "Using the first detected face.")

    return img, encodings[0]


def annotate_image(img: np.ndarray, label: str, color: tuple) -> np.ndarray:
    """Resize to a fixed height and stamp a label at the bottom."""
    target_h = 400
    scale = target_h / img.shape[0]
    resized = cv2.resize(img, (int(img.shape[1] * scale), target_h))

    # Semi-transparent label bar
    overlay = resized.copy()
    bar_h = 40
    cv2.rectangle(overlay, (0, target_h - bar_h), (resized.shape[1], target_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, resized, 0.4, 0, resized)
    cv2.putText(resized, label, (10, target_h - 12),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 1, cv2.LINE_AA)
    return resized


# ── Core comparison ────────────────────────────────────────────────────────────

def compare_faces(img1_path: str, img2_path: str, tolerance: float = 0.5) -> None:
    """
    Load, encode, and compare two face images.

    Prints the result and similarity score, and displays both images side-by-side.

    Args:
        img1_path  : Path to the first image.
        img2_path  : Path to the second image.
        tolerance  : Distance threshold — faces closer than this are considered a match.
                     Lower = stricter (default 0.5).
    """
    # Load images & encodings
    img1, enc1 = load_and_encode(img1_path)
    img2, enc2 = load_and_encode(img2_path)

    # Compare
    distance   = float(face_recognition.face_distance([enc1], enc2)[0])
    confidence = round((1.0 - distance) * 100, 1)   # convert to percentage
    is_match   = distance <= tolerance

    # ── Console output ─────────────────────────────────────────────────────────
    print("\n" + "─" * 46)
    print("  Face Comparison Result")
    print("─" * 46)
    print(f"  Image 1    : {img1_path}")
    print(f"  Image 2    : {img2_path}")
    print(f"  Distance   : {distance:.4f}  (threshold ≤ {tolerance})")
    print(f"  Similarity : {confidence}%")
    print(f"  Match      : {'✅  SAME PERSON' if is_match else '❌  DIFFERENT PERSON'}")
    print("─" * 46 + "\n")

    # ── Visual output ──────────────────────────────────────────────────────────
    color        = (0, 200, 80) if is_match else (0, 60, 220)
    verdict_text = f"MATCH  {confidence}%" if is_match else f"NO MATCH  {confidence}%"

    panel1 = annotate_image(img1, f"Image 1 — {img1_path}", color)
    panel2 = annotate_image(img2, f"Image 2 — {img2_path}", color)

    # Join panels with a thin divider
    divider = np.full((400, 4, 3), 60, dtype=np.uint8)
    combined = np.hstack([panel1, divider, panel2])

    # Verdict banner at the top
    banner_h = 44
    banner = np.zeros((banner_h, combined.shape[1], 3), dtype=np.uint8)
    cv2.putText(banner, verdict_text,
                (combined.shape[1] // 2 - 120, 30),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)
    output = np.vstack([banner, combined])

    cv2.imshow("Face Comparison — press any key to close", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two face images and report similarity."
    )
    parser.add_argument("--img1", default="Messi.webp",
                        help="Path to the first image (default: Messi.webp)")
    parser.add_argument("--img2", default="images/Messi.webp",
                        help="Path to the second image (default: images/Messi.webp)")
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="Match threshold 0–1, lower = stricter (default: 0.5)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        compare_faces(args.img1, args.img2, args.tolerance)
    except (FileNotFoundError, ValueError) as e:
        print(f"[Error] {e}")
        sys.exit(1)
