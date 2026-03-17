"""
main_video.py
-------------
Real-time face recognition via webcam.

Controls:
    ESC  — quit
    S    — save a screenshot to ./screenshots/
    R    — reload known faces from the images/ folder (hot-reload)
"""

import os
import time
import datetime

import cv2

from simple_facerec import SimpleFacerec

# ── Configuration ──────────────────────────────────────────────────────────────
IMAGES_DIR = "images/"
SCREENSHOT_DIR = "screenshots/"
WINDOW_TITLE = "Face Recognition — ESC to quit | S to screenshot | R to reload"

# Colours  (BGR)
COLOR_KNOWN   = (0, 200, 80)    # green  — recognised face
COLOR_UNKNOWN = (0, 60, 220)    # red    — unknown face
COLOR_HUD     = (255, 255, 255) # white  — HUD text
FONT          = cv2.FONT_HERSHEY_DUPLEX

# ── Setup ──────────────────────────────────────────────────────────────────────
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

sfr = SimpleFacerec(frame_resizing=0.25, tolerance=0.5)
sfr.load_encoding_images(IMAGES_DIR)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Check your camera index.")

# FPS tracking
fps_start = time.time()
fps_frame_count = 0
fps_display = 0.0


def draw_face(frame, loc, name: str, confidence: float) -> None:
    """Draw bounding box + label for a single detected face."""
    top, right, bottom, left = loc
    color = COLOR_KNOWN if name != "Unknown" else COLOR_UNKNOWN

    # Bounding box
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    # Label background pill
    label = f"{name}  {int(confidence * 100)}%" if name != "Unknown" else "Unknown"
    (text_w, text_h), _ = cv2.getTextSize(label, FONT, 0.65, 1)
    cv2.rectangle(frame, (left, top - text_h - 14), (left + text_w + 10, top), color, -1)
    cv2.putText(frame, label, (left + 5, top - 6), FONT, 0.65, (255, 255, 255), 1)


def draw_hud(frame, fps: float, known_count: int) -> None:
    """Overlay FPS and stats in the top-right corner."""
    h, w = frame.shape[:2]
    lines = [
        f"FPS: {fps:.1f}",
        f"Known faces: {known_count}",
        datetime.datetime.now().strftime("%H:%M:%S"),
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (w - 200, 28 + i * 26), FONT, 0.6, COLOR_HUD, 1, cv2.LINE_AA)


# ── Main loop ──────────────────────────────────────────────────────────────────
print(f"\n{'─'*52}")
print("  Real-Time Face Recognition")
print(f"  Known faces loaded : {len(sfr.known_face_names)}")
print(f"  Names              : {', '.join(sfr.known_face_names) or 'none'}")
print(f"{'─'*52}")
print("  ESC → quit   |   S → screenshot   |   R → reload faces")
print(f"{'─'*52}\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read from camera.")
        break

    # ── Face detection & recognition ──────────────────────────────────────────
    face_locations, face_names, confidences = sfr.detect_known_faces(frame)

    for loc, name, conf in zip(face_locations, face_names, confidences):
        draw_face(frame, loc, name, conf)

    # ── FPS calculation ────────────────────────────────────────────────────────
    fps_frame_count += 1
    elapsed = time.time() - fps_start
    if elapsed >= 1.0:
        fps_display = fps_frame_count / elapsed
        fps_frame_count = 0
        fps_start = time.time()

    draw_hud(frame, fps_display, len(sfr.known_face_names))

    cv2.imshow(WINDOW_TITLE, frame)

    # ── Key handling ───────────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key == 27:                       # ESC — quit
        print("Exiting…")
        break

    elif key == ord("s"):               # S — screenshot
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SCREENSHOT_DIR, f"screenshot_{ts}.jpg")
        cv2.imwrite(path, frame)
        print(f"[Screenshot] Saved → {path}")

    elif key == ord("r"):               # R — hot-reload known faces
        print("[Reload] Re-loading face encodings…")
        sfr.known_face_encodings.clear()
        sfr.known_face_names.clear()
        sfr.load_encoding_images(IMAGES_DIR)
        print(f"[Reload] Done — {len(sfr.known_face_names)} face(s) loaded.")

cap.release()
cv2.destroyAllWindows()
