# 🎭 Real-Time Face Recognition System

A real-time face recognition system built with Python, OpenCV, and the `face_recognition` library. Detects and identifies known individuals from a live webcam feed with confidence scores, FPS display, and hot-reload support.

---

## ✨ Features

- ✅ Real-time face detection and recognition via webcam
- ✅ Confidence score displayed per face (e.g. "Messi 94%")
- ✅ Unknown face detection
- ✅ Live FPS counter and timestamp HUD
- ✅ Screenshot capture with one keypress (`S`)
- ✅ Hot-reload known faces without restarting (`R`)
- ✅ Side-by-side image comparison with similarity score
- ✅ Clean, modular codebase — easy to extend

---

## 📁 Project Structure

```
face-recognition-attendance/
│
├── simple_facerec.py       # Core recognition engine (class SimpleFacerec)
├── main_video.py           # Live webcam recognition
├── image_comparison.py     # Compare two face images
│
├── images/                 # 📂 Add one reference photo per person here
│   ├── John_Doe.jpg        #    Filename = displayed name
│   └── Jane_Smith.jpg
│
├── screenshots/            # Auto-created when you press S
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/atdorry/face-recognition-attendance.git
cd face-recognition-attendance
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `face_recognition` requires `dlib`. On Windows, install the prebuilt wheel:
> ```bash
> pip install dlib‑19.24.2‑cp311‑cp311‑win_amd64.whl
> ```
> Or use `cmake` + Visual Studio Build Tools and build from source.

### 3. Add your reference images

Drop one clear, front-facing photo per person into the `images/` folder.
The **filename** (without extension) becomes the name displayed on screen.

```
images/
  Messi.jpg
  Ronaldo.jpg
  YourName.jpg
```

### 4. Run the live recognition

```bash
python main_video.py
```

| Key | Action |
|-----|--------|
| `ESC` | Quit |
| `S` | Save screenshot |
| `R` | Reload known faces (hot-reload) |

---

## 🔍 Image Comparison

Compare two photos to check if they're the same person:

```bash
python image_comparison.py --img1 photo1.jpg --img2 photo2.jpg
```

Output example:
```
──────────────────────────────────────────────
  Face Comparison Result
──────────────────────────────────────────────
  Image 1    : photo1.jpg
  Image 2    : photo2.jpg
  Distance   : 0.3241  (threshold ≤ 0.5)
  Similarity : 67.6%
  Match      : ✅  SAME PERSON
──────────────────────────────────────────────
```

You can also adjust the strictness:
```bash
python image_comparison.py --img1 a.jpg --img2 b.jpg --tolerance 0.4
```

---

## ⚙️ Configuration

Open `simple_facerec.py` or pass arguments directly:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `frame_resizing` | `0.25` | Downscale factor before detection (higher = slower but more accurate) |
| `tolerance` | `0.50` | Match threshold — lower is stricter |

---

## 📦 Requirements

```
face_recognition
opencv-python
numpy
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🧠 How It Works

1. **Encoding phase** — each reference image is processed by a ResNet model to produce a 128-dimensional face embedding.
2. **Detection phase** — every video frame is downscaled (for speed), then all faces are located using HOG + Linear SVM.
3. **Matching phase** — each detected face encoding is compared against all known encodings using Euclidean distance. The closest match below the tolerance threshold wins.
4. **Display phase** — bounding boxes, names, and confidence scores are drawn back on the full-resolution frame.

---

## 📸 Demo

| Recognised | Unknown |
|---|---|
| Green box + name + confidence % | Red box + "Unknown" |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

## 👤 Author

**Abdelrahman Tamer Dorry**
AI Engineering Student — Galala University
[LinkedIn](https://www.linkedin.com/in/abdelrahman-dorry) · [GitHub](https://github.com/atdorry)
