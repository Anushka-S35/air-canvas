# 🎨 Air Canvas

A real-time hand-gesture drawing application built with **Python, OpenCV, MediaPipe, and NumPy**.

Draw in the air using your index finger and watch your movements appear on a virtual canvas in real time. Air Canvas uses hand tracking to turn simple gestures into drawing controls, without requiring a mouse or touchscreen.

## ✨ Features

- **Live Webcam Feed:** Mirrored camera view for a natural selfie experience.
- **Real-Time Hand Tracking:** Tracks a single hand using MediaPipe Hands.
- **Finger-Based Drawing:** Draw smooth lines using your index fingertip (landmark 8).
- **Gesture-Based Color Selection:** Use two fingers to enter color-selection mode.
- **Multiple Drawing Colors:** Blue, Green, Red, Yellow, Purple, White, and Eraser.
- **Open-Palm Canvas Clearing:** Clear the canvas using an open-palm gesture.
- **Live HUD:** Displays FPS, drawing mode, status, and brush thickness.

## 🖐️ Hand Gestures

| Gesture | Action |
|---|---|
| Index finger raised | Draw smooth lines |
| Index + Middle fingers raised | Enter color-selection mode |
| Open palm (four fingers raised) | Clear the canvas |

**Color selection:** While in selection mode, hover over a color or eraser button in the on-screen palette to select it.

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` | Quit the application |
| `ESC` | Quit the application |
| `C` | Clear the canvas |
| `+` or `=` | Increase brush thickness |
| `-` | Decrease brush thickness |

Brush thickness can be increased up to 100.

## 🛠️ Tech Stack

- **Python** – Core application logic
- **OpenCV** – Webcam input, image processing, and rendering
- **MediaPipe** – Real-time hand landmark detection
- **NumPy** – Canvas and image-array operations

## 📁 Project Structure

```text
air_canvas/
├── main.py
├── requirements.txt
└── README.md
```

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/Anushka-S35/air-canvas.git
cd air-canvas
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Python 3.9 compatibility note:** MediaPipe 0.10.14 may encounter a JAX bytecode compilation issue in some Python 3.9 environments. If installation fails with a `SyntaxError` involving `match` statements, try:

```bash
pip install --no-compile -r requirements.txt
```

Python 3.10 or newer is recommended.

**OpenCV note:** This project requires OpenCV with GUI support. The requirements install `opencv-contrib-python`. If you previously installed the headless package, remove it first:

```bash
pip uninstall -y opencv-python-headless
```

### 4. Run Air Canvas

```bash
python main.py
```

Make sure your webcam is connected and accessible.

### 5. Exit the application

Press `Q` or `ESC` while the application window is focused.

## 🔧 Troubleshooting

**Camera not opening**
- Close other applications currently using the webcam.
- Grant camera access to your terminal or IDE.
- Check camera permissions under **System Settings → Privacy & Security → Camera** on macOS.

**OpenCV `cv2.imshow()` errors**
- Make sure you have installed `opencv-contrib-python` with GUI support.
- Avoid conflicting OpenCV packages, especially headless variants.

**Hand not detected**
- Ensure sufficient lighting.
- Keep your hand fully visible within the webcam frame.
- Avoid placing your hand too close to the camera.

## 💡 Project Overview

Air Canvas explores the use of computer vision and hand gestures to create a more natural and interactive drawing experience.

It combines real-time image processing, hand landmark detection, and gesture recognition to transform ordinary hand movements into digital artwork.

---

**Built with Python, curiosity, and a little computer vision magic. 💜**
