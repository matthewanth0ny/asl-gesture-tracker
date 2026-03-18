# Real-Time Multimodal Gesture Capture System

A real-time ASL (American Sign Language) gesture tracking and training data collection system built with MediaPipe, OpenCV, and CustomTkinter.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Overview

This project contains two tools:

- **`asl_tracker.py`** — Real-time pose, face, and hand landmark tracker with a full dashboard GUI showing expression detection, head motion analysis, and finger-to-face touch events.
- **`asl_collect.py`** — Training data collector that guides you through signing target words/letters and saves landmark coordinates to a CSV file for machine learning.

## Features

### Tracker (`asl_tracker.py`)
- Simultaneous face (478 landmarks), hand (21 per hand), and pose (33 landmarks) tracking
- Facial expression detection via blendshapes (smile, frown, open mouth)
- Head motion detection (nod, shake)
- Finger-to-face touch event detection with confidence scoring
- Live FPS counter, confidence bars, and sign event log
- Recording mode with frame counter
- Automatic fallback across multiple MediaPipe backends

### Data Collector (`asl_collect.py`)
- Guided collection workflow with target word display
- Keyboard and button controls for fast data capture
- Per-word progress tracking with visual indicators
- Appends to existing CSV files (resume sessions)
- Flattened landmark vector output ready for ML pipelines

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/matthewanth0ny/asl-gesture-capture.git
cd asl-gesture-capture
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (macOS only) Fix SSL certificates

If you get SSL errors when models try to download, run:

```bash
pip install certifi
# Or, if using the system Python framework:
# /Applications/Python\ 3.x/Install\ Certificates.command
```

## Usage

### Real-Time Tracker

```bash
python asl_tracker.py
```

Options:
| Flag | Description |
|------|-------------|
| `--camera N` | Camera index (default: `0`) |
| `--strict-holistic` | Fail if the holistic model isn't available (no fallback) |

Keyboard shortcuts inside the app:
- **R** — Toggle recording
- **Q** — Quit

### Data Collector

```bash
python asl_collect.py
```

Options:
| Flag | Description |
|------|-------------|
| `--words "Hello,Yes,No"` | Comma-separated word list (default: A–Z + common phrases) |
| `--samples 30` | Target samples per word (default: `30`) |
| `--output path.csv` | Output CSV path (default: `asl_training_data.csv`) |
| `--camera N` | Camera index (default: `0`) |

Keyboard shortcuts inside the app:
- **SPACE** — Capture a sample
- **N / →** — Next word
- **P / ←** — Previous word
- **Q / ESC** — Save and quit

## MediaPipe Models

On first run, the required MediaPipe `.task` model files are automatically downloaded from Google's servers and cached in a `.mediapipe_models/` folder next to the scripts. This folder is git-ignored.

To store models in a custom location, set the environment variable:

```bash
export ASL_MODEL_DIR=/path/to/your/models
```

## CSV Output Format

The collector produces a CSV with this structure:

| Column | Count | Description |
|--------|-------|-------------|
| `label` | 1 | The target word/letter |
| `timestamp` | 1 | Capture time |
| `hand_left_*` | 63 | Left hand landmarks (21 × x,y,z) |
| `hand_right_*` | 63 | Right hand landmarks (21 × x,y,z) |
| `pose_*` | 132 | Pose landmarks (33 × x,y,z,vis) |
| `face_*` | 1434 | Face landmarks (478 × x,y,z) |

All coordinates are normalized 0–1 as provided by MediaPipe. Frames where no hands are detected are rejected.

## Troubleshooting

**Camera not found?** Try a different index: `--camera 1`

**SSL/download errors on macOS?** Install `certifi` (`pip install certifi`) or run the Install Certificates command for your Python version.

**Slow performance?** MediaPipe runs on CPU by default. Close other camera-using apps. Reducing window size can also help.

**`HolisticLandmarker` not available?** Older MediaPipe versions may lack the holistic task API. The tracker automatically falls back to running face + hand + pose models separately. Upgrade with `pip install --upgrade mediapipe` for best results.

## License

MIT
