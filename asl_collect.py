"""
asl_collect.py — ASL Training Data Collector
=============================================
Shows a target word/letter on screen. You sign it, then press SPACE to
capture a sample. Each sample saves all hand + pose + face landmark
coordinates as one row in a CSV file, labelled with the target word.

Controls:
  SPACE       — capture current frame as a sample
  N / →       — skip to next word without capturing
  P / ←       — go back to previous word
  R           — repeat current word (reshuffle its position)
  Q / ESC     — quit and save

Usage:
  python asl_collect.py
  python asl_collect.py --words "hello,yes,no,thank you,please" --samples 30
  python asl_collect.py --output my_data.csv
"""

import argparse
import csv
import inspect
import os
import ssl
import sys
import time
import threading
import tkinter as tk
from collections import deque
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")

try:
    import mediapipe as mp
except ImportError as e:
    raise SystemExit(
        "MediaPipe is required.\n"
        "Install: pip install mediapipe"
    ) from e

try:
    import customtkinter as ctk
    from PIL import Image, ImageTk
except ImportError as e:
    raise SystemExit(
        "customtkinter and Pillow are required.\n"
        "Install: pip install customtkinter pillow"
    ) from e


# ── Default word list ──────────────────────────────────────────────────────────

DEFAULT_WORDS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "Hello", "Yes", "No", "Please", "Thank You",
    "Sorry", "Help", "Stop", "Good", "Bad",
]

# ── Colors ─────────────────────────────────────────────────────────────────────

BG_DARK   = "#0f172a"
BG_MID    = "#111827"
BG_CARD   = "#1e2a3a"
ACCENT    = "#3b82f6"
ACCENT2   = "#22c55e"
TEXT_MAIN = "#f1f5f9"
TEXT_SUB  = "#94a3b8"
RED       = "#ef4444"
ORANGE    = "#f59e0b"


# ── MediaPipe setup ────────────────────────────────────────────────────────────

MODEL_URLS = {
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}

# ── Model cache directory ──────────────────────────────────────────────────────
# Models are downloaded once and cached here. Override with the
# ASL_MODEL_DIR environment variable if you want them stored elsewhere.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / ".mediapipe_models"
MODEL_DIR = Path(os.environ.get("ASL_MODEL_DIR", str(DEFAULT_MODEL_DIR)))

FINGERTIP_IDS = {
    "thumb": (4, 3), "index": (8, 6), "middle": (12, 10),
    "ring": (16, 14), "pinky": (20, 18),
}


def ensure_model(name: str, model_dir: Path) -> Path:
    """Download a MediaPipe model if it isn't already cached locally."""
    def download(url, dst, context=None):
        with urlopen(url, context=context, timeout=30) as r:
            dst.write_bytes(r.read())

    model_dir.mkdir(parents=True, exist_ok=True)
    out = model_dir / f"{name}_landmarker.task"
    if out.exists():
        return out

    print(f"[INFO] Downloading {name} model to {out} …")
    try:
        download(MODEL_URLS[name], out)
    except Exception:
        # Some systems (notably macOS) need an explicit certificate bundle.
        try:
            import certifi
            download(MODEL_URLS[name], out,
                     context=ssl.create_default_context(cafile=certifi.where()))
        except Exception:
            try:
                print(f"[WARN] TLS verification failed for {name}; retrying without verification.")
                download(MODEL_URLS[name], out,
                         context=ssl._create_unverified_context())
            except Exception as e:
                raise SystemExit(
                    f"Could not download {name} model.\n"
                    f"Error: {e}\n\n"
                    f"You can download it manually from:\n"
                    f"  {MODEL_URLS[name]}\n"
                    f"and place it at:\n"
                    f"  {out}"
                )
    return out


def _safe_create_options(opts_cls, required, optional):
    params = inspect.signature(opts_cls).parameters
    kw = dict(required)
    for k, v in optional.items():
        if k in params:
            kw[k] = v
    return opts_cls(**kw)


class LandmarkTracker:
    """Lightweight wrapper around the three MediaPipe task landmarkers."""

    def __init__(self):
        self.vision    = mp.tasks.vision
        self.base_opts = mp.tasks.BaseOptions
        self.mode      = self.vision.RunningMode.VIDEO
        self.cpu       = self.base_opts.Delegate.CPU
        self.model_dir = MODEL_DIR
        self.t0        = time.monotonic()
        self._init()

    def _init(self):
        face_model = ensure_model("face", self.model_dir)
        hand_model = ensure_model("hand", self.model_dir)
        pose_model = ensure_model("pose", self.model_dir)

        self.face_lm = self.vision.FaceLandmarker.create_from_options(
            _safe_create_options(self.vision.FaceLandmarkerOptions,
                {"base_options": self.base_opts(model_asset_path=str(face_model), delegate=self.cpu),
                 "running_mode": self.mode},
                {"num_faces": 1, "output_face_blendshapes": False,
                 "min_face_detection_confidence": 0.5,
                 "min_face_presence_confidence": 0.5,
                 "min_tracking_confidence": 0.5}))

        self.hand_lm = self.vision.HandLandmarker.create_from_options(
            _safe_create_options(self.vision.HandLandmarkerOptions,
                {"base_options": self.base_opts(model_asset_path=str(hand_model), delegate=self.cpu),
                 "running_mode": self.mode},
                {"num_hands": 2,
                 "min_hand_detection_confidence": 0.5,
                 "min_hand_presence_confidence": 0.5,
                 "min_tracking_confidence": 0.5}))

        self.pose_lm = self.vision.PoseLandmarker.create_from_options(
            _safe_create_options(self.vision.PoseLandmarkerOptions,
                {"base_options": self.base_opts(model_asset_path=str(pose_model), delegate=self.cpu),
                 "running_mode": self.mode},
                {"num_poses": 1,
                 "min_pose_detection_confidence": 0.5,
                 "min_pose_presence_confidence": 0.5,
                 "min_tracking_confidence": 0.5}))

    def process(self, frame: np.ndarray) -> dict:
        h, w = frame.shape[:2]
        rgb      = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms    = int((time.monotonic() - self.t0) * 1000)

        # Face
        face_lms = []
        try:
            r = self.face_lm.detect_for_video(mp_image, ts_ms)
            face_lms = r.face_landmarks
        except Exception:
            pass

        # Hands
        hand_lms  = []
        handedness = []
        try:
            r = self.hand_lm.detect_for_video(mp_image, ts_ms)
            hand_lms  = r.hand_landmarks
            handedness = r.handedness
        except Exception:
            pass

        # Pose
        pose_lms = []
        try:
            r = self.pose_lm.detect_for_video(mp_image, ts_ms)
            pose_lms = r.pose_landmarks
        except Exception:
            pass

        # Draw overlays
        if pose_lms:
            self._draw(frame, pose_lms[0],
                       self.vision.PoseLandmarksConnections.POSE_LANDMARKS,
                       (0,255,0), (0,170,0), 2, 2)
        if face_lms:
            self._draw(frame, face_lms[0],
                       self.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                       None, (200,200,200), 0, 1, draw_pts=False)
        for hand in hand_lms:
            self._draw(frame, hand,
                       self.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                       (0,0,255), (255,255,255), 3, 2)

        return {
            "face_lms":  face_lms,
            "hand_lms":  hand_lms,
            "handedness": handedness,
            "pose_lms":  pose_lms,
            "has_face":  bool(face_lms),
            "has_hands": bool(hand_lms),
            "has_pose":  bool(pose_lms),
            "frame":     frame,
            "w": w, "h": h,
        }

    def _draw(self, frame, landmarks, connections,
              pt_color, line_color, pt_r, thickness, draw_pts=True):
        h, w = frame.shape[:2]
        pts = [(int(lm.x*w), int(lm.y*h)) for lm in landmarks]
        if connections:
            for c in connections:
                a = int(c.start) if hasattr(c,"start") else int(c[0])
                b = int(c.end)   if hasattr(c,"end")   else int(c[1])
                if 0<=a<len(pts) and 0<=b<len(pts):
                    cv.line(frame, pts[a], pts[b], line_color, thickness, cv.LINE_AA)
        if draw_pts and pt_color:
            for p in pts:
                cv.circle(frame, p, pt_r, pt_color, -1, cv.LINE_AA)

    def close(self):
        for lm in (self.face_lm, self.hand_lm, self.pose_lm):
            if lm and hasattr(lm, "close"):
                lm.close()


# ── CSV landmark extraction ────────────────────────────────────────────────────

def landmarks_to_row(result: dict) -> list[float] | None:
    """
    Flatten all detected landmarks into a single list of floats.
    Returns None if no hands are detected (hands are the most important signal).
    Layout: [hand1_x0,y0,z0, ...x20,y20,z20,  hand2_x0... (zeros if absent),
             pose_x0,y0,z0,vis0 ... x32,  face_x0,y0,z0 ... x477]
    All coordinates are normalised (0-1) as provided by MediaPipe.
    """
    row: list[float] = []

    # ── Hands (2 slots, left then right, zeros if absent) ──
    hand_data: dict[str, list] = {"left": [], "right": []}
    for i, hand in enumerate(result["hand_lms"]):
        label = "left"
        if i < len(result["handedness"]) and result["handedness"][i]:
            label = str(getattr(result["handedness"][i][0],
                                "category_name", "left")).lower()
        coords = []
        for lm in hand:
            coords.extend([lm.x, lm.y, lm.z])
        hand_data[label] = coords

    for side in ("left", "right"):
        if hand_data[side]:
            row.extend(hand_data[side])
        else:
            row.extend([0.0] * (21 * 3))  # 21 landmarks × 3 coords

    if not result["has_hands"]:
        return None  # Reject frames with no hands

    # ── Pose (33 landmarks × 4: x,y,z,visibility) ──
    if result["pose_lms"]:
        for lm in result["pose_lms"][0]:
            row.extend([lm.x, lm.y, lm.z, getattr(lm, "visibility", 0.0)])
    else:
        row.extend([0.0] * (33 * 4))

    # ── Face (478 landmarks × 3) ──
    if result["face_lms"]:
        for lm in result["face_lms"][0]:
            row.extend([lm.x, lm.y, lm.z])
    else:
        row.extend([0.0] * (478 * 3))

    return row


def build_csv_header() -> list[str]:
    cols: list[str] = ["label", "timestamp"]
    for side in ("left", "right"):
        for i in range(21):
            for ax in ("x","y","z"):
                cols.append(f"hand_{side}_{i}_{ax}")
    for i in range(33):
        for ax in ("x","y","z","vis"):
            cols.append(f"pose_{i}_{ax}")
    for i in range(478):
        for ax in ("x","y","z"):
            cols.append(f"face_{i}_{ax}")
    return cols


# ── Main GUI ───────────────────────────────────────────────────────────────────

class CollectorApp(ctk.CTk):
    def __init__(self, words: list[str], samples_per_word: int,
                 output_path: Path, camera_index: int = 0):
        super().__init__()
        self.words            = words
        self.samples_per_word = samples_per_word
        self.output_path      = output_path
        self.camera_index     = camera_index

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("ASL Data Collector")
        self.geometry("1200x780")
        self.minsize(800, 560)
        self.configure(fg_color=BG_DARK)

        # State
        self._word_index   = 0
        self._counts       = {w: 0 for w in words}
        self._running      = True
        self._photo        = None
        self._flash_color  = None
        self._flash_until  = 0.0
        self._capture_flag = False

        # CSV
        self._csv_file   = None
        self._csv_writer = None
        self._open_csv()

        # Tracker
        self.tracker = LandmarkTracker()

        # Camera
        self.cap = cv.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise SystemExit(
                f"Could not open camera index {camera_index}.\n"
                "Try a different index with --camera 1 (or 2, 3, …)"
            )

        self._build_ui()

        # Threads
        self._frame_lock    = threading.Lock()
        self._latest_frame  = None
        self._result_lock   = threading.Lock()
        self._latest_result = None

        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()

        self.after(33, self._ui_update)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Key bindings
        self.bind("<space>",   lambda e: self._do_capture())
        self.bind("<n>",       lambda e: self._next_word())
        self.bind("<N>",       lambda e: self._next_word())
        self.bind("<Right>",   lambda e: self._next_word())
        self.bind("<p>",       lambda e: self._prev_word())
        self.bind("<P>",       lambda e: self._prev_word())
        self.bind("<Left>",    lambda e: self._prev_word())
        self.bind("<q>",       lambda e: self._on_close())
        self.bind("<Q>",       lambda e: self._on_close())
        self.bind("<Escape>",  lambda e: self._on_close())

    # ── CSV ────────────────────────────────────────────────────────────────────

    def _open_csv(self):
        new_file = not self.output_path.exists()
        self._csv_file   = open(self.output_path, "a", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        if new_file:
            self._csv_writer.writerow(build_csv_header())
            self._csv_file.flush()
        # Load existing counts
        if not new_file:
            with open(self.output_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    lbl = row.get("label","")
                    if lbl in self._counts:
                        self._counts[lbl] += 1

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ── Left: video ──
        vid_frame = ctk.CTkFrame(self, fg_color=BG_MID, corner_radius=16)
        vid_frame.grid(row=0, column=0, padx=(14,6), pady=14, sticky="nsew")
        vid_frame.grid_rowconfigure(0, weight=1)
        vid_frame.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(vid_frame, bg="#0b1220",
                                    text="Starting camera…", fg=TEXT_SUB,
                                    font=("Helvetica", 14))
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # ── Right: sidebar ──
        sidebar = ctk.CTkScrollableFrame(self, fg_color=BG_MID,
                                          corner_radius=16, width=320)
        sidebar.grid(row=0, column=1, padx=(6,14), pady=14, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        row = 0

        # Title
        ctk.CTkLabel(sidebar, text="Data Collector",
                     font=ctk.CTkFont(size=18, weight="bold"),
                     text_color=TEXT_MAIN).grid(
            row=row, column=0, pady=(12,4), padx=12, sticky="w"); row += 1

        # ── Target word ──
        self._section(sidebar, "🎯  Sign This Word", row); row += 1

        target_card = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=12)
        target_card.grid(row=row, column=0, padx=12, pady=4, sticky="ew"); row += 1
        target_card.grid_columnconfigure(0, weight=1)

        self._target_label = ctk.CTkLabel(
            target_card, text="—",
            font=ctk.CTkFont(size=48, weight="bold"),
            text_color=ACCENT)
        self._target_label.grid(row=0, column=0, pady=(16,4))

        self._word_counter = ctk.CTkLabel(
            target_card, text="0 / 0",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_SUB)
        self._word_counter.grid(row=1, column=0, pady=(0,4))

        self._progress_bar = ctk.CTkProgressBar(
            target_card, height=8, corner_radius=4,
            progress_color=ACCENT2, fg_color="#1e3a2a")
        self._progress_bar.set(0)
        self._progress_bar.grid(row=2, column=0, padx=16, pady=(4,16), sticky="ew")

        # ── Status ──
        self._section(sidebar, "📡  Status", row); row += 1

        self._status_label = ctk.CTkLabel(
            sidebar, text="Ready",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=ACCENT2)
        self._status_label.grid(row=row, column=0, padx=16, pady=4, sticky="w"); row += 1

        self._detection_label = ctk.CTkLabel(
            sidebar, text="Hands: —   Face: —   Pose: —",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SUB)
        self._detection_label.grid(row=row, column=0, padx=16, pady=2, sticky="w"); row += 1

        # ── Overall progress ──
        self._section(sidebar, "📊  Overall Progress", row); row += 1

        prog_card = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=8)
        prog_card.grid(row=row, column=0, padx=12, pady=4, sticky="ew"); row += 1
        prog_card.grid_columnconfigure(0, weight=1)

        self._total_label = ctk.CTkLabel(
            prog_card, text="0 samples across 0 words",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MAIN)
        self._total_label.grid(row=0, column=0, padx=12, pady=(10,4), sticky="w")

        self._overall_bar = ctk.CTkProgressBar(
            prog_card, height=8, corner_radius=4,
            progress_color=ACCENT, fg_color="#1e2d4a")
        self._overall_bar.set(0)
        self._overall_bar.grid(row=1, column=0, padx=12, pady=(4,12), sticky="ew")

        # ── Word list ──
        self._section(sidebar, "📝  Word List", row); row += 1

        list_card = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=8)
        list_card.grid(row=row, column=0, padx=12, pady=4, sticky="ew"); row += 1
        list_card.grid_columnconfigure(0, weight=1)

        self._word_list_labels: list[ctk.CTkLabel] = []
        for i in range(min(8, len(self.words))):
            lbl = ctk.CTkLabel(list_card, text="",
                               font=ctk.CTkFont(size=11),
                               text_color=TEXT_SUB, anchor="w")
            lbl.grid(row=i, column=0, padx=12, pady=2, sticky="ew")
            self._word_list_labels.append(lbl)

        # ── Controls ──
        self._section(sidebar, "⌨️  Controls", row); row += 1

        ctrl_card = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=8)
        ctrl_card.grid(row=row, column=0, padx=12, pady=4, sticky="ew"); row += 1

        controls = [
            ("SPACE", "Capture sample"),
            ("N  /  →", "Next word"),
            ("P  /  ←", "Previous word"),
            ("Q  /  ESC", "Save & quit"),
        ]
        for i, (key, desc) in enumerate(controls):
            ctk.CTkLabel(ctrl_card, text=key,
                         font=ctk.CTkFont(size=11, weight="bold"),
                         text_color=ACCENT, anchor="w", width=80).grid(
                row=i, column=0, padx=(12,4), pady=4, sticky="w")
            ctk.CTkLabel(ctrl_card, text=desc,
                         font=ctk.CTkFont(size=11),
                         text_color=TEXT_SUB, anchor="w").grid(
                row=i, column=1, padx=(0,12), pady=4, sticky="w")

        # ── Capture button ──
        ctk.CTkButton(sidebar, text="Capture Sample  (SPACE)",
                      fg_color=ACCENT2, hover_color="#16a34a",
                      font=ctk.CTkFont(size=13, weight="bold"),
                      height=44, command=self._do_capture).grid(
            row=row, column=0, padx=12, pady=(12,4), sticky="ew"); row += 1

        # Nav buttons
        nav_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav_frame.grid(row=row, column=0, padx=12, pady=4, sticky="ew"); row += 1
        nav_frame.grid_columnconfigure((0,1), weight=1)

        ctk.CTkButton(nav_frame, text="← Prev",
                      fg_color=BG_CARD, hover_color="#374151",
                      font=ctk.CTkFont(size=12), height=34,
                      command=self._prev_word).grid(
            row=0, column=0, padx=(0,4), sticky="ew")
        ctk.CTkButton(nav_frame, text="Next →",
                      fg_color=BG_CARD, hover_color="#374151",
                      font=ctk.CTkFont(size=12), height=34,
                      command=self._next_word).grid(
            row=0, column=1, padx=(4,0), sticky="ew")

        # Quit
        ctk.CTkButton(sidebar, text="Save & Quit",
                      fg_color=RED, hover_color="#b91c1c",
                      font=ctk.CTkFont(size=13, weight="bold"),
                      height=38, command=self._on_close).grid(
            row=row, column=0, padx=12, pady=(8,12), sticky="ew")

        self._refresh_ui()

    def _section(self, parent, title: str, row: int):
        ctk.CTkLabel(parent, text=title,
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color=ACCENT, anchor="w").grid(
            row=row, column=0, padx=12, pady=(14,2), sticky="ew")

    # ── State helpers ──────────────────────────────────────────────────────────

    @property
    def _current_word(self) -> str:
        return self.words[self._word_index]

    def _next_word(self):
        self._word_index = (self._word_index + 1) % len(self.words)
        self._refresh_ui()

    def _prev_word(self):
        self._word_index = (self._word_index - 1) % len(self.words)
        self._refresh_ui()

    def _refresh_ui(self):
        word  = self._current_word
        count = self._counts[word]
        total_samples = sum(self._counts.values())
        total_words_done = sum(1 for c in self._counts.values()
                               if c >= self.samples_per_word)

        self._target_label.configure(text=word)
        self._word_counter.configure(
            text=f"{count} / {self.samples_per_word} samples")
        self._progress_bar.set(
            min(count / max(self.samples_per_word, 1), 1.0))

        self._total_label.configure(
            text=f"{total_samples} samples  ·  "
                 f"{total_words_done}/{len(self.words)} words complete")
        self._overall_bar.set(
            total_words_done / max(len(self.words), 1))

        start = max(0, self._word_index - 3)
        end   = start + len(self._word_list_labels)
        for i, lbl in enumerate(self._word_list_labels):
            idx = start + i
            if idx < len(self.words):
                w = self.words[idx]
                c = self._counts[w]
                done = c >= self.samples_per_word
                is_current = (idx == self._word_index)
                color = ACCENT2 if done else (ACCENT if is_current else TEXT_SUB)
                prefix = "▶ " if is_current else "  "
                lbl.configure(
                    text=f"{prefix}{w}  ({c}/{self.samples_per_word})",
                    text_color=color,
                    font=ctk.CTkFont(size=11, weight="bold" if is_current else "normal"))
            else:
                lbl.configure(text="")

    # ── Capture ────────────────────────────────────────────────────────────────

    def _do_capture(self):
        self._capture_flag = True

    def _save_sample(self, result: dict):
        row_data = landmarks_to_row(result)
        if row_data is None:
            self._flash_color = "red"
            self._flash_until = time.time() + 0.4
            self._status_label.configure(
                text="No hands detected — try again", text_color=RED)
            return

        word = self._current_word
        self._csv_writer.writerow(
            [word, time.strftime("%Y-%m-%d %H:%M:%S")] + row_data)
        self._csv_file.flush()

        self._counts[word] += 1
        count = self._counts[word]

        self._flash_color = "green"
        self._flash_until = time.time() + 0.3

        if count >= self.samples_per_word:
            self._status_label.configure(
                text=f"✓ {word} complete! Moving to next…",
                text_color=ACCENT2)
            self.after(800, self._next_word)
        else:
            self._status_label.configure(
                text=f"Captured! {count}/{self.samples_per_word}",
                text_color=ACCENT2)

        self._refresh_ui()

    # ── Threads ────────────────────────────────────────────────────────────────

    def _capture_loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._frame_lock:
                    self._latest_frame = frame.copy()
            time.sleep(0.001)

    def _process_loop(self):
        while self._running:
            frame = None
            with self._frame_lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    self._latest_frame = None
            if frame is not None:
                result = self.tracker.process(frame)
                if self._capture_flag:
                    self._capture_flag = False
                    self.after(0, lambda r=result: self._save_sample(r))
                with self._result_lock:
                    self._latest_result = result
            else:
                time.sleep(0.005)

    # ── UI update ──────────────────────────────────────────────────────────────

    def _ui_update(self):
        if not self._running:
            return

        result = None
        with self._result_lock:
            if self._latest_result is not None:
                result = self._latest_result
                self._latest_result = None

        if result is not None:
            self._show_video(result)
            self._detection_label.configure(
                text=f"Hands: {'✓' if result['has_hands'] else '✗'}   "
                     f"Face: {'✓' if result['has_face'] else '✗'}   "
                     f"Pose: {'✓' if result['has_pose'] else '✗'}")

        self.after(33, self._ui_update)

    def _show_video(self, result: dict):
        frame = result["frame"].copy()
        lw = self.video_label.winfo_width()
        lh = self.video_label.winfo_height()
        if lw < 10 or lh < 10:
            lw, lh = 900, 660

        fh, fw = frame.shape[:2]
        scale  = min(lw/fw, lh/fh)
        nw, nh = int(fw*scale), int(fh*scale)
        resized = cv.resize(frame, (nw, nh), interpolation=cv.INTER_LINEAR)

        now = time.time()
        if self._flash_color and now < self._flash_until:
            color = (0,200,80) if self._flash_color == "green" else (0,0,200)
            overlay = resized.copy()
            cv.rectangle(overlay, (0,0), (nw,nh), color, -1)
            alpha = 0.25 * (self._flash_until - now) / 0.4
            resized = cv.addWeighted(resized, 1-alpha, overlay, alpha, 0)
        else:
            self._flash_color = None

        word  = self._current_word
        count = self._counts[word]
        label = f"Sign: {word}  [{count}/{self.samples_per_word}]"
        cv.rectangle(resized, (0,0), (nw, 52), (15,23,42), -1)
        cv.putText(resized, label, (14, 36),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv.LINE_AA)

        if not result["has_hands"]:
            cv.putText(resized, "Show your hands", (14, nh-16),
                       cv.FONT_HERSHEY_SIMPLEX, 0.65, (0,80,220), 2, cv.LINE_AA)

        rgb  = cv.cvtColor(resized, cv.COLOR_BGR2RGB)
        img  = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=self._photo, text="")

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def _on_close(self):
        self._running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
        self.tracker.close()
        if self._csv_file:
            self._csv_file.close()
        total = sum(self._counts.values())
        print(f"\n✓ Session complete. {total} samples saved to: {self.output_path}")
        for word, count in sorted(self._counts.items()):
            if count > 0:
                print(f"  {word:20s} {count} samples")
        self.destroy()


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ASL Training Data Collector")
    parser.add_argument(
        "--words", type=str, default="",
        help="Comma-separated list of words/letters to collect. "
             "Defaults to the built-in word list.")
    parser.add_argument(
        "--samples", type=int, default=30,
        help="Target number of samples per word (default: 30)")
    parser.add_argument(
        "--output", type=str,
        default=str(Path(__file__).resolve().parent / "asl_training_data.csv"),
        help="Output CSV file path (default: asl_training_data.csv in the same directory)")
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index (default: 0)")
    args = parser.parse_args()

    words = [w.strip() for w in args.words.split(",") if w.strip()] \
            if args.words else DEFAULT_WORDS

    output_path = Path(args.output)
    print(f"Collecting {args.samples} samples each for {len(words)} words.")
    print(f"Saving to: {output_path}\n")

    app = CollectorApp(
        words=words,
        samples_per_word=args.samples,
        output_path=output_path,
        camera_index=args.camera,
    )
    app.mainloop()


if __name__ == "__main__":
    main()
