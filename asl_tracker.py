import argparse
import inspect
import os
import ssl
import sys
import threading
import time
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
        "MediaPipe is required. Install with:\n"
        "  pip install mediapipe"
    ) from e

try:
    import customtkinter as ctk
    from PIL import Image, ImageTk
except ImportError as e:
    raise SystemExit(
        "customtkinter and Pillow are required. Install with:\n"
        "  pip install customtkinter pillow"
    ) from e


# ── Constants ──────────────────────────────────────────────────────────────────

FINGERTIP_IDS = {
    "thumb": (4, 3),
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

FACE_FEATURE_POINTS = {
    "nose": 1,
    "chin": 152,
    "left_cheek": 234,
    "right_cheek": 454,
    "left_eyebrow": 70,
    "right_eyebrow": 300,
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "right_eye_outer": 263,
    "right_eye_inner": 362,
    "mouth_upper": 13,
    "mouth_lower": 14,
    "mouth_left": 61,
    "mouth_right": 291,
}

MODEL_URLS = {
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "holistic": "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
}

# ── Model cache directory ──────────────────────────────────────────────────────
# Models are downloaded once and cached here. Override with the
# ASL_MODEL_DIR environment variable if you want them stored elsewhere.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / ".mediapipe_models"
MODEL_DIR = Path(os.environ.get("ASL_MODEL_DIR", str(DEFAULT_MODEL_DIR)))

# Color palette
BG_DARK   = "#0f172a"
BG_MID    = "#111827"
BG_CARD   = "#1e2a3a"
ACCENT    = "#3b82f6"
ACCENT2   = "#22c55e"
TEXT_MAIN = "#f1f5f9"
TEXT_SUB  = "#94a3b8"
DOT_ON    = "#22c55e"
DOT_OFF   = "#374151"
RED       = "#ef4444"


# ── Text formatting helpers ────────────────────────────────────────────────────

def _fmt(text: str) -> str:
    """Convert raw internal strings to clean display text.
    e.g. 'head-shake' -> 'Head Shake', 'triple' -> 'Triple'
    """
    return text.replace("_", " ").replace("-", " ").title()

def _fmt_touch(label: str) -> str:
    """Format a touch event label like 'left-index-touch-nose' -> 'Left Index → Nose'"""
    parts = label.replace("_", " ").split("-")
    try:
        t = parts.index("touch")
        hand_finger = " ".join(p.title() for p in parts[:t])
        feature     = " ".join(p.title() for p in parts[t+1:])
        return f"{hand_finger} → {feature}"
    except ValueError:
        return _fmt(label)

def _fmt_blend(label: str) -> str:
    """Format a blendshape label like 'mouthSmileLeft:0.82' -> 'Mouth Smile Left  0.82'"""
    if ":" not in label:
        return label
    name, score = label.rsplit(":", 1)
    import re
    words = re.sub(r"([A-Z])", r" \1", name).strip().title()
    return f"{words}  {score}"


# ── MediaPipe helpers ──────────────────────────────────────────────────────────

def lm_to_pixel(lm, w: int, h: int) -> tuple[int, int]:
    return int(lm.x * w), int(lm.y * h)


def ensure_model(name: str, model_dir: Path) -> Path:
    """Download a MediaPipe model if it isn't already cached locally."""
    def download(url: str, dst: Path, context=None) -> None:
        with urlopen(url, context=context, timeout=30) as resp:
            dst.write_bytes(resp.read())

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
            ctx = ssl.create_default_context(cafile=certifi.where())
            download(MODEL_URLS[name], out, context=ctx)
        except Exception:
            try:
                print(f"[WARN] TLS verification failed for {name}; retrying without verification.")
                download(MODEL_URLS[name], out, context=ssl._create_unverified_context())
            except Exception as e2:
                raise SystemExit(
                    f"Could not download {name} model.\n"
                    f"Error: {e2}\n\n"
                    f"You can download it manually from:\n"
                    f"  {MODEL_URLS[name]}\n"
                    f"and place it at:\n"
                    f"  {out}"
                ) from e2
    return out


def _safe_create_options(opts_cls, required_kwargs: dict, optional_kwargs: dict):
    params = inspect.signature(opts_cls).parameters
    kwargs = dict(required_kwargs)
    for k, v in optional_kwargs.items():
        if k in params:
            kwargs[k] = v
    return opts_cls(**kwargs)


def draw_task_landmarks(frame, landmarks, connections=None, draw_points=True,
                        point_color=(0, 0, 255), line_color=(220, 220, 220),
                        point_radius=2, line_thickness=1):
    h, w = frame.shape[:2]
    pts = [lm_to_pixel(lm, w, h) for lm in landmarks]
    if connections:
        for c in connections:
            a = int(c.start) if hasattr(c, "start") else int(c[0])
            b = int(c.end)   if hasattr(c, "end")   else int(c[1])
            if 0 <= a < len(pts) and 0 <= b < len(pts):
                cv.line(frame, pts[a], pts[b], line_color, line_thickness, cv.LINE_AA)
    if draw_points:
        for p in pts:
            cv.circle(frame, p, point_radius, point_color, -1, cv.LINE_AA)


def build_face_features(face_landmarks, w, h):
    out = {}
    def p(i):
        lm = face_landmarks[i]
        x, y = lm_to_pixel(lm, w, h)
        return x, y, float(lm.z)

    for key in ("nose","chin","left_cheek","right_cheek","left_eyebrow","right_eyebrow"):
        out[key] = p(FACE_FEATURE_POINTS[key])

    lox,loy,loz = p(FACE_FEATURE_POINTS["left_eye_outer"])
    lix,liy,liz = p(FACE_FEATURE_POINTS["left_eye_inner"])
    rox,roy,roz = p(FACE_FEATURE_POINTS["right_eye_outer"])
    rix,riy,riz = p(FACE_FEATURE_POINTS["right_eye_inner"])
    out["left_eye"]  = ((lox+lix)//2,(loy+liy)//2,(loz+liz)/2)
    out["right_eye"] = ((rox+rix)//2,(roy+riy)//2,(roz+riz)/2)

    mux,muy,muz = p(FACE_FEATURE_POINTS["mouth_upper"])
    mlx,mly,mlz = p(FACE_FEATURE_POINTS["mouth_lower"])
    out["mouth"] = ((mux+mlx)//2,(muy+mly)//2,(muz+mlz)/2)
    out["forehead"] = (
        (out["left_eyebrow"][0]+out["right_eyebrow"][0])//2,
        int(min(out["left_eyebrow"][1],out["right_eyebrow"][1])-0.10*h),
        (out["left_eyebrow"][2]+out["right_eyebrow"][2])/2,
    )
    return out


def extract_fingertips(hand_landmarks, w, h):
    tips = {}
    wrist_z = float(hand_landmarks[0].z)
    for name, (tip_i, pip_i) in FINGERTIP_IDS.items():
        tip = hand_landmarks[tip_i]
        pip = hand_landmarks[pip_i]
        x, y = lm_to_pixel(tip, w, h)
        tips[name] = (x, y, float(tip.z), float(pip.z), wrist_z)
    return tips


def _blendshape_score(categories, names):
    score = 0.0
    for c in categories:
        n = getattr(c, "category_name", "") or ""
        if n in names:
            score = max(score, float(getattr(c, "score", 0.0)))
    return score


def expression_from_blendshapes(face_blendshapes):
    if not face_blendshapes:
        return "neutral", 0.0
    cats = face_blendshapes[0]
    smile    = _blendshape_score(cats, ("mouthSmileLeft","mouthSmileRight"))
    frown    = _blendshape_score(cats, ("mouthFrownLeft","mouthFrownRight","browDownLeft","browDownRight"))
    jaw_open = _blendshape_score(cats, ("jawOpen",))
    if smile > 0.35:
        return "smile", smile
    if frown > 0.30 and smile < 0.30:
        return "frown", frown
    if jaw_open > 0.45:
        return "open-mouth", jaw_open
    return "neutral", max(smile, frown, jaw_open)


def top_blendshape_labels(face_blendshapes, top_k=3):
    if not face_blendshapes:
        return []
    cats = sorted(face_blendshapes[0], key=lambda c: float(getattr(c,"score",0.0)), reverse=True)
    out = []
    for c in cats[:top_k]:
        n = getattr(c, "category_name", None)
        s = float(getattr(c, "score", 0.0))
        if n:
            out.append(f"{n}:{s:.2f}")
    return out


def detect_head_motion(nose_history, face_w, face_h):
    if len(nose_history) < 6:
        return []
    xs = [p[0] for p in nose_history]
    ys = [p[1] for p in nose_history]
    x_range = max(xs)-min(xs)
    y_range = max(ys)-min(ys)
    if x_range > int(0.16*face_w) and y_range < int(0.14*face_h):
        return ["head-shake"]
    if y_range > int(0.16*face_h) and x_range < int(0.14*face_w):
        return ["head-nod"]
    return []


def detect_touch_event(face_features, hand_tips, face_size_px):
    if not face_features or not hand_tips:
        return []
    dist_th = max(10.0, min(34.0, 0.085*face_size_px))
    candidates = []
    for hand_name, tips in hand_tips:
        for finger, (tx,ty,tip_z,pip_z,wrist_z) in tips.items():
            if not ((tip_z<=pip_z+0.03) and (tip_z<=wrist_z+0.06)):
                continue
            for feat_name, (fx,fy,_) in face_features.items():
                d = float(np.hypot(tx-fx,ty-fy))
                if d <= dist_th:
                    label = f"{hand_name}-{finger}-touch-{feat_name}"
                    conf  = float(np.clip(1.0-(d/(dist_th+1e-6)),0.0,1.0))
                    candidates.append((label,conf,d))
    best = {}
    for label,conf,d in candidates:
        cur = best.get(label)
        if cur is None or conf>cur[1] or (conf==cur[1] and d<cur[2]):
            best[label] = (label,conf,d)
    return sorted(best.values(), key=lambda x:(-x[1],x[2]))


# ── ASL Processor ──────────────────────────────────────────────────────────────

class ASLProcessor:
    def __init__(self, allow_fallback: bool = True):
        self.allow_fallback = allow_fallback
        self.mode = "holistic"
        self.holistic_lm = self.sol_holistic = None
        self.face_lm = self.hand_lm = self.pose_lm = None

        self.vision       = mp.tasks.vision
        self.base_opts    = mp.tasks.BaseOptions
        self.running_mode = self.vision.RunningMode.VIDEO
        self.cpu_delegate = self.base_opts.Delegate.CPU
        self.model_dir    = MODEL_DIR

        self._init_models()

        self.t0            = time.monotonic()
        self.last_time     = time.time()
        self.fps           = 0.0
        self.nose_history : deque[tuple[int,int]] = deque(maxlen=12)
        self.touch_history: deque[str]            = deque(maxlen=6)

    def _init_models(self):
        if hasattr(self.vision,"HolisticLandmarker") and hasattr(self.vision,"HolisticLandmarkerOptions"):
            hol_model = ensure_model("holistic", self.model_dir)
            hol_opts  = _safe_create_options(
                self.vision.HolisticLandmarkerOptions,
                {"base_options": self.base_opts(model_asset_path=str(hol_model),delegate=self.cpu_delegate),
                 "running_mode": self.running_mode},
                {"output_face_blendshapes":True,"min_detection_confidence":0.6,"min_tracking_confidence":0.6},
            )
            self.holistic_lm = self.vision.HolisticLandmarker.create_from_options(hol_opts)
            self.mode = "holistic"
            return

        if not self.allow_fallback:
            raise SystemExit("HolisticLandmarker not available and --strict-holistic set.")

        print("[WARN] HolisticLandmarker not available; using fallback triple landmarker mode.")
        self.mode = "triple"

        configs = [
            ("face","face_lm",self.vision.FaceLandmarkerOptions,self.vision.FaceLandmarker,
             {"num_faces":1,"output_face_blendshapes":True,"min_face_detection_confidence":0.6,
              "min_face_presence_confidence":0.6,"min_tracking_confidence":0.6}),
            ("hand","hand_lm",self.vision.HandLandmarkerOptions,self.vision.HandLandmarker,
             {"num_hands":2,"min_hand_detection_confidence":0.6,
              "min_hand_presence_confidence":0.6,"min_tracking_confidence":0.6}),
            ("pose","pose_lm",self.vision.PoseLandmarkerOptions,self.vision.PoseLandmarker,
             {"num_poses":1,"min_pose_detection_confidence":0.6,
              "min_pose_presence_confidence":0.6,"min_tracking_confidence":0.6}),
        ]
        for name, attr, opts_cls, lm_cls, extra in configs:
            model = ensure_model(name, self.model_dir)
            opts  = _safe_create_options(opts_cls,
                {"base_options":self.base_opts(model_asset_path=str(model),delegate=self.cpu_delegate),
                 "running_mode":self.running_mode}, extra)
            try:
                setattr(self, attr, lm_cls.create_from_options(opts))
            except Exception as e:
                setattr(self, attr, None)
                print(f"[WARN] {attr} unavailable: {e}")

        if self.face_lm is None and self.hand_lm is None and self.pose_lm is None:
            if hasattr(mp,"solutions") and hasattr(mp.solutions,"holistic"):
                print("[WARN] Using mp.solutions.holistic fallback.")
                self.mode = "solutions-holistic"
                self.sol_holistic = mp.solutions.holistic.Holistic(
                    static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                    enable_segmentation=False, refine_face_landmarks=True,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            else:
                print("[WARN] No MediaPipe runtime usable. Camera-only mode.")
                self.mode = "camera-only"

    def _collect_holistic_hands(self, hol_res):
        if hasattr(hol_res,"hand_landmarks") and hol_res.hand_landmarks:
            handed = getattr(hol_res,"handedness",[[] for _ in hol_res.hand_landmarks])
            return hol_res.hand_landmarks, handed
        hands, handed = [], []
        for side in ("left_hand_landmarks","right_hand_landmarks"):
            lms = getattr(hol_res, side, None)
            if lms:
                hands.append(lms)
                label = "Left" if "left" in side else "Right"
                handed.append([type("H",(),{"category_name":label})()])
        return hands, handed

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        h, w = frame.shape[:2]
        rgb      = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms    = int((time.monotonic()-self.t0)*1000)

        pose_landmarks = face_landmarks = hand_landmarks = handedness = []
        face_blendshapes = None

        if self.mode == "holistic":
            res = self.holistic_lm.detect_for_video(mp_image, ts_ms)
            pose_landmarks   = getattr(res,"pose_landmarks",[])
            face_landmarks   = getattr(res,"face_landmarks",[])
            face_blendshapes = getattr(res,"face_blendshapes",None)
            hand_landmarks, handedness = self._collect_holistic_hands(res)

        elif self.mode == "solutions-holistic":
            res = self.sol_holistic.process(rgb)
            pose_landmarks = [res.pose_landmarks.landmark] if res.pose_landmarks else []
            face_landmarks = [res.face_landmarks.landmark] if res.face_landmarks else []
            hand_landmarks, handedness = [], []
            for side, label in [("left_hand_landmarks","Left"),("right_hand_landmarks","Right")]:
                lms = getattr(res, side, None)
                if lms:
                    hand_landmarks.append(lms.landmark)
                    handedness.append([type("H",(),{"category_name":label})()])

        elif self.mode == "triple":
            pose_landmarks = face_landmarks = hand_landmarks = handedness = []
            if self.face_lm:
                try:
                    r = self.face_lm.detect_for_video(mp_image, ts_ms)
                    face_landmarks   = r.face_landmarks
                    face_blendshapes = getattr(r,"face_blendshapes",None)
                except Exception as e:
                    print(f"[WARN] Face frame error: {e}"); self.face_lm = None
            if self.hand_lm:
                try:
                    r = self.hand_lm.detect_for_video(mp_image, ts_ms)
                    hand_landmarks = r.hand_landmarks
                    handedness     = r.handedness
                except Exception as e:
                    print(f"[WARN] Hand frame error: {e}"); self.hand_lm = None
            if self.pose_lm:
                try:
                    r = self.pose_lm.detect_for_video(mp_image, ts_ms)
                    pose_landmarks = r.pose_landmarks
                except Exception as e:
                    print(f"[WARN] Pose frame error: {e}"); self.pose_lm = None

        # Draw overlays
        if pose_landmarks:
            draw_task_landmarks(frame, pose_landmarks[0],
                self.vision.PoseLandmarksConnections.POSE_LANDMARKS,
                point_color=(0,255,0), line_color=(0,170,0), point_radius=2, line_thickness=2)
        if face_landmarks:
            draw_task_landmarks(frame, face_landmarks[0],
                self.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                draw_points=False, line_color=(210,210,210), line_thickness=1)

        hand_tips = []
        if hand_landmarks:
            for i, hand in enumerate(hand_landmarks):
                draw_task_landmarks(frame, hand,
                    self.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    point_color=(0,0,255), line_color=(255,255,255), point_radius=2, line_thickness=2)
                hand_name = f"hand{i+1}"
                if i < len(handedness) and handedness[i]:
                    hand_name = str(getattr(handedness[i][0],"category_name",hand_name)).lower()
                hand_tips.append((hand_name, extract_fingertips(hand,w,h)))

        face_features = {}
        face_size_px  = 220.0
        face_bbox     = None
        expression, expr_conf = expression_from_blendshapes(face_blendshapes)
        blend_top = top_blendshape_labels(face_blendshapes, top_k=3)

        if face_landmarks:
            face = face_landmarks[0]
            face_features = build_face_features(face, w, h)
            for _,(fx,fy,_) in face_features.items():
                cv.circle(frame,(fx,fy),2,(0,190,255),-1,cv.LINE_AA)
            lx,ly,_ = face_features["left_cheek"]
            rx,ry,_ = face_features["right_cheek"]
            cx,cy,_ = face_features["chin"]
            fx,fy,_ = face_features["forehead"]
            face_size_px = max(np.hypot(rx-lx,ry-ly), np.hypot(cx-fx,cy-fy))
            x0 = max(0, min(lx,rx,cx,fx)-24)
            x1 = min(w-1, max(lx,rx,cx,fx)+24)
            y0 = max(0, min(ly,ry,cy,fy)-24)
            y1 = min(h-1, max(ly,ry,cy,fy)+24)
            face_bbox = (x0,y0,x1,y1)
            nx,ny,_ = face_features["nose"]
            self.nose_history.append((nx,ny))
        else:
            self.nose_history.clear()

        motion_cues  = detect_head_motion(self.nose_history, int(face_size_px), int(face_size_px))
        touch_ranked = detect_touch_event(face_features, hand_tips, face_size_px)
        top_touch    = touch_ranked[0][0] if touch_ranked else ""

        self.touch_history.append(top_touch)
        stable_touch = None
        vals = [v for v in self.touch_history if v]
        if vals:
            mc = max(set(vals), key=vals.count)
            if vals.count(mc) >= 3:
                stable_touch = mc

        unknown_state = None
        if not face_landmarks and not hand_landmarks:
            unknown_state = "unknown / couldn't see face or hands"
        elif not face_landmarks:
            unknown_state = "unknown / couldn't see face"
        elif not hand_landmarks:
            unknown_state = "unknown / couldn't see hands"

        pose_count = len(pose_landmarks[0]) if pose_landmarks else 0
        face_count = len(face_landmarks[0]) if face_landmarks else 0
        hand_count = sum(len(hd) for hd in hand_landmarks) if hand_landmarks else 0

        now = time.time()
        dt  = now - self.last_time
        if dt > 0:
            self.fps = 1.0/dt
        self.last_time = now

        cv.putText(frame, f"FPS: {self.fps:.1f}", (12,h-12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2, cv.LINE_AA)

        return frame, {
            "mode": self.mode,
            "state": "tracked" if unknown_state is None else unknown_state,
            "expression": expression,
            "expression_conf": expr_conf,
            "blend_top": blend_top,
            "touch_top": touch_ranked,
            "stable_touch": stable_touch,
            "motion": motion_cues,
            "pose_count": pose_count,
            "face_count": face_count,
            "hand_count": hand_count,
            "total_count": pose_count+face_count+hand_count,
            "fps": self.fps,
            "has_face": bool(face_landmarks),
            "has_hands": bool(hand_landmarks),
            "has_pose": bool(pose_landmarks),
            "face_bbox": face_bbox,
        }

    def close(self):
        for lm in (self.holistic_lm, self.face_lm, self.hand_lm, self.pose_lm):
            if lm and hasattr(lm,"close"):
                lm.close()
        if self.sol_holistic and hasattr(self.sol_holistic,"close"):
            self.sol_holistic.close()


# ── CustomTkinter GUI ──────────────────────────────────────────────────────────

class ASLApp(ctk.CTk):
    def __init__(self, processor: ASLProcessor, camera_index: int = 0):
        super().__init__()
        self.processor    = processor
        self.camera_index = camera_index

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("ASL Unified Pose · Face · Hands")
        self.geometry("1400x860")
        self.minsize(900, 600)
        self.configure(fg_color=BG_DARK)

        self._running = True
        self._photo   = None

        # Recording state
        self._recording     = False
        self._record_frames = 0
        self._record_start  = 0.0
        self._blink_on      = True

        # Sign log
        self._sign_log: deque[tuple[str, str]] = deque(maxlen=20)
        self._last_logged_touch = ""

        self.cap = cv.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise SystemExit(
                f"Could not open camera index {camera_index}.\n"
                "Try a different index with --camera 1 (or 2, 3, …)"
            )

        self._build_ui()

        self._frame_lock    = threading.Lock()
        self._latest_frame  = None
        self._result_lock   = threading.Lock()
        self._latest_result = None

        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()

        self.after(33, self._ui_update)
        self.after(500, self._blink_update)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<r>", lambda e: self._toggle_recording())
        self.bind("<R>", lambda e: self._toggle_recording())

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left video panel
        video_frame = ctk.CTkFrame(self, fg_color=BG_MID, corner_radius=16)
        video_frame.grid(row=0, column=0, padx=(14,6), pady=14, sticky="nsew")
        video_frame.grid_rowconfigure(0, weight=1)
        video_frame.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(video_frame, bg="#0b1220",
                                    text="Waiting for camera…", fg=TEXT_SUB,
                                    font=("Helvetica", 14))
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Right sidebar
        sidebar = ctk.CTkScrollableFrame(self, fg_color=BG_MID, corner_radius=16, width=340)
        sidebar.grid(row=0, column=1, padx=(6,14), pady=14, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        row = 0
        ctk.CTkLabel(sidebar, text="ASL Tracker",
                     font=ctk.CTkFont(size=18, weight="bold"),
                     text_color=TEXT_MAIN).grid(row=row, column=0, pady=(12,4), padx=12, sticky="w")
        row += 1

        # Tracking section
        row = self._section(sidebar, "⚙  Tracking", row)
        self.mode_label  = self._info_row(sidebar, row, "Mode",  "—"); row += 1
        self.state_label = self._info_row(sidebar, row, "State", "—"); row += 1
        self.fps_label   = self._info_row(sidebar, row, "FPS",   "—"); row += 1
        self.lm_label    = self._info_row(sidebar, row, "LM",    "—"); row += 1

        # Status lights
        row = self._section(sidebar, "◉  Status", row)
        self.dot_face,  row = self._dot_row(sidebar, "Face",  row)
        self.dot_hands, row = self._dot_row(sidebar, "Hands", row)
        self.dot_pose,  row = self._dot_row(sidebar, "Pose",  row)

        # Expression section
        row = self._section(sidebar, "😐  Expression", row)
        self.expr_label  = self._info_row(sidebar, row, "Expr", "—"); row += 1
        self.blend_labels = []
        for _ in range(3):
            lbl = ctk.CTkLabel(sidebar, text="—",
                               font=ctk.CTkFont(family="Courier", size=11),
                               text_color=TEXT_SUB, anchor="w")
            lbl.grid(row=row, column=0, padx=20, pady=1, sticky="ew")
            self.blend_labels.append(lbl); row += 1

        # Motion section
        row = self._section(sidebar, "🤚  Motion", row)
        self.motion_label = self._info_row(sidebar, row, "Head", "—"); row += 1

        # Touch section
        row = self._section(sidebar, "👆  Touch", row)
        self.stable_label = self._info_row(sidebar, row, "Stable", "—"); row += 1
        self.touch_labels = []
        for _ in range(3):
            lbl = ctk.CTkLabel(sidebar, text="—",
                               font=ctk.CTkFont(family="Courier", size=11),
                               text_color=TEXT_SUB, anchor="w")
            lbl.grid(row=row, column=0, padx=20, pady=1, sticky="ew")
            self.touch_labels.append(lbl); row += 1

        # Confidence bars
        row = self._section(sidebar, "📊  Confidence", row)
        self.conf_face  = self._conf_bar(sidebar, row, "Face");  row += 1
        self.conf_hands = self._conf_bar(sidebar, row, "Hands"); row += 1
        self.conf_pose  = self._conf_bar(sidebar, row, "Pose");  row += 1

        # Recording indicator
        row = self._section(sidebar, "⏺  Recording", row)
        rec_frame = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=8)
        rec_frame.grid(row=row, column=0, padx=12, pady=3, sticky="ew")
        rec_frame.grid_columnconfigure(1, weight=1)
        self._rec_dot = tk.Canvas(rec_frame, width=14, height=14,
                                   bg=BG_CARD, highlightthickness=0)
        self._rec_dot.grid(row=0, column=0, padx=(10,6), pady=10)
        self._rec_dot.create_oval(1,1,13,13, fill=DOT_OFF, outline="", tags="dot")
        self._rec_status = ctk.CTkLabel(rec_frame, text="Idle",
                                         font=ctk.CTkFont(size=12, weight="bold"),
                                         text_color=TEXT_SUB, anchor="w")
        self._rec_status.grid(row=0, column=1, padx=4, pady=10, sticky="ew")
        self._rec_frames_label = ctk.CTkLabel(rec_frame, text="",
                                               font=ctk.CTkFont(size=11),
                                               text_color=TEXT_SUB, anchor="e")
        self._rec_frames_label.grid(row=0, column=2, padx=(4,10), pady=10)
        row += 1
        ctk.CTkButton(sidebar, text="Start Recording  (R)",
                      fg_color=ACCENT, hover_color="#1d4ed8",
                      font=ctk.CTkFont(size=12, weight="bold"),
                      height=34, command=self._toggle_recording).grid(
            row=row, column=0, padx=12, pady=(4,2), sticky="ew"); row += 1

        # Sign log
        row = self._section(sidebar, "📋  Sign Log", row)
        log_outer = ctk.CTkFrame(sidebar, fg_color=BG_CARD, corner_radius=8)
        log_outer.grid(row=row, column=0, padx=12, pady=3, sticky="ew")
        log_outer.grid_columnconfigure(0, weight=1)
        self._log_labels = []
        for i in range(6):
            lbl = ctk.CTkLabel(log_outer, text="—",
                               font=ctk.CTkFont(family="Courier", size=11),
                               text_color=TEXT_SUB, anchor="w")
            lbl.grid(row=i, column=0, padx=10, pady=2, sticky="ew")
            self._log_labels.append(lbl)
        ctk.CTkButton(log_outer, text="Clear",
                      fg_color="#374151", hover_color="#4b5563",
                      font=ctk.CTkFont(size=11), height=26,
                      command=self._clear_log).grid(
            row=6, column=0, padx=10, pady=(4,8), sticky="e")
        row += 1

        # Hotkeys footer
        footer = ctk.CTkLabel(sidebar,
                              text="R  record    Q  quit",
                              font=ctk.CTkFont(size=10),
                              text_color="#4b5563")
        footer.grid(row=row, column=0, padx=12, pady=(8,4)); row += 1

        # Quit
        ctk.CTkButton(sidebar, text="Quit",
                      fg_color=RED, hover_color="#b91c1c",
                      font=ctk.CTkFont(size=13, weight="bold"),
                      height=38, command=self._on_close).grid(
            row=row, column=0, padx=12, pady=(4,12), sticky="ew")

    def _section(self, parent, title: str, row: int) -> int:
        ctk.CTkLabel(parent, text=title,
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color=ACCENT, anchor="w").grid(
            row=row, column=0, padx=12, pady=(14,2), sticky="ew")
        return row + 1

    def _info_row(self, parent, row: int, key: str, val: str):
        f = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=8)
        f.grid(row=row, column=0, padx=12, pady=3, sticky="ew")
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text=key, font=ctk.CTkFont(size=11),
                     text_color=TEXT_SUB, width=60, anchor="w").grid(
            row=0, column=0, padx=10, pady=6)
        lbl = ctk.CTkLabel(f, text=val,
                            font=ctk.CTkFont(size=12, weight="bold"),
                            text_color=TEXT_MAIN, anchor="w")
        lbl.grid(row=0, column=1, padx=6, pady=6, sticky="ew")
        return lbl

    def _dot_row(self, parent, name: str, row: int):
        f = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=8)
        f.grid(row=row, column=0, padx=12, pady=3, sticky="ew")
        dot = tk.Canvas(f, width=12, height=12, bg=BG_CARD, highlightthickness=0)
        dot.grid(row=0, column=0, padx=(10,6), pady=8)
        dot.create_oval(1,1,11,11, fill=DOT_OFF, outline="")
        ctk.CTkLabel(f, text=name, font=ctk.CTkFont(size=12),
                     text_color=TEXT_MAIN).grid(row=0, column=1, padx=4, pady=8, sticky="w")
        return dot, row+1

    def _set_dot(self, canvas: tk.Canvas, on: bool):
        canvas.itemconfig("all", fill=DOT_ON if on else DOT_OFF)

    def _conf_bar(self, parent, row: int, label: str):
        f = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=8)
        f.grid(row=row, column=0, padx=12, pady=3, sticky="ew")
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text=label, font=ctk.CTkFont(size=11),
                     text_color=TEXT_SUB, width=48, anchor="w").grid(
            row=0, column=0, padx=(10,6), pady=8)
        bar = ctk.CTkProgressBar(f, height=10, corner_radius=5,
                                  progress_color=ACCENT2, fg_color="#1e3a2a")
        bar.set(0)
        bar.grid(row=0, column=1, padx=(0,10), pady=8, sticky="ew")
        return bar

    def _toggle_recording(self):
        self._recording = not self._recording
        if self._recording:
            self._record_frames = 0
            self._record_start  = time.time()
        else:
            duration = time.time() - self._record_start
            self._sign_log.appendleft((
                time.strftime("%H:%M:%S"),
                f"Recorded {self._record_frames} frames  ({duration:.1f}s)"
            ))
            self._refresh_log()

    def _blink_update(self):
        if self._running:
            self._blink_on = not self._blink_on
            self.after(500, self._blink_update)

    def _clear_log(self):
        self._sign_log.clear()
        self._last_logged_touch = ""
        self._refresh_log()

    def _refresh_log(self):
        entries = list(self._sign_log)
        for i, lbl in enumerate(self._log_labels):
            if i < len(entries):
                ts, text = entries[i]
                lbl.configure(text=f"{ts}  {text}",
                               text_color=TEXT_MAIN if i == 0 else TEXT_SUB)
            else:
                lbl.configure(text="—", text_color=TEXT_SUB)

    # ── Background threads ─────────────────────────────────────────────────────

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
                out_frame, info = self.processor.process(frame)
                with self._result_lock:
                    self._latest_result = (out_frame, info)
            else:
                time.sleep(0.005)

    # ── UI refresh ─────────────────────────────────────────────────────────────

    def _ui_update(self):
        if not self._running:
            return
        result = None
        with self._result_lock:
            if self._latest_result is not None:
                result = self._latest_result
                self._latest_result = None
        if result is not None:
            frame, info = result
            self._show_video(frame)
            self._update_sidebar(frame, info)
        self.after(33, self._ui_update)

    def _show_video(self, frame: np.ndarray):
        lw = self.video_label.winfo_width()
        lh = self.video_label.winfo_height()
        if lw < 10 or lh < 10:
            lw, lh = 960, 720
        fh, fw = frame.shape[:2]
        scale  = min(lw/fw, lh/fh)
        nw, nh = int(fw*scale), int(fh*scale)
        resized = cv.resize(frame, (nw,nh), interpolation=cv.INTER_LINEAR)

        if self._recording and self._blink_on:
            cv.circle(resized, (24, 24), 10, (0, 0, 220), -1, cv.LINE_AA)
            cv.putText(resized, "REC", (40, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2, cv.LINE_AA)

        rgb  = cv.cvtColor(resized, cv.COLOR_BGR2RGB)
        img  = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=self._photo, text="")

    def _update_sidebar(self, frame: np.ndarray, info: dict):
        self.mode_label.configure(text=_fmt(info["mode"]))
        self.fps_label.configure(text=f"{info['fps']:.1f}")
        self.lm_label.configure(
            text=f"Pose: {info['pose_count']}   Face: {info['face_count']}   Hands: {info['hand_count']}")

        is_tracked = info["state"] == "tracked"
        state_text = "Tracked" if is_tracked else _fmt(info["state"])
        self.state_label.configure(
            text=state_text,
            text_color=ACCENT2 if is_tracked else "#f59e0b")

        self._set_dot(self.dot_face,  info["has_face"])
        self._set_dot(self.dot_hands, info["has_hands"])
        self._set_dot(self.dot_pose,  info["has_pose"])

        expr       = info["expression"]
        conf       = info["expression_conf"]
        expr_color = {"smile": ACCENT2, "frown": RED, "open-mouth": ACCENT}.get(expr, TEXT_MAIN)
        self.expr_label.configure(text=f"{_fmt(expr)}  ({conf:.2f})", text_color=expr_color)
        for i, lbl in enumerate(self.blend_labels):
            raw = info["blend_top"][i] if i < len(info["blend_top"]) else ""
            lbl.configure(text=_fmt_blend(raw) if raw else "—")

        motion = ", ".join(_fmt(m) for m in info["motion"]) if info["motion"] else "—"
        self.motion_label.configure(text=motion,
                                    text_color=ACCENT if info["motion"] else TEXT_MAIN)

        stable_raw = info["stable_touch"]
        self.stable_label.configure(
            text=_fmt_touch(stable_raw) if stable_raw else "—",
            text_color=ACCENT2 if stable_raw else TEXT_MAIN)
        touch_lines = [f"{_fmt_touch(n)}  ({c:.2f})" for n,c,_ in info["touch_top"][:3]]
        for i, lbl in enumerate(self.touch_labels):
            lbl.configure(text=touch_lines[i] if i < len(touch_lines) else "—")

        face_conf  = min(info["face_count"]  / 478, 1.0) if info["has_face"]  else 0.0
        hands_conf = min(info["hand_count"]  / 42,  1.0) if info["has_hands"] else 0.0
        pose_conf  = min(info["pose_count"]  / 33,  1.0) if info["has_pose"]  else 0.0
        self.conf_face.set(face_conf)
        self.conf_hands.set(hands_conf)
        self.conf_pose.set(pose_conf)
        for bar, val in [(self.conf_face, face_conf),
                         (self.conf_hands, hands_conf),
                         (self.conf_pose, pose_conf)]:
            bar.configure(progress_color=ACCENT2 if val > 0.5 else
                                         "#f59e0b" if val > 0.1 else RED)

        if self._recording:
            self._record_frames += 1
            elapsed = time.time() - self._record_start
            dot_color = RED if self._blink_on else "#7f1d1d"
            self._rec_dot.itemconfig("dot", fill=dot_color)
            self._rec_status.configure(text="Recording", text_color=RED)
            self._rec_frames_label.configure(
                text=f"{self._record_frames} fr  {elapsed:.0f}s")
        else:
            self._rec_dot.itemconfig("dot", fill=DOT_OFF)
            self._rec_status.configure(text="Idle", text_color=TEXT_SUB)
            self._rec_frames_label.configure(text="")

        if stable_raw and stable_raw != self._last_logged_touch:
            self._last_logged_touch = stable_raw
            self._sign_log.appendleft((
                time.strftime("%H:%M:%S"),
                _fmt_touch(stable_raw)
            ))
            self._refresh_log()

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def _on_close(self):
        self._running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
        self.processor.close()
        self.destroy()


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ASL GUI — CustomTkinter edition")
    parser.add_argument("--strict-holistic", action="store_true")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    args = parser.parse_args()

    processor = ASLProcessor(allow_fallback=not args.strict_holistic)

    try:
        app = ASLApp(processor=processor, camera_index=args.camera)
        app.mainloop()
    except Exception as e:
        print(f"[ERROR] GUI failed: {e}")
        # Plain OpenCV fallback
        cap = cv.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit("Could not open camera")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame, _ = processor.process(frame)
                cv.imshow("ASL (fallback)", frame)
                if cv.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        finally:
            cap.release()
            cv.destroyAllWindows()
            processor.close()


if __name__ == "__main__":
    main()
