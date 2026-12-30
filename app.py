import base64
import html
import io
import pickle
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from ensemble_boxes import weighted_boxes_fusion
from insightface.app import FaceAnalysis
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Stage 2 • Precision Face Detection & Recognition",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

STAGE2_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STAGE2_DIR / "results"
EMBEDS_DIR = STAGE2_DIR / "embeddings"
EMBEDS_DIR.mkdir(parents=True, exist_ok=True)
DB_FILE = EMBEDS_DIR / "custom_arcface_faces.pkl"

CONDITIONS = ["clean", "low_light", "salt_pepper", "gaussian_noise", "motion_blur"]
COND_LABELS = {
    "clean": "Clean (Original)",
    "low_light": "Low-Light",
    "salt_pepper": "Salt & Pepper Noise",
    "gaussian_noise": "Gaussian Noise",
    "motion_blur": "Motion Blur",
}


# -----------------------------
# Premium Dark Glassmorphic CSS & Animations
# -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide noisy Streamlit chrome while keeping top-right clean */
    #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0.5rem !important;
    }
    .block-container {
        max-width: 1220px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
    }

    /* Subtle animated ambient background */
    .stApp {
        background:
            radial-gradient(900px 500px at 10% -5%, rgba(20, 184, 166, 0.16), transparent 60%),
            radial-gradient(800px 500px at 95% 0%, rgba(56, 189, 248, 0.14), transparent 55%),
            linear-gradient(180deg, #060b16 0%, #091121 55%, #060b16 100%);
        color: #f8fafc;
    }

    /* Animations */
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseDot {
        0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.7); }
        50%      { transform: scale(1.15); opacity: 0.85; box-shadow: 0 0 0 8px rgba(45, 212, 191, 0); }
    }
    @keyframes scanSweep {
        0%   { top: 4%; opacity: 0.2; }
        15%  { opacity: 1; }
        50%  { top: 90%; opacity: 1; }
        85%  { opacity: 1; }
        100% { top: 4%; opacity: 0.2; }
    }
    @keyframes shimmerBorder {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Hero Banner with top-right "Designed by ani" */
    .hero-shell {
        position: relative;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(13, 148, 136, 0.22) 55%, rgba(14, 165, 233, 0.18));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 24px;
        padding: 26px 30px;
        margin-bottom: 22px;
        backdrop-filter: blur(16px);
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255,255,255,0.08);
        animation: fadeSlideUp 0.55s ease-out;
    }
    .designer-badge {
        position: absolute;
        top: 18px;
        right: 22px;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 7px 16px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        color: #ecfeff;
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.28), rgba(56, 189, 248, 0.28));
        border: 1px solid rgba(45, 212, 191, 0.5);
        box-shadow: 0 4px 20px rgba(20, 184, 166, 0.28);
        backdrop-filter: blur(10px);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .designer-badge:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 26px rgba(45, 212, 191, 0.45);
    }
    .designer-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #2dd4bf;
        animation: pulseDot 2s infinite;
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #5eead4;
        margin-bottom: 8px;
    }
    .hero-title {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #ffffff 0%, #cbd5e1 60%, #99f6e4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-right: 170px;
    }
    .hero-sub {
        margin: 8px 0 0;
        color: #94a3b8;
        font-size: 0.94rem;
        line-height: 1.5;
    }

    /* Smooth Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.75);
        padding: 7px;
        border-radius: 18px;
        border: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 13px !important;
        padding: 10px 22px !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        transition: all 0.25s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #f8fafc !important;
        background: rgba(255, 255, 255, 0.05) !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0d9488, #0284c7) !important;
        color: #ffffff !important;
        box-shadow: 0 6px 18px rgba(13, 148, 136, 0.35) !important;
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Glass Cards & Curved Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.68) !important;
        border: 1px solid rgba(148, 163, 184, 0.15) !important;
        border-radius: 22px !important;
        padding: 18px !important;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.32) !important;
        backdrop-filter: blur(12px) !important;
        animation: fadeSlideUp 0.4s ease-out;
    }

    /* Curved Uploader, Selectboxes, Inputs, Buttons, Images */
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 18px !important;
        border: 1.5px dashed rgba(45, 212, 191, 0.45) !important;
        background: rgba(15, 23, 42, 0.55) !important;
        transition: border-color 0.25s ease, background 0.25s ease !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #2dd4bf !important;
        background: rgba(20, 184, 166, 0.08) !important;
    }
    .stSelectbox > div > div, .stTextInput > div > div > input {
        border-radius: 14px !important;
        border-color: rgba(148, 163, 184, 0.22) !important;
        background: rgba(15, 23, 42, 0.85) !important;
    }
    .stButton > button[kind="primary"], .stDownloadButton > button {
        border-radius: 14px !important;
        padding: 0.65rem 1.25rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.01em !important;
        background: linear-gradient(135deg, #14b8a6, #0284c7) !important;
        border: none !important;
        color: #ffffff !important;
        box-shadow: 0 8px 24px rgba(20, 184, 166, 0.35) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    .stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 30px rgba(20, 184, 166, 0.5) !important;
    }
    .stButton > button:not([kind="primary"]) {
        border-radius: 14px !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
    }
    [data-testid="stImage"] img {
        border-radius: 18px !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35) !important;
        transition: transform 0.3s ease !important;
    }

    /* Metric Stat Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 16px;
        animation: fadeSlideUp 0.45s ease-out;
    }
    .kpi-card {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.65));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 18px;
        padding: 14px 16px;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(45, 212, 191, 0.45);
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .kpi-val {
        font-size: 1.35rem;
        font-weight: 800;
        color: #f8fafc;
        font-family: 'JetBrains Mono', monospace;
    }
    .kpi-accent { color: #2dd4bf; }

    /* Scanning Overlay Animation */
    .scanner-wrap {
        position: relative;
        overflow: hidden;
        border-radius: 20px;
        border: 1.5px solid rgba(45, 212, 191, 0.55);
        background: #070d19;
        box-shadow: 0 0 36px rgba(20, 184, 166, 0.22);
        animation: fadeSlideUp 0.25s ease-out;
    }
    .scanner-wrap img {
        width: 100%;
        max-height: 360px;
        object-fit: contain;
        display: block;
        opacity: 0.72;
        filter: saturate(1.1) contrast(1.05);
    }
    .scanner-beam {
        position: absolute;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, transparent, #2dd4bf, #38bdf8, #2dd4bf, transparent);
        box-shadow: 0 0 22px 6px rgba(45, 212, 191, 0.65);
        animation: scanSweep 1.6s ease-in-out infinite;
    }
    .scanner-status {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 16px;
        background: rgba(15, 23, 42, 0.92);
        border-top: 1px solid rgba(45, 212, 191, 0.25);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: #99f6e4;
    }

    /* Glass Table Styling */
    .glass-table-wrap {
        border-radius: 18px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.16);
        background: rgba(15, 23, 42, 0.75);
        margin-top: 10px;
        animation: fadeSlideUp 0.5s ease-out;
    }
    table.glass-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
    }
    table.glass-table th {
        background: rgba(30, 41, 59, 0.85);
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.74rem;
        letter-spacing: 0.06em;
        padding: 12px 14px;
        text-align: left;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }
    table.glass-table td {
        padding: 11px 14px;
        color: #e2e8f0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    }
    table.glass-table tr:last-child td { border-bottom: none; }
    table.glass-table tr:hover td { background: rgba(45, 212, 191, 0.06); }

    .pill-known {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(34, 197, 94, 0.16);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.4);
    }
    .pill-unknown {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .chip-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
    .id-chip {
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background: rgba(20, 184, 166, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: #99f6e4;
    }

    @media (max-width: 768px) {
        .designer-badge { position: static; margin-bottom: 12px; }
        .hero-title { padding-right: 0; font-size: 1.45rem; }
        .kpi-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------
# Model Loading & Core Stage 2 Pipeline
# -----------------------------
YOLO_RAW_URL = (
    "https://raw.githubusercontent.com/Ani-18-M/Face-Detector-Recognizer/main/yolov9_face_best.pt"
)


def _is_valid_pt(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000_000:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return zf.testzip() is None
    except Exception:
        return False


def resolve_yolo_weights() -> Path:
    candidates = [
        STAGE2_DIR / "yolov9_face_best.pt",
        STAGE2_DIR.parent / "trained" / "yolov9_face_best.pt",
        Path("/tmp/yolov9_face_best.pt"),
    ]
    for path in candidates:
        if _is_valid_pt(path):
            return path

    # Self-heal if /mount/src checkpoint was truncated during cloud git sync
    tmp_path = Path("/tmp/yolov9_face_best.pt")
    urllib.request.urlretrieve(YOLO_RAW_URL, tmp_path)
    if _is_valid_pt(tmp_path):
        return tmp_path
    raise RuntimeError(
        f"Downloaded yolov9_face_best.pt ({tmp_path.stat().st_size} bytes) failed integrity check."
    )


@st.cache_resource(show_spinner="Initializing Stage 2 Neural Engine (YOLOv9 + SCRFD + ArcFace)...")
def load_models():
    weights_path = resolve_yolo_weights()
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Missing yolov9_face_best.pt. Checked: {STAGE2_DIR / 'yolov9_face_best.pt'} "
            f"and {STAGE2_DIR.parent / 'trained' / 'yolov9_face_best.pt'}."
        )

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_cuda
        else ["CPUExecutionProvider"]
    )

    yolo_model = YOLO(str(weights_path))
    face_app = FaceAnalysis(name="buffalo_l", providers=providers)
    face_app.prepare(ctx_id=0 if use_cuda else -1, det_size=(640, 640))
    return yolo_model, face_app, device


def degrade(img: np.ndarray, cond: str, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if cond == "clean":
        return img.copy()
    if cond == "low_light":
        lut = np.array([(i / 255.0) ** 2.8 * 255 for i in range(256)], np.uint8)
        return np.clip(cv2.LUT(img, lut) * 0.72, 0, 255).astype(np.uint8)
    if cond == "salt_pepper":
        out, r = img.copy(), rng.random(img.shape[:2])
        out[r < 0.03], out[r > 0.97] = 0, 255
        return out
    if cond == "gaussian_noise":
        return np.clip(
            img.astype(np.float32) + rng.normal(0, 32, img.shape), 0, 255
        ).astype(np.uint8)
    if cond == "motion_blur":
        k = np.zeros((13, 13), np.float32)
        k[6, :] = 1.0 / 13.0
        return cv2.filter2D(img, -1, k)
    return img.copy()


def classify_noise(img: np.ndarray) -> tuple[str, float]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(g, 3)
    impulse = float(np.mean(np.abs(g.astype(float) - med.astype(float)) > 55))
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    sigma = float(
        np.sum(np.abs(cv2.filter2D(g.astype(np.float32), -1, M)))
        * np.sqrt(0.5 * np.pi)
        / (6.0 * max((g.shape[0] - 2) * (g.shape[1] - 2), 1))
    )
    luma, lap = float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())
    if impulse > 0.015:
        return "salt_pepper", sigma
    if sigma > 11.0:
        return "gaussian_noise", sigma
    if luma < 65.0:
        return "low_light", sigma
    if lap < 65.0:
        return "motion_blur", sigma
    return "clean", sigma


def restore(img: np.ndarray) -> tuple[np.ndarray, str]:
    cond, sigma = classify_noise(img)
    if cond == "salt_pepper":
        out = cv2.medianBlur(img, 3)
    elif cond == "gaussian_noise":
        h = float(np.clip(sigma * 0.50, 8, 18))
        out = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
        out = cv2.addWeighted(out, 1.15, cv2.GaussianBlur(out, (0, 0), 1.0), -0.15, 0)
    elif cond == "low_light":
        g = max(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()), 1.0)
        gam = float(np.clip(np.log(120 / 255) / np.log(g / 255), 0.35, 0.78))
        lifted = cv2.LUT(
            img, np.array([(i / 255.0) ** gam * 255 for i in range(256)], np.uint8)
        )
        l, a, b = cv2.split(cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(2.0, (8, 8)).apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    elif cond == "motion_blur":
        s = cv2.addWeighted(img, 1.35, cv2.GaussianBlur(img, (0, 0), 1.2), -0.35, 0)
        out = np.clip(s, 0, 255).astype(np.uint8)
    else:
        out = img.copy()
    return out, cond


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6
    )


def valid_face(box, kps=None) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    if w < 14 or h < 14 or not (0.45 <= w / max(h, 1e-6) <= 1.85):
        return False
    if kps is None:
        return False
    return (kps[0, 1] + kps[1, 1]) / 2 < kps[2, 1] < (kps[3, 1] + kps[4, 1]) / 2


def detect_stage2a(
    img: np.ndarray,
    yolo_model,
    face_app,
    device,
    use_restore: bool = True,
    use_wbf: bool = True,
    use_gate: bool = True,
    conf_thr: float = 0.50,
):
    proc, cond = restore(img) if use_restore else (img.copy(), "raw")
    H, W = proc.shape[:2]

    y_conf = conf_thr if not use_wbf else 0.25
    r = yolo_model.predict(proc, conf=y_conf, iou=0.5, verbose=False, device=device)[0]
    yb = (
        r.boxes.xyxy.cpu().numpy()
        if r.boxes is not None and len(r.boxes)
        else np.empty((0, 4))
    )
    ys = r.boxes.conf.cpu().numpy().tolist() if len(yb) else []
    if not use_wbf:
        return list(yb), ys, [None] * len(yb), proc, cond

    faces = [f for f in face_app.get(proc) if f.det_score >= 0.35]
    sb = np.array([f.bbox for f in faces]) if faces else np.empty((0, 4))
    ss = [float(f.det_score) for f in faces]

    def norm(bs):
        return [
            [
                float(np.clip(b[0] / W, 0, 1)),
                float(np.clip(b[1] / H, 0, 1)),
                float(np.clip(b[2] / W, 0, 1)),
                float(np.clip(b[3] / H, 0, 1)),
            ]
            for b in bs
        ]

    bl, sl, ll, wt = [], [], [], []
    if len(yb):
        bl.append(norm(yb))
        sl.append(ys)
        ll.append([0] * len(yb))
        wt.append(1.0)
    if len(sb):
        bl.append(norm(sb))
        sl.append(ss)
        ll.append([0] * len(sb))
        wt.append(1.2)
    if not bl:
        return [], [], [], proc, cond

    fb, fs, _ = weighted_boxes_fusion(
        bl, sl, ll, weights=wt, iou_thr=0.5, skip_box_thr=0.25
    )
    boxes, scores, embs = [], [], []
    for b, s in zip(fb, fs):
        if s < conf_thr:
            continue
        ab = np.array([b[0] * W, b[1] * H, b[2] * W, b[3] * H], np.float32)
        bi = max(range(len(sb)), key=lambda i: iou(ab, sb[i]), default=-1)
        siou = iou(ab, sb[bi]) if bi >= 0 else 0.0
        yiou = max((iou(ab, y) for y in yb), default=0.0)
        kps = faces[bi].kps if siou >= 0.35 else None
        emb = faces[bi].normed_embedding if siou >= 0.35 else None
        if use_gate and not (
            (yiou >= 0.4 and siou >= 0.4)
            or (s >= 0.55 and valid_face(ab, kps))
            or s >= 0.72
        ):
            continue
        boxes.append(ab)
        scores.append(float(s))
        embs.append(emb)
    return boxes, scores, embs, proc, cond


def load_db() -> dict:
    if DB_FILE.exists():
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    return {}


def save_db(db: dict) -> None:
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)


def match_strict(emb, db: dict, thr: float = 0.50, margin: float = 0.08):
    if emb is None or not db:
        return "Unknown", 0.0
    sims = sorted(
        ((k, float(np.dot(emb, v))) for k, v in db.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    best = sims[0]
    second = sims[1][1] if len(sims) > 1 else -1.0
    if best[1] >= thr and (best[1] - second) >= margin:
        return best[0], best[1]
    return "Unknown", best[1]


def img_to_b64(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_glass_table(df: pd.DataFrame, badge_col: str | None = None) -> None:
    cols = [html.escape(str(c)) for c in df.columns]
    ths = "".join(f"<th>{c}</th>" for c in cols)
    trs = []
    for _, row in df.iterrows():
        tds = []
        for col in df.columns:
            val = str(row[col])
            esc = html.escape(val)
            if badge_col and col == badge_col:
                cls = "pill-known" if val != "Unknown" else "pill-unknown"
                tds.append(f'<td><span class="{cls}">{esc}</span></td>')
            else:
                tds.append(f"<td>{esc}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(
        f"""
        <div class="glass-table-wrap">
            <table class="glass-table">
                <thead><tr>{ths}</tr></thead>
                <tbody>{"".join(trs)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_inference(img_rgb: np.ndarray, cond: str, det_conf: float, rec_thr: float):
    yolo_model, face_app, device = load_models()
    rgb = np.ascontiguousarray(img_rgb[:, :, :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    if max(h, w) > 960:
        sc = 960.0 / max(h, w)
        rgb = cv2.resize(rgb, (int(w * sc), int(h * sc)))

    bgr = degrade(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cond)
    boxes, scores, embs, vis, route = detect_stage2a(
        bgr, yolo_model, face_app, device, True, True, True, conf_thr=float(det_conf)
    )
    vis = np.ascontiguousarray(vis, dtype=np.uint8)
    db = load_db()
    rows = []

    for i, (b, s, e) in enumerate(zip(boxes, scores, embs), 1):
        x1, y1, x2, y2 = map(int, b)
        if e is None:
            crop = vis[max(y1, 0) : max(y2, 1), max(x1, 0) : max(x2, 1)]
            fc = face_app.get(cv2.resize(crop, (256, 256))) if crop.size else []
            e = fc[0].normed_embedding if fc else None

        name, sim = match_strict(e, db, thr=float(rec_thr))
        col = (74, 222, 128) if name != "Unknown" else (96, 96, 248)
        lbl = f"{name} ({sim:.2f})" if name != "Unknown" else "Unknown"
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(
            vis, lbl, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2
        )
        rows.append(
            {
                "#": i,
                "Identity": name,
                "Similarity": f"{sim:.3f}",
                "Det Score": f"{s:.3f}",
            }
        )

    input_vis_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    output_vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return input_vis_rgb, output_vis_rgb, route, len(boxes), len(db), rows


# -----------------------------
# Hero Header (Top-Right "Designed by ani")
# -----------------------------
st.markdown(
    """
    <div class="hero-shell">
        <div class="designer-badge">
            <span class="designer-dot"></span>
            <span>Designed by ani</span>
        </div>
        <div class="hero-eyebrow">STAGE 2 VISION SUITE • YOLOv9 + SCRFD + ARCFACE</div>
        <h1 class="hero-title">Precision Face Detection &amp; Recognition</h1>
        <p class="hero-sub">
            Automated degradation classification &amp; adaptive restoration &bull; Dual-detector WBF &amp; 5-point landmark gate &bull; Strict open-set identity verification
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    load_models()
except Exception as exc:
    st.error(f"Model initialization error: {exc}")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Detect & Recognize", "Enroll Faces", "Benchmarks & Metrics"])

# -----------------------------
# Tab 1: Detect & Recognize
# -----------------------------
with tab1:
    col_left, col_right = st.columns([5, 7], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown("#### Input & Pipeline Controls")
            src_mode = st.radio(
                "Image Source", ["Upload Image", "Webcam"], horizontal=True
            )
            if src_mode == "Upload Image":
                up = st.file_uploader(
                    "Choose a face photo",
                    type=["jpg", "jpeg", "png", "webp", "bmp"],
                )
                pil_in = Image.open(up).convert("RGB") if up is not None else None
            else:
                cam = st.camera_input("Capture from Webcam")
                pil_in = Image.open(cam).convert("RGB") if cam is not None else None

            cond = st.selectbox(
                "Test Environment / Degradation",
                CONDITIONS,
                index=0,
                format_func=lambda c: COND_LABELS.get(c, c),
            )
            det_conf = st.slider(
                "Detection Confidence Threshold", 0.30, 0.80, 0.50, 0.05
            )
            rec_thr = st.slider(
                "Strict Recognition Cosine Threshold", 0.35, 0.70, 0.50, 0.02
            )
            run_btn = st.button(
                "Scan, Restore & Recognize", type="primary", use_container_width=True
            )

    with col_right:
        output_slot = st.empty()

        if pil_in is not None and run_btn:
            img_arr = np.array(pil_in)
            preview_b64 = img_to_b64(img_arr)

            def show_scanner(step_text: str):
                output_slot.markdown(
                    f"""
                    <div class="scanner-wrap">
                        <img src="data:image/jpeg;base64,{preview_b64}" />
                        <div class="scanner-beam"></div>
                        <div class="scanner-status">
                            <span>● {html.escape(step_text)}</span>
                            <span>STAGE 2 ACTIVE</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            show_scanner("1/3 • Scanning degradation profile & routing filter...")
            time.sleep(0.35)
            show_scanner("2/3 • Running YOLOv9 + SCRFD WBF & landmark gate...")
            in_rgb, out_rgb, route, n_faces, n_db, rows = run_inference(
                img_arr, cond, det_conf, rec_thr
            )
            show_scanner("3/3 • Matching 512-d ArcFace embeddings...")
            time.sleep(0.25)

            with output_slot.container():
                with st.container(border=True):
                    route_label = COND_LABELS.get(route, route)
                    st.markdown(
                        f"""
                        <div class="kpi-grid">
                            <div class="kpi-card">
                                <div class="kpi-label">Auto-Router Path</div>
                                <div class="kpi-val kpi-accent">{html.escape(route_label)}</div>
                            </div>
                            <div class="kpi-card">
                                <div class="kpi-label">Verified Faces</div>
                                <div class="kpi-val">{n_faces}</div>
                            </div>
                            <div class="kpi-card">
                                <div class="kpi-label">Enrolled Database</div>
                                <div class="kpi-val">{n_db}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    c_a, c_b = st.columns(2, gap="medium")
                    c_a.image(
                        in_rgb,
                        caption=f"Input Frame ({COND_LABELS.get(cond, cond)})",
                        use_container_width=True,
                    )
                    c_b.image(
                        out_rgb,
                        caption="Stage 2A + 2B Output (Green = Known • Red = Unknown)",
                        use_container_width=True,
                    )

                    if rows:
                        render_glass_table(pd.DataFrame(rows), badge_col="Identity")
                    else:
                        st.info(
                            "No verified human faces passed the confidence threshold and 5-point landmark gate."
                        )

        elif pil_in is not None:
            with output_slot.container():
                with st.container(border=True):
                    st.markdown("#### Ready to Scan")
                    st.image(
                        pil_in,
                        caption="Click 'Scan, Restore & Recognize' to start Stage 2 analysis.",
                        use_container_width=True,
                    )
        else:
            with output_slot.container():
                with st.container(border=True):
                    st.markdown(
                        """
                        <div style="text-align:center; padding: 64px 24px;">
                            <div style="font-size:2.4rem; margin-bottom:10px;">🛡️</div>
                            <h3 style="margin:0 0 8px; color:#f8fafc;">Awaiting Input Frame</h3>
                            <p style="margin:0; color:#94a3b8; font-size:0.92rem;">
                                Upload a photo or use your webcam on the left to watch Stage 2 classify distortions,
                                restore image quality, fuse dual detectors, and verify identities.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# -----------------------------
# Tab 2: Enroll Faces
# -----------------------------
with tab2:
    c_en_left, c_en_right = st.columns([6, 6], gap="large")
    with c_en_left:
        with st.container(border=True):
            st.markdown("#### Enroll New Identity")
            en_name = st.text_input("Person Name", placeholder="e.g., Anil")
            en_files = st.file_uploader(
                "Upload 2–5 clear photos of this person",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
            )
            if st.button("Enroll Person", type="primary", use_container_width=True):
                clean_name = (en_name or "").strip()
                if not clean_name or not en_files:
                    st.warning("Please enter a name and upload at least one photo.")
                else:
                    _, face_app, _ = load_models()
                    embs = []
                    with st.spinner("Aligning faces & computing 512-d ArcFace centroid..."):
                        for f in en_files:
                            arr = np.frombuffer(f.read(), np.uint8)
                            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            fs = face_app.get(im) if im is not None else []
                            if fs:
                                best_f = max(
                                    fs,
                                    key=lambda x: (x.bbox[2] - x.bbox[0])
                                    * (x.bbox[3] - x.bbox[1]),
                                )
                                if best_f.det_score >= 0.55:
                                    embs.append(best_f.normed_embedding)
                    if not embs:
                        st.error("No clear face (det_score >= 0.55) detected in those photos.")
                    else:
                        db = load_db()
                        centroid = np.mean(embs, axis=0)
                        db[clean_name] = (
                            centroid / (np.linalg.norm(centroid) + 1e-8)
                        ).astype(np.float32)
                        save_db(db)
                        st.success(f"Enrolled **{clean_name}** from {len(embs)} photo(s)!")

    with c_en_right:
        with st.container(border=True):
            st.markdown("#### Enrolled Database (`custom_arcface_faces.pkl`)")
            db_now = load_db()
            if db_now:
                chips = "".join(
                    f'<span class="id-chip">{html.escape(k)}</span>'
                    for k in sorted(db_now.keys())
                )
                st.markdown(f'<div class="chip-wrap">{chips}</div>', unsafe_allow_html=True)
                st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

                rm_name = st.selectbox("Select Identity to Remove", sorted(db_now.keys()))
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Remove Selected", use_container_width=True):
                        db_now.pop(rm_name, None)
                        save_db(db_now)
                        st.rerun()
                with b2:
                    st.download_button(
                        "Download .pkl",
                        data=DB_FILE.read_bytes(),
                        file_name="custom_arcface_faces.pkl",
                        mime="application/octet-stream",
                        use_container_width=True,
                    )
            else:
                st.info("No custom identities enrolled yet.")

# -----------------------------
# Tab 3: Benchmarks & Metrics
# -----------------------------
with tab3:
    with st.container(border=True):
        st.markdown(
            """
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Clean Precision @ 0.70</div>
                    <div class="kpi-val kpi-accent">90.9%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">5-Cond Mean Precision</div>
                    <div class="kpi-val kpi-accent">87.98%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Stage 2B LFW Accuracy</div>
                    <div class="kpi-val kpi-accent">100.0%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        p1 = RESULTS_DIR / "module2a_detection_precision_comparison.png"
        p2 = RESULTS_DIR / "module2b_confusion_matrix.png"
        c1, c2 = st.columns(2, gap="medium")
        if p1.exists():
            c1.image(
                str(p1),
                caption="Stage 2A 5-Condition Precision & Confidence Sweep",
                use_container_width=True,
            )
        if p2.exists():
            c2.image(
                str(p2),
                caption="Stage 2B LFW ArcFace + Linear SVM Confusion Matrix",
                use_container_width=True,
            )

    csv_real = RESULTS_DIR / "module2a_ablation_results_real_gt.csv"
    csv_sweep = RESULTS_DIR / "module2a_threshold_sweep.csv"
    t1, t2 = st.columns(2, gap="large")
    with t1:
        if csv_real.exists():
            with st.container(border=True):
                st.markdown("#### Real `WIDER_val` GT Ablation (`conf = 0.50`)")
                render_glass_table(pd.read_csv(csv_real))
    with t2:
        if csv_sweep.exists():
            with st.container(border=True):
                st.markdown("#### Clean Confidence Sweep (`0.40` → `0.70`)")
                render_glass_table(pd.read_csv(csv_sweep))
