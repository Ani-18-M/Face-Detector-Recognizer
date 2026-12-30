import os
import pickle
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
    page_title="Stage 2: Precision Face Detection & Recognition",
    page_icon="🛡️",
    layout="wide",
)

STAGE2_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STAGE2_DIR / "results"
EMBEDS_DIR = STAGE2_DIR / "embeddings"
EMBEDS_DIR.mkdir(parents=True, exist_ok=True)
DB_FILE = EMBEDS_DIR / "custom_arcface_faces.pkl"

CONDITIONS = ["clean", "low_light", "salt_pepper", "gaussian_noise", "motion_blur"]


def resolve_yolo_weights() -> Path:
    candidates = [
        STAGE2_DIR / "yolov9_face_best.pt",
        STAGE2_DIR.parent / "trained" / "yolov9_face_best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


@st.cache_resource(show_spinner="Loading Stage 2 models (YOLOv9 + SCRFD + ArcFace)...")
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


# -----------------------------
# Module 2A: Degradation & Restoration
# -----------------------------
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


# -----------------------------
# Module 2A: Dual-Detector WBF + Landmark FP Gate
# -----------------------------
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


# -----------------------------
# Module 2B: Recognition DB & Matching
# -----------------------------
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


def render_table(df: pd.DataFrame) -> None:
    """Render a DataFrame as a native Markdown table without pyarrow."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = [
        "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    st.markdown("\n".join([header, sep, *body]))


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
        col = (94, 197, 34) if name != "Unknown" else (68, 68, 239)
        lbl = f"{name} ({sim:.2f})" if name != "Unknown" else "Unknown"
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(
            vis, lbl, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2
        )
        rows.append(
            {
                "#": i,
                "Identity": name,
                "Similarity": round(float(sim), 3),
                "Det Score": round(float(s), 3),
            }
        )

    input_vis_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    output_vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return input_vis_rgb, output_vis_rgb, route, len(boxes), len(db), rows


# -----------------------------
# Streamlit UI
# -----------------------------
st.markdown(
    """
    <div style="background:linear-gradient(135deg,#0f172a,#0f766e);padding:20px 26px;border-radius:16px;color:#fff;margin-bottom:16px">
        <h2 style="margin:0;">Stage 2: Precision Face Detection & Recognition</h2>
        <p style="margin:6px 0 0;opacity:0.9;">
            Auto-Degradation Router • YOLOv9 + SCRFD (WBF) • 5-Point Landmark Gate • ArcFace Strict Unknown Rejection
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

tab1, tab2, tab3 = st.tabs(["🔍 Detect & Recognize", "🪪 Enroll Faces", "📊 Benchmarks"])

with tab1:
    col_left, col_right = st.columns([5, 7], gap="large")
    with col_left:
        src_mode = st.radio(
            "Input Source", ["Upload Image", "Webcam"], horizontal=True
        )
        if src_mode == "Upload Image":
            up = st.file_uploader(
                "Upload Photo", type=["jpg", "jpeg", "png", "webp", "bmp"]
            )
            pil_in = Image.open(up).convert("RGB") if up is not None else None
        else:
            cam = st.camera_input("Take a Photo")
            pil_in = Image.open(cam).convert("RGB") if cam is not None else None

        cond = st.selectbox("Synthetic Test Condition", CONDITIONS, index=0)
        det_conf = st.slider("Detection Confidence Threshold", 0.30, 0.80, 0.50, 0.05)
        rec_thr = st.slider(
            "Strict Recognition Cosine Threshold", 0.35, 0.70, 0.50, 0.02
        )
        run_btn = st.button(
            "Analyze & Recognize", type="primary", use_container_width=True
        )

    with col_right:
        if pil_in is not None and run_btn:
            with st.spinner("Running Auto-Restoration + Stage 2A + ArcFace..."):
                in_rgb, out_rgb, route, n_faces, n_db, rows = run_inference(
                    np.array(pil_in), cond, det_conf, rec_thr
                )
            m1, m2, m3 = st.columns(3)
            m1.metric("Detected Route", route)
            m2.metric("Verified Faces", n_faces)
            m3.metric("Enrolled Identities", n_db)

            c_a, c_b = st.columns(2)
            c_a.image(in_rgb, caption=f"Input ({cond})", use_container_width=True)
            c_b.image(
                out_rgb,
                caption="Stage 2A + 2B Output (Green=Known, Red=Unknown)",
                use_container_width=True,
            )

            if rows:
                render_table(pd.DataFrame(rows))
            else:
                st.info("No verified faces passed the confidence and landmark gate.")
        elif pil_in is not None:
            st.image(pil_in, caption="Ready — click 'Analyze & Recognize'", use_container_width=True)
        else:
            st.info("Upload an image or capture via webcam on the left to test Stage 2.")

with tab2:
    st.subheader("Custom Face Enrollment (ArcFace 512-d Centroid)")
    en_name = st.text_input("Person Name", placeholder="e.g., Anil")
    en_files = st.file_uploader(
        "Upload 2–5 clear photos of this person",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    c_en1, c_en2 = st.columns([2, 1])
    with c_en1:
        if st.button("Enroll Person", type="primary", use_container_width=True):
            clean_name = (en_name or "").strip()
            if not clean_name or not en_files:
                st.warning("Please enter a name and upload at least one photo.")
            else:
                _, face_app, _ = load_models()
                embs = []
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
                    st.error("No clear face (det_score >= 0.55) found in uploaded photos.")
                else:
                    db = load_db()
                    centroid = np.mean(embs, axis=0)
                    db[clean_name] = (
                        centroid / (np.linalg.norm(centroid) + 1e-8)
                    ).astype(np.float32)
                    save_db(db)
                    st.success(f"Enrolled **{clean_name}** using {len(embs)} photo(s)!")

    db_now = load_db()
    st.write(
        "**Currently Enrolled Identities:**",
        ", ".join(sorted(db_now.keys())) if db_now else "None",
    )

    if db_now:
        col_del, col_dl = st.columns(2)
        with col_del:
            rm_name = st.selectbox("Remove Identity", sorted(db_now.keys()))
            if st.button("Delete Selected Identity"):
                db_now.pop(rm_name, None)
                save_db(db_now)
                st.rerun()
        with col_dl:
            st.download_button(
                "Download custom_arcface_faces.pkl",
                data=DB_FILE.read_bytes(),
                file_name="custom_arcface_faces.pkl",
                mime="application/octet-stream",
            )

with tab3:
    st.subheader("Stage 2A Detection & Stage 2B Recognition Benchmarks")
    p1 = RESULTS_DIR / "module2a_detection_precision_comparison.png"
    p2 = RESULTS_DIR / "module2b_confusion_matrix.png"
    c1, c2 = st.columns(2)
    if p1.exists():
        c1.image(str(p1), caption="Stage 2A Precision & Confidence Sweep", use_container_width=True)
    if p2.exists():
        c2.image(str(p2), caption="Stage 2B LFW ArcFace + SVM Confusion Matrix", use_container_width=True)

    csv_real = RESULTS_DIR / "module2a_ablation_results_real_gt.csv"
    csv_sweep = RESULTS_DIR / "module2a_threshold_sweep.csv"
    if csv_real.exists():
        st.markdown("**Real `WIDER_val` GT 5-Condition Ablation (`conf = 0.50`)**")
        render_table(pd.read_csv(csv_real))
    if csv_sweep.exists():
        st.markdown("**Clean Confidence Threshold Sweep (`0.40` → `0.70`)**")
        render_table(pd.read_csv(csv_sweep))
