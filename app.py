"""RoadLens — Vehicle Vision Intelligence Dashboard
Run from the project root: streamlit run app.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "data" / "vehicle_dataset" / "annotations" / "vehicles_coco.json"
IMAGE_DIR = ROOT / "data" / "vehicle_dataset" / "images"
METRICS_PATH = ROOT / "metrics.json"
EVAL_PATH = ROOT / "evaluation_results.json"
MODEL_PATH = ROOT / "model.pt"
MAPPING_PATH = ROOT / "checkpoints" / "class_mapping.json"

# ---------- Model: keep this architecture in sync with train.py ----------
class SmallCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------- Data helpers ----------
@st.cache_data
def read_json(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def resolve_image(file_name):
    direct = IMAGE_DIR / file_name
    if direct.exists():
        return direct
    matches = list(IMAGE_DIR.rglob(Path(file_name).name)) if IMAGE_DIR.exists() else []
    return matches[0] if matches else None


def annotation_groups(coco):
    grouped = {}
    for ann in coco.get("annotations", []):
        grouped.setdefault(ann.get("image_id"), []).append(ann)
    return grouped


def annotated_image(file_name, annotations, categories):
    """Render COCO xywh boxes and class labels over the original image."""
    path = resolve_image(file_name)
    if path is None:
        return None
    frame = cv2.imread(str(path))
    if frame is None:
        return None
    palette = {
        "car": (55, 105, 235), "motorcycle": (70, 150, 65),
        "bus": (20, 165, 235), "truck": (190, 105, 40),
        "bicycle": (180, 70, 160),
    }
    for ann in annotations:
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue
        x, y, w, h = [int(round(float(v))) for v in bbox]
        name = categories.get(ann.get("category_id"), "object")
        color = palette.get(name, (40, 40, 40))
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(frame.shape[1] - 1, x + w), min(frame.shape[0] - 1, y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, frame.shape[1] // 500))
        font_scale = max(.48, frame.shape[1] / 1800)
        thickness = max(1, frame.shape[1] // 900)
        (tw, th), baseline = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        label_y = max(th + 8, y1)
        cv2.rectangle(frame, (x1, label_y - th - 8), (x1 + tw + 10, label_y + baseline - 3), color, -1)
        cv2.putText(frame, name, (x1 + 5, label_y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@st.cache_resource
def load_classifier():
    mapping = read_json(str(MAPPING_PATH))
    if not MODEL_PATH.exists() or not mapping:
        return None, [], "Model file or class mapping is missing."
    class_names = mapping.get("class_names", [])
    if not class_names:
        return None, [], "No class_names found in checkpoints/class_mapping.json."
    model = SmallCNN(len(class_names))
    try:
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model, class_names, None
    except Exception as exc:
        return None, class_names, str(exc)


def preprocess_crop(image):
    arr = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0)


# ---------- Page setup and visual system ----------
st.set_page_config(page_title="RoadLens | Vehicle Vision", page_icon="🚘", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --canvas:#F5F5F0; --sand:#ECEAE4; --white:#FFFFFF; --orange:#F05537;
        --ink:#111111; --muted:#777777; --line:#E5E3DE; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:var(--canvas); }
header[data-testid="stHeader"] { background:rgba(245,245,240,.92); }
.block-container { padding-top:1.45rem; padding-bottom:3rem; max-width:1500px; }
[data-testid="stSidebar"] { background:var(--sand); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1.5rem; }
.brand { font-family:'Manrope',sans-serif; font-size:1.35rem; font-weight:800; letter-spacing:-.7px; }
.brand-mark { display:inline-flex; width:38px; height:38px; border-radius:10px; align-items:center;
              justify-content:center; background:#202B35; color:#FFFFFF; margin-right:10px; font-size:.78rem;
              font-weight:800; letter-spacing:-.5px; border:1px solid #354553; }
.sidebar-caption { color:var(--muted); font-size:.82rem; margin-top:2px; }
.eyebrow { color:var(--orange); text-transform:uppercase; letter-spacing:1.5px; font-weight:700; font-size:.72rem; }
.page-title { font-family:'Manrope',sans-serif; font-size:2rem; line-height:1.12; font-weight:800;
              letter-spacing:-1.1px; margin:.25rem 0 .35rem; color:var(--ink); }
.page-subtitle { color:var(--muted); font-size:.96rem; margin-bottom:1.35rem; }
.hero { background:var(--sand); border:1px solid var(--line); border-radius:20px; padding:26px 30px;
        margin-bottom:22px; }
.hero h1 { font-family:'Manrope',sans-serif; font-size:2.15rem; line-height:1.12; letter-spacing:-1.2px;
           margin:7px 0 8px; color:var(--ink); }
.hero p { color:var(--muted); font-size:1rem; margin:0; max-width:760px; }
.hero-chip { display:inline-block; background:#fff; border:1px solid var(--line); border-radius:999px;
             padding:6px 11px; color:var(--muted); font-size:.75rem; font-weight:600; margin-right:6px; }
.metric-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:17px 18px;
               min-height:112px; box-shadow:0 3px 12px rgba(17,17,17,.025); }
.metric-label { color:var(--muted); font-size:.82rem; font-weight:600; }
.metric-value { color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.9rem; font-weight:800;
                letter-spacing:-.8px; margin-top:7px; }
.metric-note { color:var(--muted); font-size:.72rem; margin-top:2px; }
.section-heading { font-family:'Manrope',sans-serif; font-size:1.15rem; font-weight:800;
                   letter-spacing:-.35px; margin:1.35rem 0 .7rem; }
.panel { background:#fff; border:1px solid var(--line); border-radius:16px; padding:18px 20px;
         box-shadow:0 3px 12px rgba(17,17,17,.025); }
.panel-muted { background:var(--sand); border:1px solid var(--line); border-radius:16px; padding:18px 20px; }
.small-muted { color:var(--muted); font-size:.82rem; }
.status-pill { display:inline-block; background:#fce9e4; color:#b93d25; border-radius:999px;
               padding:5px 10px; font-size:.73rem; font-weight:700; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px;
                              padding:14px 16px; box-shadow:0 3px 12px rgba(17,17,17,.025); }
div[data-testid="stMetric"] label { color:var(--muted); }
.stButton > button, .stDownloadButton > button { background:var(--orange); color:#fff; border:1px solid var(--orange);
    border-radius:10px; font-weight:700; padding:.55rem 1rem; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#d9472d; color:#fff; border-color:#d9472d; }
.stTextInput input, .stSelectbox div[data-baseweb="select"], .stFileUploader section {
    border-radius:10px; }
/* Consistent filled navigation across every dashboard page */
[data-testid="stSidebar"] div[role="radiogroup"] {
    display:flex;
    flex-direction:column;
    gap:.48rem;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
    background:#F5F5F0;
    border:1px solid #E5E3DE;
    border-radius:11px;
    padding:10px 12px;
    min-height:42px;
    color:#202B35;
    font-weight:600;
    transition:background .18s ease, border-color .18s ease, transform .18s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background:#FCE9E4;
    border-color:#F3B6A8;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background:#F05537;
    border:1px solid #F05537;
    color:#FFFFFF;
    box-shadow:0 3px 9px rgba(240,85,55,.16);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
    color:#FFFFFF !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color:inherit;
    font-weight:600;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) div {
    color:#FFFFFF !important;
}
hr { border-color:var(--line); }
[data-testid="stImage"] img { border-radius:12px; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">RL</span>RoadLens</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">VEHICLE VISION INTELLIGENCE</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigation",
        ["Overview", "Dataset Explorer", "Training", "Evaluation", "Try the Model", "AI Auditor"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**PROJECT STATUS**")
    st.markdown('<span class="status-pill">Vehicle dataset</span>', unsafe_allow_html=True)
    st.caption("Computer Vision  ·  PyTorch  ·  Grounding DINO  ·  RAG")
    st.divider()
    st.caption("VEHICLE VISION WORKSPACE")

# Load source data
coco = read_json(str(COCO_PATH))
if not coco:
    st.markdown('<div class="hero"><div class="eyebrow">ROADLENS / VEHICLE VISION WORKSPACE</div><h1>Vehicle Vision Intelligence</h1><p>Dataset, model training and evaluation workspace.</p></div>', unsafe_allow_html=True)
    st.error(f"COCO annotation file was not found. Expected location: {COCO_PATH}")
    st.info("Check that data/vehicle_dataset/annotations/vehicles_coco.json exists inside the project folder.")
    st.stop()

categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
images = coco.get("images", [])
annotations = coco.get("annotations", [])
groups = annotation_groups(coco)
annotated_ids = set(groups)
counts = {name: 0 for name in categories.values()}
for ann in annotations:
    name = categories.get(ann.get("category_id"))
    if name:
        counts[name] = counts.get(name, 0) + 1
unannotated_count = sum(1 for img in images if img.get("id") not in annotated_ids)

history = read_json(str(METRICS_PATH))
evaluation = read_json(str(EVAL_PATH))

# Header
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">ROADLENS &nbsp; / &nbsp; VEHICLE VISION WORKSPACE</div>
  <h1>{page if page != "Overview" else "Vehicle Vision Intelligence"}</h1>
  <p>Collect, annotate and explore vehicle imagery. Train custom models, evaluate performance and inspect your dataset with an AI-powered auditor.</p>
  <div style="margin-top:15px"><span class="hero-chip">150 images collected</span>
  <span class="hero-chip">5 vehicle classes</span><span class="hero-chip">Custom CNN</span></div>
</div>
""", unsafe_allow_html=True)

# Overview
if page == "Overview":
    st.markdown('<div class="eyebrow">AT A GLANCE</div><div class="section-heading">Dataset snapshot</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    metrics = [
        ("Images collected", f"{len(images):,}", "Images in the COCO index"),
        ("Annotated objects", f"{len(annotations):,}", "Bounding boxes across images"),
        ("Vehicle classes", f"{len(categories):,}", "Unique object categories"),
        ("Needs annotation", f"{unannotated_count:,}", "Images with no bounding boxes"),
    ]
    for col, (label, value, note) in zip(cols, metrics):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.markdown('<div class="section-heading">Annotation distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        dist = pd.DataFrame({"Vehicle class": list(counts.keys()), "Bounding boxes": list(counts.values())})
        if not dist.empty:
            st.bar_chart(dist.set_index("Vehicle class"), height=250, color="#F05537")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-heading">Pipeline progress</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="panel">
          <p> <b>01 · Collect</b><br><span class="small-muted">Playwright image acquisition</span></p>
          <p> <b>02 · Annotate</b><br><span class="small-muted">Grounding DINO zero-shot boxes</span></p>
          <p> <b>03 · Prepare</b><br><span class="small-muted">OpenCV preprocessing and augmentation</span></p>
          <p> <b>04 · Train</b><br><span class="small-muted">Custom CNN trained from random initialization</span></p>
          <p style="margin-bottom:0"><b>05 · Audit</b><br><span class="small-muted">LLM-powered RAG dataset auditor</span></p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Annotated image gallery <span class="small-muted">· Ground-truth bounding boxes</span></div>', unsafe_allow_html=True)
    st.caption(f"All {len(images)} dataset images are shown below. COCO bounding boxes are overlaid wherever annotations are available; images without boxes are clearly marked.")
    # Show the complete dataset, including images that currently have no boxes.
    gallery_ids = [img["id"] for img in images]
    gallery_cols = st.columns(3, gap="medium")
    lookup = {img["id"]: img for img in images}
    for idx, image_id in enumerate(gallery_ids):
        info = lookup[image_id]
        image_annotations = groups.get(image_id, [])
        rendered = annotated_image(info["file_name"], image_annotations, categories)
        with gallery_cols[idx % 3]:
            if rendered is not None:
                box_label = f'{len(image_annotations)} box(es)' if image_annotations else 'No annotations yet'
                st.image(rendered, caption=f'{info["file_name"]}  ·  {box_label}', use_container_width=True)
            else:
                st.warning(f'Image not found: {info["file_name"]}')
    st.caption("Model note: the CNN classifies vehicle crops; Grounding DINO is used separately for object annotation.")

# Dataset explorer
elif page == "Dataset Explorer":
    st.markdown('<div class="eyebrow">DATA QUALITY</div><div class="section-heading">Browse annotated images</div>', unsafe_allow_html=True)
    available_ids = [img["id"] for img in images if img.get("id") in groups]
    if not available_ids:
        st.warning("No annotated images were found in the COCO file.")
    else:
        lookup = {img["id"]: img for img in images}
        f1, f2 = st.columns([1, 1])
        selected_class = f1.selectbox("Filter by vehicle class", ["All classes"] + sorted(categories.values()))
        filtered = []
        for image_id in available_ids:
            anns = groups[image_id]
            if selected_class == "All classes" or any(categories.get(a["category_id"]) == selected_class for a in anns):
                filtered.append(image_id)
        selected_id = f2.selectbox("Select image", filtered, format_func=lambda value: lookup[value]["file_name"])
        info = lookup[selected_id]
        image_anns = groups[selected_id]
        rendered = annotated_image(info["file_name"], image_anns, categories)
        image_col, detail_col = st.columns([1.35, .85], gap="large")
        with image_col:
            st.markdown("**Ground-truth annotation preview**")
            if rendered is not None:
                st.image(rendered, use_container_width=True)
            else:
                st.error("Could not load this image from the dataset folder.")
        with detail_col:
            st.markdown("**Image summary**")
            st.metric("Bounding boxes", len(image_anns))
            class_names = [categories.get(a["category_id"], "unknown") for a in image_anns]
            st.write("**Detected classes**")
            st.write(", ".join(class_names))
            rows = []
            for ann in image_anns:
                x, y, w, h = ann["bbox"]
                rows.append({"Class": categories.get(ann["category_id"], "unknown"),
                             "X": round(x, 1), "Y": round(y, 1),
                             "Width": round(w, 1), "Height": round(h, 1),
                             "Area (px²)": round(w * h, 1)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.divider()
        st.markdown("**Other annotated samples**")
        thumbs = st.columns(4)
        for idx, image_id in enumerate(filtered[:8]):
            sample = lookup[image_id]
            preview = annotated_image(sample["file_name"], groups[image_id], categories)
            with thumbs[idx % 4]:
                if preview is not None:
                    st.image(preview, caption=sample["file_name"], use_container_width=True)

# Training
elif page == "Training":
    st.markdown('<div class="eyebrow">EXPERIMENT TRACKING</div><div class="section-heading">Training monitor</div>', unsafe_allow_html=True)
    if not history:
        st.warning("metrics.json is missing or empty. Run train.py to generate training history.")
    else:
        df = pd.DataFrame(history)
        if "epoch" in df.columns:
            df = df.set_index("epoch")
        metric_cols = st.columns(3)
        for col, key, label, fmt in [
            (metric_cols[0], "train_accuracy", "Latest train accuracy", ".1%"),
            (metric_cols[1], "validation_accuracy", "Latest validation accuracy", ".1%"),
            (metric_cols[2], "validation_loss", "Latest validation loss", ".4f"),
        ]:
            if key in df.columns and len(df):
                val = float(df[key].dropna().iloc[-1]) if df[key].notna().any() else None
                col.metric(label, format(val, fmt) if val is not None else "N/A")
            else:
                col.metric(label, "N/A")
        lcol, rcol = st.columns(2, gap="large")
        with lcol:
            st.markdown("**Loss by epoch**")
            loss_cols = [c for c in ["train_loss", "validation_loss"] if c in df.columns]
            if loss_cols:
                st.line_chart(df[loss_cols], color=["#F05537", "#777777"], height=270)
            else:
                st.info("Loss columns are not present in metrics.json.")
        with rcol:
            st.markdown("**Accuracy by epoch**")
            acc_cols = [c for c in ["train_accuracy", "validation_accuracy"] if c in df.columns]
            if acc_cols:
                st.line_chart(df[acc_cols], color=["#F05537", "#777777"], height=270)
            else:
                st.info("Accuracy columns are not present in metrics.json.")
        st.markdown("**Epoch history**")
        st.dataframe(df.reset_index(), use_container_width=True, hide_index=True)
    st.info("Training curves show the values saved by train.py. They are not object-detection mAP metrics.")

# Evaluation
elif page == "Evaluation":
    st.markdown('<div class="eyebrow">MODEL VALIDATION</div><div class="section-heading">Evaluation results</div>', unsafe_allow_html=True)
    if not evaluation:
        st.warning("evaluation_results.json is not available yet.")
        st.caption("Your current training script may only save loss and accuracy in metrics.json. Add a separate evaluation step to generate precision, recall, F1 and a confusion matrix.")
    else:
        ecols = st.columns(4)
        for col, key, label in zip(ecols, ["accuracy", "macro_f1", "precision", "recall"],
                                   ["Accuracy", "Macro F1", "Precision", "Recall"]):
            val = evaluation.get(key)
            col.metric(label, f"{val:.3f}" if isinstance(val, (int, float)) else "N/A")
        per_class = evaluation.get("per_class")
        if per_class:
            st.markdown("**Per-class performance**")
            st.dataframe(pd.DataFrame(per_class).T if isinstance(per_class, dict) else pd.DataFrame(per_class),
                         use_container_width=True)
        matrix = evaluation.get("confusion_matrix")
        if matrix:
            names = evaluation.get("class_names", list(categories.values()))
            st.markdown("**Confusion matrix**")
            st.dataframe(pd.DataFrame(matrix, index=names, columns=names), use_container_width=True)
        if "best_validation_loss" in evaluation:
            st.metric("Best validation loss", f'{evaluation["best_validation_loss"]:.4f}')

# Try model
elif page == "Try the Model":
    st.markdown('<div class="eyebrow">LIVE INFERENCE</div><div class="section-heading">Try your trained CNN</div>', unsafe_allow_html=True)
    st.write("Upload a **cropped vehicle image** to classify it into one of the five training categories.")
    upload = st.file_uploader("Choose a vehicle crop", type=["jpg", "jpeg", "png", "webp"])
    if upload:
        pil = Image.open(upload).convert("RGB")
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.image(pil, caption="Uploaded vehicle crop", use_container_width=True)
        model, class_names, error = load_classifier()
        with right:
            if error:
                st.error(error)
            else:
                with torch.no_grad():
                    probabilities = torch.softmax(model(preprocess_crop(pil)), dim=1)[0].numpy()
                best = int(np.argmax(probabilities))
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<div class="eyebrow">PREDICTION</div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-family:Manrope;font-size:2rem;font-weight:800">{class_names[best].title()}</div>', unsafe_allow_html=True)
                st.metric("Confidence", f"{probabilities[best] * 100:.1f}%")
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("**Class probabilities**")
                st.bar_chart(pd.Series(probabilities, index=class_names, name="Probability"), color="#F05537")

# AI auditor
elif page == "AI Auditor":
    st.markdown('<div class="eyebrow">ASK YOUR DATASET</div><div class="section-heading">AI dataset auditor</div>', unsafe_allow_html=True)
    st.write("Ask questions about class balance, annotations, bounding-box quality and model results.")
    try:
        from llm_auditor import ask_auditor
    except Exception as exc:
        st.error(f"Could not import llm_auditor.py: {exc}")
        st.stop()
    if "auditor_chat" not in st.session_state:
        st.session_state.auditor_chat = []
    for message in st.session_state.auditor_chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask something about your vehicle dataset...")
    if prompt:
        st.session_state.auditor_chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Reviewing dataset context..."):
                try:
                    answer = ask_auditor(prompt)
                    answer = answer if isinstance(answer, str) else str(answer)
                except Exception as exc:
                    answer = f"Auditor error: {exc}"
            st.markdown(answer)
        st.session_state.auditor_chat.append({"role": "assistant", "content": answer})
