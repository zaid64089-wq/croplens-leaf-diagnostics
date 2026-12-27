import csv
import io
import json
import textwrap
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageFilter, ImageOps, ImageStat
from torchvision import models, transforms

st.set_page_config(
    page_title="CropLens · Crop Disease Prediction",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = Path("artifacts/model.pt")
METRICS_PATH = Path("artifacts/metrics.json")
LOW_CONFIDENCE = 0.70

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# keyword in class name -> (cause, what to look for, what to do). Order matters.
GUIDE = {
    "cedar apple rust": ("Fungus", "Orange-yellow leaf spots.", "Remove nearby juniper/cedar galls where practical; use resistant varieties."),
    "common rust": ("Fungus", "Small reddish-brown pustules on both leaf sides.", "Plant resistant hybrids and scout early."),
    "northern leaf blight": ("Fungus", "Long cigar-shaped grey-tan lesions.", "Rotate crops, manage residue, use resistant hybrids."),
    "gray leaf spot": ("Fungus", "Narrow rectangular lesions between veins.", "Rotate crops and improve airflow and residue management."),
    "black rot": ("Fungus", "Dark-edged spots; fruit may rot and shrivel.", "Prune infected wood and remove mummified fruit."),
    "scab": ("Fungus", "Olive to black velvety spots.", "Clear fallen leaves and prune for airflow."),
    "esca": ("Fungal trunk disease", "Striped discoloration between veins.", "Mark affected vines, prune in dry weather, remove dead wood."),
    "isariopsis": ("Fungus", "Irregular brown blotches.", "Remove infected leaves and keep the canopy open."),
    "haunglongbing": ("Bacterium spread by psyllids", "Blotchy, uneven yellowing.", "Get it confirmed by plant health authorities; control psyllids."),
    "bacterial spot": ("Bacterium", "Small dark water-soaked spots.", "Use clean seed, avoid overhead watering and handling wet plants."),
    "early blight": ("Fungus", "Brown spots with target-like rings, older leaves first.", "Remove affected leaves, mulch, rotate crops."),
    "late blight": ("Water mould", "Large dark wet-looking patches that spread fast.", "Act urgently: isolate or destroy infected plants and contact an expert."),
    "leaf mold": ("Fungus", "Yellow patches above, olive mould below.", "Lower humidity and space plants well."),
    "septoria": ("Fungus", "Many small spots with grey centres.", "Remove lower infected leaves and water at soil level."),
    "spider mites": ("Mite pest", "Fine speckling and webbing.", "Check leaf undersides; rinse off mites and protect natural predators."),
    "target spot": ("Fungus", "Brown lesions with concentric rings.", "Improve airflow and remove crop debris."),
    "curl": ("Virus spread by whiteflies", "Upward curling, yellow leaf edges.", "Control whiteflies and remove infected plants."),
    "mosaic": ("Virus", "Mottled light and dark green leaves.", "Remove infected plants and disinfect hands and tools."),
    "powdery mildew": ("Fungus", "White powdery coating.", "Increase sunlight and airflow; avoid excess nitrogen."),
    "leaf scorch": ("Fungus", "Purple-brown spots that merge and dry leaves.", "Remove old leaves and avoid wetting foliage."),
}

st.markdown("""
<style>
:root {
    --paper: #faf8f5;
    --surface: #ffffff;
    --ink: #1b241e;
    --muted: #5c6960;
    --line: #dfe5df;
    --forest: #1f4d36;
    --forest-soft: #eef4f0;
    --amber-bg: #fcf6ea;
    --amber-line: #b97a19;
    --ok-bg: #eff7f1;
    --ok-line: #276f45;
    --unsure-bg: #f3f4f3;
    --unsure-line: #768079;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--paper) !important;
    color: var(--ink);
    overflow-x: hidden;
    -webkit-text-size-adjust: 100%;
}

[data-testid="stHeader"] {
    background: rgba(250, 248, 245, 0.85) !important;
    backdrop-filter: blur(8px);
}

.block-container {
    padding-top: clamp(2.4rem, 5vw, 3.6rem);
    padding-bottom: 3rem;
    padding-left: clamp(1rem, 3.5vw, 2.5rem);
    padding-right: clamp(1rem, 3.5vw, 2.5rem);
    max-width: 1040px;
    width: 100%;
}

[data-testid="column"], [data-testid="stHorizontalBlock"] > div {
    min-width: 0;
}

.editorial-head {
    border-bottom: 1px solid var(--line);
    padding: 0 0 20px 0;
    margin-bottom: 20px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px 24px;
}
.editorial-kicker {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--forest);
    margin: 0 0 6px 0;
}
.editorial-title {
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(1.9rem, 3.6vw, 2.55rem);
    font-weight: 600;
    line-height: 1.1;
    color: var(--ink);
    margin: 0;
    letter-spacing: -0.02em;
}
.editorial-sub {
    color: var(--muted);
    font-size: clamp(0.95rem, 1.4vw, 1.02rem);
    margin: 8px 0 0 0;
    max-width: 56ch;
}
.editorial-meta {
    font-size: 0.82rem;
    color: var(--muted);
    border-left: 2px solid var(--line);
    padding-left: 12px;
    line-height: 1.5;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 18px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    padding: 10px 2px !important;
    color: var(--muted) !important;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    color: var(--forest) !important;
    border-bottom: 2px solid var(--forest) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--surface) !important;
    border: 1px dashed #b6c4ba !important;
    border-radius: 12px !important;
    padding: 18px 20px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--forest) !important;
    background: var(--forest-soft) !important;
}

.verdict {
    border-radius: 12px;
    padding: clamp(16px, 2.5vw, 22px);
    border: 1px solid var(--line);
    border-left-width: 4px;
    margin-bottom: 14px;
    color: var(--ink);
    overflow-wrap: anywhere;
}
.verdict.ok { background: var(--ok-bg); border-color: #c7e0d0; border-left-color: var(--ok-line); }
.verdict.sick { background: var(--amber-bg); border-color: #ecd7b2; border-left-color: var(--amber-line); }
.verdict.unsure { background: var(--unsure-bg); border-color: #d6dbd7; border-left-color: var(--unsure-line); }
.verdict-eyebrow {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 4px;
}
.verdict h2 {
    font-family: Georgia, "Times New Roman", serif;
    color: var(--ink);
    font-size: clamp(1.25rem, 2.2vw, 1.65rem);
    line-height: 1.2;
    margin: 0 0 6px 0;
    padding: 0;
    font-weight: 600;
}

.guide-box {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
    margin: 12px 0 18px 0;
}

.stDownloadButton > button, .stButton > button {
    border-radius: 10px !important;
    border: 1px solid var(--forest) !important;
    background: var(--forest) !important;
    color: #ffffff !important;
    font-weight: 500 !important;
    padding: 0.55rem 1rem !important;
}
.stDownloadButton > button:hover, .stButton > button:hover {
    background: #173b29 !important;
    border-color: #173b29 !important;
}

@media (max-width: 768px) {
    .editorial-meta {
        border-left: none;
        border-top: 1px solid var(--line);
        padding-left: 0;
        padding-top: 10px;
        width: 100%;
    }
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.85rem !important;
    }
    [data-testid="stHorizontalBlock"] > div {
        width: 100% !important;
        flex: 1 1 100% !important;
    }
    .stDownloadButton > button, .stButton > button {
        width: 100%;
    }
}
</style>
""", unsafe_allow_html=True)


def parse_label(raw: str) -> tuple[str, str]:
    crop, condition = raw.split("___", 1) if "___" in raw else ("Crop", raw)
    clean = lambda s: " ".join(s.replace("_", " ").split())
    return clean(crop), clean(condition)


def get_guide(condition: str):
    return next((v for k, v in GUIDE.items() if k in condition.lower()), None)


def get_accuracy(metrics: dict) -> str:
    for key in ("test_accuracy", "accuracy", "val_accuracy", "best_val_acc"):
        val = metrics.get(key)
        if isinstance(val, (int, float)):
            return f"{val * 100 if val <= 1 else val:.2f}%"
    return "Not recorded"


def _pdf_escape(text: str) -> str:
    ascii_text = text.encode("latin-1", "replace").decode("latin-1")
    return ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_pdf_lines(text: str, width: int = 78, indent: str = "") -> list[str]:
    wrapped = textwrap.wrap(text, width=max(20, width - len(indent))) or [""]
    return [f"{indent}{line}" for line in wrapped]


def build_pdf_report(report: dict, guide) -> bytes:
    predictions = report.get("predictions") or []
    best = predictions[0] if predictions else {"crop": "Unknown", "condition": "Unknown", "confidence": 0.0}
    low_conf = bool(report.get("low_confidence", False))
    verdict_label = "Uncertain - Retake Photo" if low_conf else f"{best['crop']} - {best['condition']}"
    confidence_pct = float(best.get("confidence", 0.0)) * 100.0

    ops: list[str] = []

    ops.append("0.12 0.30 0.21 rg")
    ops.append("40 712 532 54 re f")
    ops.append("1 1 1 rg")
    ops.append(f"BT /F2 17 Tf 56 741 Td ({_pdf_escape('CropLens - Leaf Diagnostic Report')}) Tj ET")
    ops.append(f"BT /F1 10 Tf 56 723 Td ({_pdf_escape('PlantVillage MobileNetV2 Screening Summary')}) Tj ET")

    y = 688
    ops.append("0.97 0.97 0.96 rg")
    ops.append(f"40 {y - 44} 532 56 re f")
    ops.append("0.82 0.85 0.83 RG 0.8 w")
    ops.append(f"40 {y - 44} 532 56 re S")

    meta_rows = [
        ("Generated (UTC):", str(report.get("time_utc", ""))),
        ("Source file:", str(report.get("file", ""))),
        ("Top confidence:", f"{confidence_pct:.2f}%"),
    ]
    ops.append("0.11 0.14 0.12 rg")
    row_y = y - 14
    for label, val in meta_rows:
        trimmed = val if len(val) <= 68 else "..." + val[-65:]
        ops.append(f"BT /F2 9.5 Tf 54 {row_y} Td ({_pdf_escape(label)}) Tj ET")
        ops.append(f"BT /F1 9.5 Tf 165 {row_y} Td ({_pdf_escape(trimmed)}) Tj ET")
        row_y -= 16

    y = 620
    if low_conf:
        fill_rgb, border_rgb = "0.95 0.96 0.95 rg", "0.46 0.50 0.47 RG"
    elif "healthy" in str(best.get("condition", "")).lower():
        fill_rgb, border_rgb = "0.94 0.97 0.95 rg", "0.15 0.44 0.27 RG"
    else:
        fill_rgb, border_rgb = "0.99 0.96 0.92 rg", "0.72 0.48 0.10 RG"

    ops.append(fill_rgb)
    ops.append(f"40 {y - 42} 532 48 re f")
    ops.append(border_rgb)
    ops.append("1.4 w")
    ops.append(f"40 {y - 42} 532 48 re S")
    ops.append("0.11 0.14 0.12 rg")
    ops.append(f"BT /F2 9 Tf 54 {y - 14} Td ({_pdf_escape('PRIMARY VERDICT')}) Tj ET")
    wrapped_verdict = _wrap_pdf_lines(verdict_label, width=68)
    ops.append(f"BT /F2 13 Tf 54 {y - 32} Td ({_pdf_escape(wrapped_verdict[0])}) Tj ET")

    y = 552
    ops.append("0.12 0.30 0.21 rg")
    ops.append(f"BT /F2 12 Tf 40 {y} Td ({_pdf_escape('Top Possibilities')}) Tj ET")
    y -= 10
    ops.append("0.82 0.85 0.83 RG 0.8 w")
    ops.append(f"40 {y} 572 {y} m 572 {y} l S")
    y -= 18

    ops.append("0.36 0.41 0.38 rg")
    ops.append(f"BT /F2 9.5 Tf 48 {y} Td ({_pdf_escape('#')}) Tj ET")
    ops.append(f"BT /F2 9.5 Tf 74 {y} Td ({_pdf_escape('Crop')}) Tj ET")
    ops.append(f"BT /F2 9.5 Tf 205 {y} Td ({_pdf_escape('Condition')}) Tj ET")
    ops.append(f"BT /F2 9.5 Tf 490 {y} Td ({_pdf_escape('Confidence')}) Tj ET")
    y -= 8
    ops.append(f"40 {y} m 572 {y} l S")
    y -= 16

    for idx, item in enumerate(predictions, start=1):
        if y < 180:
            break
        if idx % 2 == 1:
            ops.append("0.98 0.98 0.97 rg")
            ops.append(f"40 {y - 4} 532 18 re f")
        pct = float(item.get("confidence", 0.0)) * 100.0
        crop_txt = str(item.get("crop", ""))[:22]
        cond_txt = str(item.get("condition", ""))[:44]
        ops.append("0.11 0.14 0.12 rg")
        ops.append(f"BT /F1 9.5 Tf 48 {y} Td ({_pdf_escape(str(idx))}) Tj ET")
        ops.append(f"BT /F1 9.5 Tf 74 {y} Td ({_pdf_escape(crop_txt)}) Tj ET")
        ops.append(f"BT /F1 9.5 Tf 205 {y} Td ({_pdf_escape(cond_txt)}) Tj ET")
        ops.append(f"BT /F2 9.5 Tf 490 {y} Td ({_pdf_escape(f'{pct:.2f}%')}) Tj ET")
        y -= 20

    y = max(y - 14, 240)
    ops.append("0.12 0.30 0.21 rg")
    ops.append(f"BT /F2 12 Tf 40 {y} Td ({_pdf_escape('Agronomic Guidance')}) Tj ET")
    y -= 10
    ops.append("0.82 0.85 0.83 RG 0.8 w")
    ops.append(f"40 {y} 572 {y} l S")
    y -= 20

    guidance_lines: list[tuple[str, str]] = []
    if low_conf:
        guidance_lines.append(("Status:", "Confidence is below 70%. Retake the photo in even daylight with one centered leaf."))
    elif guide:
        cause, signs, action = guide
        guidance_lines.extend([
            ("Cause:", cause),
            ("What to look for:", signs),
            ("Next step:", action),
        ])
    elif "healthy" in str(best.get("condition", "")).lower():
        guidance_lines.append(("Status:", "No immediate treatment needed. Continue routine scouting."))
    else:
        guidance_lines.append(("Status:", "No specific management note is registered for this class yet."))

    guidance_lines.append(("Note:", "Confirm with an agricultural extension officer before spraying."))

    for label, text in guidance_lines:
        wrapped = _wrap_pdf_lines(text, width=74)
        ops.append("0.11 0.14 0.12 rg")
        ops.append(f"BT /F2 10 Tf 48 {y} Td ({_pdf_escape(label)}) Tj ET")
        for line_idx, line in enumerate(wrapped):
            line_y = y if line_idx == 0 else y - (line_idx * 14)
            x_pos = 165 if line_idx == 0 else 64
            ops.append(f"BT /F1 10 Tf {x_pos} {line_y} Td ({_pdf_escape(line)}) Tj ET")
        y -= (len(wrapped) * 14) + 8

    stream_bytes = "\n".join(ops).encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R /F2 6 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream\nendobj\n",
        b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


@st.cache_resource
def load_artifacts():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    classes = next(
        (metrics[k] for k in ("classes", "class_names", "labels")
         if isinstance(metrics.get(k), list) and metrics[k]),
        None,
    )

    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(MODEL_PATH, map_location="cpu")

    if isinstance(ckpt, dict):
        state = (
            ckpt.get("model_state")
            or ckpt.get("state_dict")
            or ckpt.get("model_state_dict")
            or ckpt
        )
        if not classes and isinstance(ckpt.get("classes"), list) and ckpt["classes"]:
            classes = ckpt["classes"]
    else:
        state = ckpt

    if not classes:
        raise ValueError("No class list found in metrics.json or model.pt.")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint weights are not in a valid state_dict mapping.")

    cleaned_state = {
        k.removeprefix("module.").removeprefix("model."): v
        for k, v in state.items()
    }

    model = models.mobilenet_v2(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(cleaned_state)
    model.eval()
    return model, [str(c) for c in classes], metrics


def predict(model, classes, img, top_k):
    with torch.no_grad():
        probs = torch.softmax(model(TF(img).unsqueeze(0)), dim=1)[0]
    values, indices = torch.topk(probs, min(top_k, len(classes)))
    results = []
    for p, i in zip(values.tolist(), indices.tolist()):
        crop, condition = parse_label(classes[i])
        results.append({"crop": crop, "condition": condition, "confidence": float(p)})
    return results


def photo_warnings(img) -> list[str]:
    small = img.copy()
    small.thumbnail((512, 512))
    grey = small.convert("L")
    brightness = ImageStat.Stat(grey).mean[0]
    sharpness = ImageStat.Stat(grey.filter(ImageFilter.FIND_EDGES)).var[0]
    notes = []
    if brightness < 60:
        notes.append("The photo is dark. Retake it in daylight.")
    if brightness > 210:
        notes.append("The photo is overexposed. Avoid direct glare.")
    if sharpness < 100:
        notes.append("The photo may be blurry. Hold steady and focus on the leaf.")
    return notes


def safe_cell(value: str) -> str:
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


st.session_state.setdefault("history", {})

try:
    model, classes, metrics = load_artifacts()
except Exception as exc:
    st.markdown(
        '<div class="editorial-head"><div>'
        '<p class="editorial-kicker">Field Screening</p>'
        '<h1 class="editorial-title">CropLens</h1>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.error(f"The model could not be loaded. Check the files in artifacts/. Details: {exc}")
    st.stop()

acc_label = get_accuracy(metrics)

with st.sidebar:
    st.markdown("### Model notes")
    st.metric("Classes", len(classes))
    st.metric("Test accuracy", acc_label)
    st.caption("MobileNetV2 trained on PlantVillage. Real-world field accuracy is lower.")
    top_k = st.slider("Possibilities to show", 3, 8, 5)
else:
    top_k = 5

st.markdown(
    f'<div class="editorial-head">'
    f'<div>'
    f'<p class="editorial-kicker">Field Screening · {len(classes)} Classes</p>'
    f'<h1 class="editorial-title">CropLens</h1>'
    f'<p class="editorial-sub">Photograph a single leaf in daylight for a likely diagnosis and next steps.</p>'
    f'</div>'
    f'<div class="editorial-meta">'
    f'Model: <strong>MobileNetV2</strong><br>'
    f'Benchmark: <strong>{escape(acc_label)}</strong>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

tab_diagnose, tab_library, tab_history = st.tabs(["Diagnose", "Crop library", "History"])

with tab_diagnose:
    ctrl_left, ctrl_right = st.columns([1.4, 1], gap="medium")
    with ctrl_left:
        source = st.radio("Photo source", ["Upload", "Camera"], horizontal=True)
    with ctrl_right:
        top_k = st.select_slider("Top possibilities", options=[3, 5, 8], value=top_k)

    if source == "Upload":
        file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    else:
        file = st.camera_input("Take a leaf photo", label_visibility="collapsed")

    image = None
    if file is not None:
        try:
            with Image.open(file) as raw_img:
                image = ImageOps.exif_transpose(raw_img).convert("RGB")
        except OSError:
            st.error("This file could not be read. Upload a valid JPG or PNG.")
    else:
        st.caption("Tip: fill the frame with one leaf against a plain background. Open the top-left drawer for model notes.")

    if image is not None:
        results = predict(model, classes, image, top_k)
        best = results[0]
        healthy = "healthy" in best["condition"].lower()
        unsure = best["confidence"] < LOW_CONFIDENCE
        left, right = st.columns([1, 1.2], gap="large")

        with left:
            st.image(image, use_container_width=True)
            for note in photo_warnings(image):
                st.warning(note)

        with right:
            if unsure:
                css, eyebrow, title = "unsure", "Low confidence", "Not sure — retake photo"
            elif healthy:
                css, eyebrow, title = "ok", "Healthy reading", f"{best['crop']} · Healthy"
            else:
                css, eyebrow, title = "sick", "Likely issue", f"{best['crop']} · {best['condition']}"
            st.markdown(
                f'<div class="verdict {css}">'
                f'<div class="verdict-eyebrow">{escape(eyebrow)}</div>'
                f'<h2>{escape(title)}</h2>'
                f'Confidence: <strong>{best["confidence"]:.1%}</strong></div>',
                unsafe_allow_html=True,
            )

            guide = get_guide(best["condition"])
            if guide and not unsure:
                cause, signs, action = guide
                st.markdown(
                    f'<div class="guide-box">'
                    f'<strong>Cause:</strong> {escape(cause)}<br>'
                    f'<strong>What to look for:</strong> {escape(signs)}<br>'
                    f'<strong>Next step:</strong> {escape(action)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.caption("Confirm with an agricultural extension officer before spraying or destroying a crop.")
            elif healthy and not unsure:
                st.markdown('<div class="guide-box">No action needed. Keep checking foliage on your normal schedule.</div>', unsafe_allow_html=True)

            st.markdown("**Top possibilities**")
            for r in results:
                clamped_conf = min(max(float(r["confidence"]), 0.0), 1.0)
                st.progress(clamped_conf, text=f"{r['crop']} — {r['condition']} ({clamped_conf:.1%})")

            filename = getattr(file, "name", None) or "camera_leaf.jpg"
            report = {
                "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "file": filename,
                "low_confidence": unsure,
                "predictions": results,
            }
            pdf_bytes = build_pdf_report(report, guide)
            stem = Path(filename).stem or "leaf_diagnosis"

            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"{stem}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        history_key = getattr(file, "file_id", None) or f"{source}:{filename}:{best['crop']}:{best['condition']}"
        st.session_state.history[history_key] = {
            "File": safe_cell(filename),
            "Crop": best["crop"],
            "Result": "Uncertain" if unsure else best["condition"],
            "Confidence": f"{best['confidence']:.1%}",
        }

with tab_library:
    st.caption("Predictions are limited to these crops and conditions.")
    library: dict[str, list[str]] = {}
    for raw in classes:
        crop, condition = parse_label(raw)
        library.setdefault(crop, []).append(condition)
    crop = st.selectbox("Crop", sorted(library))
    for condition in library[crop]:
        with st.expander(condition):
            guide = get_guide(condition)
            if guide:
                st.markdown(f"**Cause:** {guide[0]}\n\n**Signs:** {guide[1]}\n\n**Management:** {guide[2]}")
            else:
                st.write("Healthy leaf." if "healthy" in condition.lower() else "No guidance available yet.")

with tab_history:
    rows = list(st.session_state.history.values())[::-1]
    if not rows:
        st.caption("No scans in this session yet.")
    else:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        fieldnames = ["File", "Crop", "Result", "Confidence"]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        st.download_button("Download history (CSV)", buffer.getvalue(), "croplens_history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history = {}
            st.rerun()
