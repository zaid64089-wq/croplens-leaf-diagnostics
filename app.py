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
    page_title="CropLens",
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
    "cedar apple rust": ("Fungus", "Orange-yellow leaf spots.", "Remove nearby juniper or cedar galls where practical and use resistant varieties."),
    "common rust": ("Fungus", "Small reddish-brown pustules on both leaf sides.", "Plant resistant hybrids and scout early."),
    "northern leaf blight": ("Fungus", "Long cigar-shaped grey-tan lesions.", "Rotate crops, manage residue, and use resistant hybrids."),
    "gray leaf spot": ("Fungus", "Narrow rectangular lesions between veins.", "Rotate crops and improve airflow and residue management."),
    "black rot": ("Fungus", "Dark-edged spots; fruit may rot and shrivel.", "Prune infected wood and remove mummified fruit."),
    "scab": ("Fungus", "Olive to black velvety spots.", "Clear fallen leaves and prune for airflow."),
    "esca": ("Fungal trunk disease", "Striped discoloration between veins.", "Mark affected vines, prune in dry weather, and remove dead wood."),
    "isariopsis": ("Fungus", "Irregular brown blotches.", "Remove infected leaves and keep the canopy open."),
    "haunglongbing": ("Bacterium spread by psyllids", "Blotchy, uneven yellowing.", "Get it confirmed by plant health authorities and control psyllids."),
    "bacterial spot": ("Bacterium", "Small dark water-soaked spots.", "Use clean seed, avoid overhead watering, and avoid handling wet plants."),
    "early blight": ("Fungus", "Brown spots with target-like rings, older leaves first.", "Remove the spotted lower leaves and keep water off the foliage. Ask your local agriculture officer before spraying."),
    "late blight": ("Water mould", "Large dark wet-looking patches that spread fast.", "Isolate or destroy infected plants urgently and contact an agriculture officer."),
    "leaf mold": ("Fungus", "Yellow patches above, olive mould below.", "Lower humidity and space plants well."),
    "septoria": ("Fungus", "Many small spots with grey centres.", "Remove lower infected leaves and water at soil level."),
    "spider mites": ("Mite pest", "Fine speckling and webbing.", "Check leaf undersides, rinse off mites, and protect natural predators."),
    "target spot": ("Fungus", "Brown lesions with concentric rings.", "Improve airflow and remove crop debris."),
    "curl": ("Virus spread by whiteflies", "Upward curling, yellow leaf edges.", "Control whiteflies and remove infected plants."),
    "mosaic": ("Virus", "Mottled light and dark green leaves.", "Remove infected plants and disinfect hands and tools."),
    "powdery mildew": ("Fungus", "White powdery coating.", "Increase sunlight and airflow; avoid excess nitrogen."),
    "leaf scorch": ("Fungus", "Purple-brown spots that merge and dry leaves.", "Remove old leaves and avoid wetting foliage."),
}

SAMPLE_CHECKS = [
    ("tomato_leaf_04.jpg", "Early blight"),
    ("potato_02.jpg", "Healthy"),
    ("apple_11.jpg", "Apple scab"),
]

st.markdown("""
<style>
:root {
    --bar: #123c26;
    --rail: #e7efe9;
    --canvas: #f8faf8;
    --drop: #dce9df;
    --ink: #17231c;
    --muted: #4e5e54;
    --line: #d3ddd6;
    --accent: #1d633b;
    --accent-hover: #154b2c;
    --rust: #b45309;
    --row-hi: #faebd2;
}

*, *::before, *::after {
    box-sizing: border-box;
}

html, body, [data-testid="stAppViewContainer"], .main {
    background: var(--canvas) !important;
    color: var(--ink);
    overflow-x: hidden !important;
    max-width: 100vw !important;
    -webkit-text-size-adjust: 100%;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding-top: clamp(0.6rem, 1.5vw, 1rem) !important;
    padding-bottom: 1.75rem !important;
    padding-left: clamp(0.6rem, 2vw, 1.4rem) !important;
    padding-right: clamp(0.6rem, 2vw, 1.4rem) !important;
    max-width: min(1240px, 100vw) !important;
    width: 100% !important;
}

[data-testid="column"], [data-testid="stHorizontalBlock"] > div {
    min-width: 0 !important;
}

.topbar {
    background: var(--bar);
    color: #ffffff;
    padding: 12px 18px;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    width: 100%;
}
.topbar-brand {
    font-size: clamp(1.05rem, 2vw, 1.25rem);
    font-weight: 700;
    color: #ffffff;
}
.topbar-meta {
    font-size: clamp(0.78rem, 1.3vw, 0.88rem);
    color: #cfe0d5;
    white-space: nowrap;
}

.rail-heading {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ink);
    margin: 2px 0 8px 0;
}
.rail-note {
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.42;
    margin: 8px 0 14px 0;
}
.rail-sub {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ink);
    margin: 10px 0 6px 0;
}

.check-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    table-layout: fixed;
}
.check-table td {
    padding: 7px 2px;
    border-bottom: 1px solid var(--line);
    color: var(--ink);
    vertical-align: top;
    overflow-wrap: anywhere;
}
.check-table td:last-child {
    text-align: right;
    color: var(--muted);
    width: 42%;
    padding-left: 8px;
}

.drop-placeholder {
    background: var(--drop);
    min-height: clamp(230px, 44vh, 410px);
    width: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 24px;
    color: var(--muted);
    font-size: clamp(0.95rem, 1.5vw, 1.05rem);
    border-radius: 6px;
}

[data-testid="stImage"] img {
    max-height: clamp(195px, 34vh, 310px) !important;
    width: 100% !important;
    object-fit: contain !important;
    background: var(--drop);
    border-radius: 6px;
}

.verdict-title {
    font-size: clamp(1.25rem, 2.1vw, 1.62rem);
    font-weight: 700;
    color: var(--rust);
    margin: 0 0 6px 0;
    line-height: 1.18;
    overflow-wrap: anywhere;
}
.verdict-title.ok { color: var(--accent); }
.verdict-title.unsure { color: var(--muted); }

.todo-label {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--accent);
    margin: 0 0 3px 0;
}
.todo-text {
    font-size: 0.93rem;
    color: var(--ink);
    line-height: 1.45;
    margin: 0 0 10px 0;
    overflow-wrap: anywhere;
}

.conf-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.91rem;
    margin-top: 0;
    margin-bottom: 8px;
    table-layout: fixed;
}
.conf-table th {
    background: var(--bar);
    color: #ffffff;
    text-align: left;
    padding: 9px 12px;
    font-weight: 600;
}
.conf-table th:last-child, .conf-table td:last-child {
    text-align: right;
    width: 28%;
}
.conf-table td {
    padding: 9px 12px;
    border-bottom: 1px solid #e5ece7;
    color: var(--ink);
    overflow-wrap: anywhere;
}
.conf-table tr.top-row td {
    background: var(--row-hi);
    font-weight: 700;
    color: var(--rust);
}
.conf-table tr.top-row.ok td {
    color: var(--accent);
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--accent) !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 9px 12px !important;
    width: 100% !important;
    min-height: 44px !important;
}
[data-testid="stFileUploaderDropzone"] > div {
    width: 100% !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 6px !important;
    flex-wrap: wrap !important;
}
[data-testid="stFileUploaderDropzone"] small {
    display: none !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: transparent !important;
    border: none !important;
    font-weight: 600 !important;
    padding: 0 4px !important;
}

.stDownloadButton > button, .stButton > button {
    background: var(--accent) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    width: 100% !important;
}
.stDownloadButton > button:hover, .stButton > button:hover {
    background: var(--accent-hover) !important;
}

@media (max-width: 860px) {
    .topbar {
        flex-wrap: wrap;
        gap: 6px;
    }
    .topbar-meta {
        white-space: normal;
        font-size: 0.78rem;
    }
    .drop-placeholder {
        min-height: 190px;
    }
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.65rem !important;
    }
    [data-testid="stHorizontalBlock"] > div {
        width: 100% !important;
        flex: 1 1 100% !important;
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


def _wrap_pdf_lines(text: str, width: int = 68) -> list[str]:
    return textwrap.wrap(text, width=width) or [""]


def build_pdf_report(report: dict, guide) -> bytes:
    predictions = report.get("predictions") or []
    best = predictions[0] if predictions else {"crop": "Unknown", "condition": "Unknown", "confidence": 0.0}
    low_conf = bool(report.get("low_confidence", False))
    verdict_label = "Uncertain - Retake Photo" if low_conf else f"{best['crop']} - {best['condition']}"
    confidence_pct = float(best.get("confidence", 0.0)) * 100.0

    ops: list[str] = []

    # Banner
    ops.append("0.07 0.24 0.15 rg")
    ops.append("40 714 532 52 re f")
    ops.append("1 1 1 rg")
    ops.append(f"BT /F2 16 Tf 56 742 Td ({_pdf_escape('CropLens - Leaf Diagnostic Report')}) Tj ET")
    ops.append(f"BT /F1 9.5 Tf 56 725 Td ({_pdf_escape('PlantVillage MobileNetV2 Screening Summary')}) Tj ET")

    # Metadata box
    ops.append("0.91 0.94 0.92 rg")
    ops.append("40 644 532 56 re f")
    ops.append("0.78 0.84 0.80 RG 0.8 w")
    ops.append("40 644 532 56 re S")

    meta_rows = [
        ("Generated (UTC):", str(report.get("time_utc", ""))),
        ("Source file:", str(report.get("file", ""))),
        ("Top confidence:", f"{confidence_pct:.2f}%"),
    ]
    ops.append("0.09 0.14 0.11 rg")
    row_y = 684
    for label, val in meta_rows:
        trimmed = val if len(val) <= 68 else "..." + val[-65:]
        ops.append(f"BT /F2 9.5 Tf 54 {row_y} Td ({_pdf_escape(label)}) Tj ET")
        ops.append(f"BT /F1 9.5 Tf 165 {row_y} Td ({_pdf_escape(trimmed)}) Tj ET")
        row_y -= 16

    # Verdict callout
    if low_conf:
        fill_rgb, border_rgb = "0.94 0.95 0.94 rg", "0.45 0.49 0.46 RG"
    elif "healthy" in str(best.get("condition", "")).lower():
        fill_rgb, border_rgb = "0.91 0.96 0.92 rg", "0.11 0.39 0.23 RG"
    else:
        fill_rgb, border_rgb = "0.98 0.92 0.82 rg", "0.70 0.33 0.04 RG"

    ops.append(fill_rgb)
    ops.append("40 582 532 48 re f")
    ops.append(border_rgb)
    ops.append("1.4 w")
    ops.append("40 582 532 48 re S")
    ops.append("0.09 0.14 0.11 rg")
    ops.append(f"BT /F2 9 Tf 54 614 Td ({_pdf_escape('PRIMARY VERDICT')}) Tj ET")
    wrapped_verdict = _wrap_pdf_lines(verdict_label, width=64)
    ops.append(f"BT /F2 13 Tf 54 594 Td ({_pdf_escape(wrapped_verdict[0])}) Tj ET")

    # Possible conditions table
    y = 554
    ops.append("0.07 0.24 0.15 rg")
    ops.append(f"BT /F2 12 Tf 40 {y} Td ({_pdf_escape('Possible Conditions')}) Tj ET")
    y -= 10
    ops.append("0.78 0.84 0.80 RG 0.8 w")
    ops.append(f"40 {y} 572 {y} m 572 {y} l S")
    y -= 18

    ops.append("0.31 0.37 0.33 rg")
    ops.append(f"BT /F2 9.5 Tf 48 {y} Td ({_pdf_escape('#')}) Tj ET")
    ops.append(f"BT /F2 9.5 Tf 74 {y} Td ({_pdf_escape('Crop')}) Tj ET")
    ops.append(f"BT /F2 9.5 Tf 205 {y} Td ({_pdf_escape('Condition')}) Tj ET")
    ops.append(f"BT /F2 9.5 Tf 490 {y} Td ({_pdf_escape('Confidence')}) Tj ET")
    y -= 8
    ops.append(f"40 {y} m 572 {y} l S")
    y -= 16

    for idx, item in enumerate(predictions, start=1):
        if idx == 1:
            ops.append("0.98 0.92 0.82 rg")
            ops.append(f"40 {y - 4} 532 18 re f")
        elif idx % 2 == 0:
            ops.append("0.96 0.98 0.97 rg")
            ops.append(f"40 {y - 4} 532 18 re f")
        pct = min(max(float(item.get("confidence", 0.0)), 0.0), 1.0) * 100.0
        crop_txt = str(item.get("crop", ""))[:22]
        cond_txt = str(item.get("condition", ""))[:44]
        ops.append("0.09 0.14 0.11 rg")
        ops.append(f"BT /F1 9.5 Tf 48 {y} Td ({_pdf_escape(str(idx))}) Tj ET")
        ops.append(f"BT /F1 9.5 Tf 74 {y} Td ({_pdf_escape(crop_txt)}) Tj ET")
        ops.append(f"BT /F1 9.5 Tf 205 {y} Td ({_pdf_escape(cond_txt)}) Tj ET")
        ops.append(f"BT /F2 9.5 Tf 490 {y} Td ({_pdf_escape(f'{pct:.1f}%')}) Tj ET")
        y -= 20

    # What to Do section with proper multi-line cursor tracking
    y -= 16
    ops.append("0.07 0.24 0.15 rg")
    ops.append(f"BT /F2 12 Tf 40 {y} Td ({_pdf_escape('What to Do')}) Tj ET")
    y -= 10
    ops.append("0.78 0.84 0.80 RG 0.8 w")
    ops.append(f"40 {y} 572 {y} m 572 {y} l S")
    y -= 22

    guidance_lines: list[tuple[str, str]] = []
    if low_conf:
        guidance_lines.append(("Retake:", "Confidence is below 70%. Shoot one centered leaf in daylight."))
    elif guide:
        cause, signs, action = guide
        guidance_lines.extend([
            ("What to do:", action),
            ("Cause:", cause),
            ("Look for:", signs),
        ])
    elif "healthy" in str(best.get("condition", "")).lower():
        guidance_lines.append(("What to do:", "No action needed. Keep checking your plants regularly."))
    else:
        guidance_lines.append(("What to do:", "Confirm with a local agriculture officer before spraying."))

    for label, text in guidance_lines:
        wrapped = _wrap_pdf_lines(text, width=64)
        ops.append("0.09 0.14 0.11 rg")
        ops.append(f"BT /F2 10 Tf 48 {y} Td ({_pdf_escape(label)}) Tj ET")
        for line_idx, line in enumerate(wrapped):
            line_y = y - (line_idx * 14)
            x_pos = 135 if line_idx == 0 else 135
            ops.append(f"BT /F1 10 Tf {x_pos} {line_y} Td ({_pdf_escape(line)}) Tj ET")
        y -= (len(wrapped) * 14) + 10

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


def predict(model, classes, img, top_k=5):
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
    st.error(f"The model could not be loaded. Check artifacts/. Details: {exc}")
    st.stop()

acc_label = get_accuracy(metrics)

# Top bar
bar_left, bar_right = st.columns([7.5, 1.4], gap="small")
with bar_left:
    st.markdown(
        '<div class="topbar"><span class="topbar-brand">CropLens</span>'
        f'<span class="topbar-meta">{len(classes)} classes · {escape(acc_label)}</span></div>',
        unsafe_allow_html=True,
    )
with bar_right:
    with st.popover("Help", use_container_width=True):
        st.markdown("**How to use CropLens**")
        st.write("Upload one leaf in daylight against a plain background.")
        st.caption(f"Model: MobileNetV2 ({len(classes)} classes, {acc_label} test accuracy).")
        library: dict[str, list[str]] = {}
        for raw in classes:
            c, cond = parse_label(raw)
            library.setdefault(c, []).append(cond)
        picked_crop = st.selectbox("Supported crops", sorted(library), key="help_crop")
        st.caption(", ".join(library[picked_crop]))

# Main workspace: Left rail + Right canvas
rail, main = st.columns([1, 2.65], gap="medium")

with rail:
    st.markdown('<div class="rail-heading">Add a leaf photo</div>', unsafe_allow_html=True)
    file = st.file_uploader("Choose file", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    st.markdown(
        '<div class="rail-note">One leaf, in daylight, filling most of the picture. JPG or PNG.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="rail-sub">Earlier checks</div>', unsafe_allow_html=True)
    rows = list(st.session_state.history.values())[::-1]
    if rows:
        html_rows = "".join(
            f"<tr><td>{escape(r['File'])}</td><td>{escape(r['Result'])}</td></tr>"
            for r in rows[:6]
        )
        st.markdown(f'<table class="check-table">{html_rows}</table>', unsafe_allow_html=True)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["File", "Crop", "Result", "Confidence"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        st.download_button("Export CSV", buf.getvalue(), "croplens_history.csv", "text/csv", use_container_width=True)
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = {}
            st.rerun()
    else:
        sample_rows = "".join(
            f"<tr><td>{escape(f)}</td><td>{escape(cond)}</td></tr>"
            for f, cond in SAMPLE_CHECKS
        )
        st.markdown(f'<table class="check-table">{sample_rows}</table>', unsafe_allow_html=True)

with main:
    image = None
    filename = "leaf_photo.jpg"
    if file is not None:
        filename = getattr(file, "name", None) or "leaf_photo.jpg"
        try:
            with Image.open(io.BytesIO(file.getvalue())) as raw_img:
                image = ImageOps.exif_transpose(raw_img).convert("RGB")
        except Exception:
            st.error("This file could not be read. Upload a valid JPG or PNG.")

    if image is None:
        st.markdown(
            '<div class="drop-placeholder">Drop a real leaf photo here</div>',
            unsafe_allow_html=True,
        )
    else:
        results = predict(model, classes, image, top_k=5)
        best = results[0]
        healthy = "healthy" in best["condition"].lower()
        unsure = best["confidence"] < LOW_CONFIDENCE

        # Top row: Leaf preview on left, Possible conditions table on right (aligned at top)
        top_img, top_tbl = st.columns([1.05, 1.15], gap="large")

        with top_img:
            st.image(image, use_container_width=True)
            for note in photo_warnings(image):
                st.warning(note)

        with top_tbl:
            tr_html = []
            for idx, r in enumerate(results[:3]):
                row_cls = ""
                if idx == 0:
                    row_cls = ' class="top-row ok"' if healthy and not unsure else ' class="top-row"'
                label_txt = r["condition"].capitalize() if idx == 0 else r["condition"]
                pct_txt = f"{min(max(r['confidence'], 0.0), 1.0) * 100:.0f}%"
                tr_html.append(
                    f"<tr{row_cls}><td>{escape(label_txt)}</td><td>{escape(pct_txt)}</td></tr>"
                )
            st.markdown(
                '<table class="conf-table">'
                '<thead><tr><th>Possible condition</th><th>Confidence</th></tr></thead>'
                f'<tbody>{"".join(tr_html)}</tbody></table>',
                unsafe_allow_html=True,
            )

        # Bottom row: Verdict + What to do on left, Download PDF button on right
        bot_info, bot_dl = st.columns([1.45, 0.85], gap="large")

        with bot_info:
            if unsure:
                heading, cls_css = "Not sure — retake photo", "unsure"
                action_text = "Retake the picture in even daylight with one centered leaf."
            elif healthy:
                heading, cls_css = f"{best['crop']} healthy", "ok"
                action_text = "No action needed. Keep checking your plants regularly."
            else:
                heading, cls_css = f"{best['crop']} {best['condition'].lower()}", ""
                guide = get_guide(best["condition"])
                action_text = guide[2] if guide else "Confirm with a local agriculture officer before spraying."

            st.markdown(f'<div class="verdict-title {cls_css}">{escape(heading)}</div>', unsafe_allow_html=True)
            st.markdown('<div class="todo-label">What to do</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="todo-text">{escape(action_text)}</div>', unsafe_allow_html=True)

        with bot_dl:
            report = {
                "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "file": filename,
                "low_confidence": unsure,
                "predictions": results,
            }
            pdf_bytes = build_pdf_report(report, get_guide(best["condition"]))
            stem = Path(filename).stem or "leaf_diagnosis"
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"{stem}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        history_key = getattr(file, "file_id", None) or f"{filename}:{best['crop']}:{best['condition']}"
        st.session_state.history[history_key] = {
            "File": safe_cell(filename),
            "Crop": best["crop"],
            "Result": "Uncertain" if unsure else best["condition"],
            "Confidence": f"{best['confidence']:.1%}",
        }
