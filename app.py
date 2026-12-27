import csv
import io
import json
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
    initial_sidebar_state="auto",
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
html, body, [data-testid="stAppViewContainer"] {
    overflow-x: hidden;
    -webkit-text-size-adjust: 100%;
}
.block-container {
    padding-top: clamp(2.2rem, 5vw, 4rem);
    padding-bottom: 2.5rem;
    padding-left: clamp(0.9rem, 3vw, 2.5rem);
    padding-right: clamp(0.9rem, 3vw, 2.5rem);
    max-width: 1120px;
    width: 100%;
}
[data-testid="column"], [data-testid="stHorizontalBlock"] > div {
    min-width: 0;
}
.masthead {
    background: #143d2b;
    color: #fff;
    border-radius: 14px;
    padding: clamp(18px, 3.5vw, 32px);
    margin-bottom: 14px;
}
.masthead h1 {
    color: #fff;
    font-size: clamp(1.35rem, 3vw, 2rem);
    line-height: 1.2;
    margin: 0;
    padding: 0;
    overflow-wrap: anywhere;
}
.masthead p {
    color: #d5e8da;
    font-size: clamp(0.9rem, 1.6vw, 1.05rem);
    margin: 8px 0 0;
}
.verdict {
    border-radius: 12px;
    padding: clamp(14px, 2.5vw, 22px);
    border: 2px solid;
    margin-bottom: 12px;
    color: #17231c;
    overflow-wrap: anywhere;
}
.verdict.ok { background: #eaf6ec; border-color: #2e7d46; }
.verdict.sick { background: #fff4df; border-color: #b7791f; }
.verdict.unsure { background: #f0f1f2; border-color: #6b7280; }
.verdict h2 {
    color: #17231c;
    font-size: clamp(1.15rem, 2.4vw, 1.6rem);
    line-height: 1.25;
    margin: 0 0 6px;
    padding: 0;
}
@media (max-width: 768px) {
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.75rem !important;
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


def build_pdf_report(report: dict, guide) -> bytes:
    best = report["predictions"][0]
    status = "Uncertain (retake photo)" if report["low_confidence"] else best["condition"]

    lines = [
        "CropLens - Leaf Diagnostic Report",
        f"Generated (UTC): {report['time_utc']}",
        f"Source file: {report['file']}",
        f"Primary verdict: {best['crop']} - {status}",
        f"Top confidence: {best['confidence']:.2%}",
        "",
        "Top Possibilities:",
    ]
    for idx, item in enumerate(report["predictions"], start=1):
        lines.append(f"  {idx}. {item['crop']} | {item['condition']} | {item['confidence']:.2%}")

    if guide and not report["low_confidence"]:
        cause, signs, action = guide
        lines.extend([
            "",
            "Agronomic Guidance:",
            f"  Cause: {cause}",
            f"  What to look for: {signs}",
            f"  Next step: {action}",
            "  Note: Confirm with an agricultural extension officer before spraying.",
        ])

    stream_parts = ["BT", "/F1 11 Tf", "50 755 Td", "16 TL"]
    for i, line in enumerate(lines):
        if i == 0:
            stream_parts.append("/F1 16 Tf")
            stream_parts.append(f"({_pdf_escape(line)}) Tj")
            stream_parts.append("/F1 11 Tf")
        else:
            stream_parts.append(f"T* ({_pdf_escape(line)}) Tj")
    stream_parts.append("ET")
    stream_bytes = "\n".join(stream_parts).encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream\nendobj\n",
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

    state = {k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}

    model = models.mobilenet_v2(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(state)
    model.eval()
    return model, [str(c) for c in classes], metrics


def predict(model, classes, img, top_k):
    with torch.no_grad():
        probs = torch.softmax(model(TF(img).unsqueeze(0)), dim=1)[0]
    values, indices = torch.topk(probs, min(top_k, len(classes)))
    results = []
    for p, i in zip(values.tolist(), indices.tolist()):
        crop, condition = parse_label(classes[i])
        results.append({"crop": crop, "condition": condition, "confidence": p})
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

st.markdown(
    '<div class="masthead"><h1>🌿 CropLens</h1>'
    "<p>Photograph a leaf, get a likely diagnosis and your next steps.</p></div>",
    unsafe_allow_html=True,
)

try:
    model, classes, metrics = load_artifacts()
except Exception as exc:
    st.error(f"The model could not be loaded. Check the files in artifacts/. Details: {exc}")
    st.stop()

with st.sidebar:
    st.header("About the model")
    st.metric("Classes", len(classes))
    st.metric("Reported test accuracy", get_accuracy(metrics))
    st.caption("MobileNetV2, trained on PlantVillage. Accuracy on real field photos is usually lower.")
    top_k = st.slider("Possibilities to show", 3, 8, 5)

tab_diagnose, tab_library, tab_history = st.tabs(["Diagnose", "Crop library", "History"])

with tab_diagnose:
    source = st.radio("Photo source", ["Upload", "Camera"], horizontal=True)
    if source == "Upload":
        file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a leaf photo")

    image = None
    if file:
        try:
            image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        except OSError:
            st.error("This file could not be read. Upload a valid JPG or PNG.")
    else:
        st.info("Use one leaf, fill the frame, shoot in daylight against a plain background.")

    if image:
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
                css, title = "unsure", "Not sure. Please retake the photo"
            elif healthy:
                css, title = "ok", f"{best['crop']}: looks healthy"
            else:
                css, title = "sick", f"{best['crop']}: {best['condition']}"
            st.markdown(
                f'<div class="verdict {css}"><h2>{escape(title)}</h2>'
                f"Model confidence: <b>{best['confidence']:.1%}</b></div>",
                unsafe_allow_html=True,
            )

            guide = get_guide(best["condition"])
            if guide and not unsure:
                cause, signs, action = guide
                st.markdown(f"**Cause:** {cause}\n\n**Check for:** {signs}\n\n**Next step:** {action}")
                st.caption("Confirm with an agricultural extension officer before spraying or destroying a crop.")
            elif healthy and not unsure:
                st.markdown("No action needed. Keep checking your plants regularly.")

            st.subheader("Possibilities")
            for r in results:
                st.progress(r["confidence"], text=f"{r['crop']}, {r['condition']} ({r['confidence']:.1%})")

            report = {
                "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "file": file.name,
                "low_confidence": unsure,
                "predictions": results,
            }
            pdf_bytes = build_pdf_report(report, guide)
            stem = Path(file.name).stem

            dl_left, dl_right = st.columns(2)
            with dl_left:
                st.download_button(
                    "Download PDF report",
                    data=pdf_bytes,
                    file_name=f"{stem}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with dl_right:
                st.download_button(
                    "Download JSON",
                    data=json.dumps(report, indent=2),
                    file_name=f"{stem}_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

        history_key = getattr(file, "file_id", None) or f"{source}:{file.name}:{best['crop']}:{best['condition']}"
        st.session_state.history[history_key] = {
            "File": safe_cell(file.name),
            "Crop": best["crop"],
            "Result": "Uncertain" if unsure else best["condition"],
            "Confidence": f"{best['confidence']:.1%}",
        }

with tab_library:
    st.write("The model only recognises these crops and conditions. Other plants will get a wrong answer.")
    library = {}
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
        st.info("Diagnose a leaf and it will appear here.")
    else:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        st.download_button("Download history (CSV)", buffer.getvalue(), "croplens_history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history = {}
            st.rerun()
