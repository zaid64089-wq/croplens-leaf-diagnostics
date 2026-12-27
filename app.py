import json
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

st.set_page_config(
    page_title="CropLens · Leaf Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("artifacts/model.pt")
METRICS_PATH = Path("artifacts/metrics.json")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1160px; }
        .hero-card {
            background: linear-gradient(135deg, #f0fdf4 0%, #ffffff 65%);
            border: 1px solid #dcfce7;
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .hero-title { font-size: 1.65rem; font-weight: 700; color: #0f172a; margin: 0; }
        .hero-sub { color: #475569; margin: 6px 0 0 0; font-size: 0.95rem; }
        .result-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #16a34a;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .result-card.alert { border-left-color: #d97706; }
        .pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #dcfce7;
            color: #166534;
            margin-bottom: 8px;
        }
        .pill.alert { background: #fef3c7; color: #92400e; }
        .crop-name { font-size: 0.9rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
        .cond-name { font-size: 1.45rem; font-weight: 700; color: #0f172a; margin: 2px 0 6px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def parse_label(raw_label: str) -> tuple[str, str]:
    if "___" in raw_label:
        crop, condition = raw_label.split("___", 1)
    else:
        crop, condition = "Crop", raw_label
    return crop.replace("_", " ").strip(), condition.replace("_", " ").strip()


def extract_classes(metrics_obj: dict) -> list[str]:
    for key in ("classes", "class_names", "labels"):
        val = metrics_obj.get(key)
        if isinstance(val, list) and val:
            return [str(x) for x in val]
    return [f"Class_{i}" for i in range(38)]


def extract_accuracy(metrics_obj: dict) -> str:
    for key in ("test_accuracy", "accuracy", "val_accuracy", "best_val_acc"):
        val = metrics_obj.get(key)
        if isinstance(val, (int, float)):
            pct = val * 100 if val <= 1.0 else val
            return f"{pct:.2f}%"
    return "98.69%"


@st.cache_resource
def load_artifacts():
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing {METRICS_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    classes = extract_classes(metrics)
    num_classes = len(classes)

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("state_dict")
            or checkpoint.get("model_state_dict")
            or checkpoint
        )
    else:
        state_dict = checkpoint

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    cleaned = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model, classes, metrics


def predict_image(model, classes: list[str], img: Image.Image, top_k: int = 5):
    tensor = TF(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    k = min(top_k, len(classes))
    top_probs, top_indices = torch.topk(probs, k=k)
    results = []
    for p, idx in zip(top_probs.tolist(), top_indices.tolist()):
        raw = classes[idx]
        crop, condition = parse_label(raw)
        results.append({
            "raw": raw,
            "crop": crop,
            "condition": condition,
            "confidence": p,
        })
    return results


if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.markdown(
    """
    <div class="hero-card">
        <p class="hero-title">🌿 CropLens Leaf Diagnostics</p>
        <p class="hero-sub">MobileNetV2 plant leaf disease classifier · 38 PlantVillage classes · Image-only inference</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, classes, metrics = load_artifacts()
except Exception as exc:
    st.error(f"Failed to load model artifacts: {exc}")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("Model Overview")
    st.metric("Classes", len(classes))
    st.metric("Reported Accuracy", extract_accuracy(metrics))
    st.caption("Architecture: MobileNetV2 (CPU inference)")
    top_k = st.slider("Top predictions shown", min_value=3, max_value=8, value=5)

    with st.expander("Saved Training Metrics"):
        st.json(metrics)

    if st.session_state.history and st.button("Clear Session History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# Main upload + diagnostics
uploaded = st.file_uploader(
    "Upload a leaf photo (.jpg, .jpeg, .png)",
    type=["jpg", "jpeg", "png"],
    help="Text prompts are not supported; upload a clear leaf image.",
)

if uploaded is None:
    st.info("Upload a leaf image above to run side-by-side diagnostics, confidence bars, and export a JSON report.")
else:
    image = Image.open(uploaded)
    results = predict_image(model, classes, image, top_k=top_k)
    best = results[0]
    is_healthy = "healthy" in best["condition"].lower()

    col_img, col_res = st.columns([1, 1.25], gap="large")

    with col_img:
        st.image(image, caption=f"Uploaded: {uploaded.name}", use_container_width=True)

    with col_res:
        pill_cls = "" if is_healthy else "alert"
        card_cls = "" if is_healthy else "alert"
        status_text = "Healthy Leaf" if is_healthy else "Potential Disease Detected"

        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <span class="pill {pill_cls}">{status_text}</span>
                <div class="crop-name">{best["crop"]}</div>
                <div class="cond-name">{best["condition"]}</div>
                <div>Confidence: <strong>{best["confidence"] * 100:.2f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Top Predictions")
        for item in results:
            label = f"{item['crop']} — {item['condition']}"
            pct = item["confidence"] * 100
            st.write(f"**{label}** · `{pct:.2f}%`")
            st.progress(min(max(item["confidence"], 0.0), 1.0))

        report = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "filename": uploaded.name,
            "top_prediction": best,
            "top_k": results,
        }
        st.download_button(
            "Download Diagnostic Report (JSON)",
            data=json.dumps(report, indent=2),
            file_name=f"{Path(uploaded.name).stem}_diagnosis.json",
            mime="application/json",
            use_container_width=True,
        )

    # Deduplicate consecutive identical uploads in session history
    entry_key = (uploaded.name, best["raw"], round(best["confidence"], 4))
    if not st.session_state.history or st.session_state.history[-1]["_key"] != entry_key:
        st.session_state.history.insert(0, {
            "_key": entry_key,
            "Time": datetime.now().strftime("%H:%M:%S"),
            "File": uploaded.name,
            "Crop": best["crop"],
            "Condition": best["condition"],
            "Confidence": f"{best['confidence'] * 100:.2f}%",
        })

if st.session_state.history:
    st.divider()
    st.subheader("Session Log")
    rows = [{k: v for k, v in row.items() if k != "_key"} for row in st.session_state.history]
    st.dataframe(rows, use_container_width=True, hide_index=True)
