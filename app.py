import json
from pathlib import Path
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="Crop Disease Prediction", layout="centered")
st.title("Crop Disease Prediction")
st.caption("Upload a leaf image (.jpg, .jpeg, .png) — text input is not supported for image classification.")

MODEL_PATH = Path("artifacts/model.pt")
METRICS_PATH = Path("artifacts/metrics.json")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None, "artifacts/model.pt not found."
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    classes = ckpt.get("classes")
    if not classes and METRICS_PATH.exists():
        classes = json.loads(METRICS_PATH.read_text(encoding="utf-8")).get("classes")
    if not classes:
        return None, None, "No class labels found in model.pt or metrics.json."
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes, None

model, classes, err = load_model()
if err:
    st.error(err)
    st.stop()

st.success(f"Loaded {len(classes)} classes.")

if METRICS_PATH.exists():
    with st.expander("Saved Training Metrics"):
        st.json(json.loads(METRICS_PATH.read_text(encoding="utf-8")))

uploaded = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded leaf", use_container_width=True)

    x = TF(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top_probs, top_idxs = torch.topk(probs, k=min(3, len(classes)))
    best_conf = float(top_probs[0])
    best_label = classes[int(top_idxs[0])]

    if best_conf < 0.55:
        st.warning(f"Uncertain prediction ({best_conf:.1%}). Closest match: **{best_label}**")
    else:
        st.success(f"Prediction: **{best_label}** ({best_conf:.1%})")

    st.subheader("Top Predictions")
    for p, idx in zip(top_probs, top_idxs):
        st.write(f"- {classes[int(idx)]}: {float(p):.1%}")
