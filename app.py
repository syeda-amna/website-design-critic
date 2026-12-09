"""
Website Design Critic - Streamlit app
-------------------------------------
Screenshot -> ViT model (fine-tuned in Colab) -> score 1-9 -> class low / medium / high
           -> 8 image measurements -> critique points + strengths + problem-area picture

Run locally:  streamlit run app.py
"""

import io
import json
import os

import numpy as np
import streamlit as st
import torch
import torchvision.transforms as T
from PIL import Image
from transformers import ViTConfig, ViTForImageClassification

from design_rules import critique, measure, problem_overlay

# =====================================================================
# SETTINGS
# =====================================================================
# Your Hugging Face model repo (see README). Example: "umarkhayyam/website-design-critic"
HF_REPO_ID = "SyedAmnaBibi/website-design-critic"
MODEL_FILE = "website_critic_model.pth"          # saved by section 7 of the notebook
REFERENCE_FILE = "critique_reference.json"       # saved by section 10.2 of the notebook

CLASSES = ["low", "medium", "high"]
# The base model google/vit-base-patch16-224-in21k normalises images with mean 0.5 and std 0.5
IMAGE_MEAN, IMAGE_STD = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

device = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================================================
# LOADING (cached, so it only happens once)
# =====================================================================
def find_file(name):
    """Use the file next to app.py if it exists, otherwise download it from Hugging Face."""
    if os.path.exists(name):
        return name
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO_ID, filename=name)


@st.cache_resource(show_spinner="Loading the AI model (first time takes about a minute)...")
def load_model():
    ckpt = torch.load(find_file(MODEL_FILE), map_location="cpu", weights_only=False)
    # Same network as in Colab: ViT-Base, patch 16, 224x224, one output (regression)
    cfg = ViTConfig(num_labels=1, problem_type="regression")
    model = ViTForImageClassification(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


@st.cache_data
def load_reference():
    with open(find_file(REFERENCE_FILE)) as f:
        return json.load(f)


eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGE_MEAN, IMAGE_STD)])


def rate_image(model, ckpt, img):
    """Same as rate_image() in the notebook: returns score 1-9 and class."""
    img = img.convert("RGB")
    w, h = img.size
    if h > w * 0.75:                                   # keep only the top screen of tall screenshots
        img = img.crop((0, 0, w, int(w * 0.75)))
    with torch.no_grad():
        z = model(pixel_values=eval_tf(img).unsqueeze(0).to(device)).logits.squeeze().float().item()
    score = float(np.clip(z * ckpt["SD"] + ckpt["MU"], 1.0, 9.0))   # z-score back to the 1-9 scale
    cls = 0 if score < ckpt["Q1"] else (1 if score < ckpt["Q2"] else 2)
    return score, CLASSES[cls]


# =====================================================================
# PAGE
# =====================================================================
st.set_page_config(page_title="Website Design Critic", page_icon="🎨", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.sub {color:#6b7280; font-size:1.05rem; margin-top:-.6rem;}
.card {border:1px solid #e5e7eb; border-radius:14px; padding:1.2rem 1.4rem; background:#fff;}
.score {font-size:3.6rem; font-weight:800; line-height:1;}
.badge {display:inline-block; padding:.3rem .9rem; border-radius:999px; font-weight:700; color:#fff;}
.low {background:#dc2626;} .medium {background:#d97706;} .high {background:#16a34a;}
.item {padding:.55rem 0; border-bottom:1px solid #f1f5f9;}
</style>
""", unsafe_allow_html=True)

st.title("🎨 Website Design Critic")
st.markdown('<p class="sub">Upload a website screenshot. A Vision Transformer rates how attractive people would '
            'find the design, and image measurements explain why.</p>', unsafe_allow_html=True)

try:
    model, ckpt = load_model()
    ref = load_reference()
except Exception as e:
    st.error("Could not load the model or the reference file. Check HF_REPO_ID in app.py, "
             "and that website_critic_model.pth and critique_reference.json are in your Hugging Face repo.")
    st.exception(e)
    st.stop()

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "**Model:** Vision Transformer (ViT-Base/16), pretrained on ImageNet-21k and fine-tuned "
        "on 300 rated website screenshots\n\n"
        "**Output:** design score from 1 to 9\n\n"
        f"**Classes:** low < {ckpt['Q1']:.2f} ≤ medium < {ckpt['Q2']:.2f} ≤ high")
    if ckpt.get("best_val_spearman") is not None:
        st.markdown(f"**Validation Spearman:** {ckpt['best_val_spearman']:.3f}")
    st.divider()
    st.caption("Pipeline: screenshot → top screen → 224×224 → ViT → score → class. "
               "Critique: 8 measurements compared with well-rated sites (WCAG contrast rule + training data).")

uploaded = st.file_uploader("Upload a screenshot (PNG / JPG)", type=["png", "jpg", "jpeg", "webp"])
if uploaded is None:
    st.info("👆 Upload a screenshot of a website. Only the top screen (what you see before scrolling) is rated.")
    st.stop()

try:
    image = Image.open(io.BytesIO(uploaded.read()))
    image.load()
except Exception:
    st.error("This file is not a valid image. Please upload a PNG or JPG screenshot.")
    st.stop()

if image.width < 200 or image.height < 150:
    st.warning("This image is very small, so the result may not be reliable.")

with st.spinner("Rating the design..."):
    score, label = rate_image(model, ckpt, image)
    m = measure(image, with_maps=True)
    issues, good = critique(m, ref)
    overlay = problem_overlay(m)

left, right = st.columns([1.3, 1], gap="large")
with left:
    tab1, tab2 = st.tabs(["Screenshot", "Problem areas"])
    tab1.image(image, caption=f"{uploaded.name} · {image.width}×{image.height}px", use_container_width=True)
    tab2.image(overlay, caption="Red = low-contrast text · Orange frame = busiest area", use_container_width=True)

with right:
    st.markdown(f"""
    <div class="card">
      <div style="color:#6b7280;font-weight:600;letter-spacing:.04em;">DESIGN SCORE</div>
      <div class="score">{score:.2f}<span style="font-size:1.4rem;color:#9ca3af;"> / 9</span></div>
      <div style="margin-top:.7rem;">Class: <span class="badge {label}">{label.upper()}</span></div>
    </div>""", unsafe_allow_html=True)
    st.progress((score - 1) / 8)
    st.caption(f"Low below {ckpt['Q1']:.2f} · Medium {ckpt['Q1']:.2f}–{ckpt['Q2']:.2f} · High above {ckpt['Q2']:.2f}")

    st.subheader("Critique (most serious first)")
    if issues:
        for i, (sev, text) in enumerate(issues, 1):
            st.markdown(f'<div class="item"><b>{i}.</b> {text}</div>', unsafe_allow_html=True)
    else:
        st.success("No problems found.")

    if good:
        st.subheader("Strengths")
        for text in good:
            st.markdown(f'<div class="item">✓ {text}</div>', unsafe_allow_html=True)

with st.expander("📊 The 8 measurements behind the critique"):
    rows = [
        ("Text contrast", f"{m['text_contrast']:.1f}:1" if np.isfinite(m["text_contrast"]) else "no text found", "WCAG: at least 4.5:1"),
        ("Text share", f"{m['text_share']:.0%}", "up to {:.0%}".format(ref["text_share"][1])),
        ("Clutter", f"{m['clutter']:.1%}", "{:.1%} – {:.1%}".format(*ref["clutter"])),
        ("White space", f"{m['white_space']:.0%}", "{:.0%} – {:.0%}".format(*ref["white_space"])),
        ("Palette size", f"{m['palette_size']} colours", "{:.0f} – {:.0f}".format(*ref["palette_size"])),
        ("Balance", f"{m['balance']:.2f}", "up to {:.2f}".format(ref["balance"][1])),
        ("Colourfulness", f"{m['colourfulness']:.1f}", "information only"),
        ("Brightness", f"{m['brightness']:.2f}", "{:.2f} – {:.2f}".format(*ref["brightness"])),
    ]
    st.table({"Measurement": [r[0] for r in rows], "This page": [r[1] for r in rows],
              "Well-rated sites": [r[2] for r in rows]})
    st.caption("Well-rated range = 10th–90th percentile of the top third of training screenshots by human rating.")
