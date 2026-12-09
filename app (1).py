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
HF_REPO_ID = "SyedAmnaBibi/website-design-critic"   # Hugging Face repo with the model
MODEL_FILE = "website_critic_model.pth"             # saved by section 7 of the notebook
REFERENCE_FILE = "critique_reference.json"          # saved by section 10.2 of the notebook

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
# SMALL HTML HELPERS (for the design)
# =====================================================================
CLASS_STYLE = {
    "low":    ("#dc2626", "#fef2f2", "Needs work"),
    "medium": ("#d97706", "#fffbeb", "Decent design"),
    "high":   ("#16a34a", "#f0fdf4", "Great design"),
}


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def score_ring(score, label):
    """Circular gauge showing the score out of 9."""
    color, bg, text = CLASS_STYLE[label]
    r, c = 70, 2 * np.pi * 70
    filled = c * (score - 1) / 8
    return f"""
    <div class="card score-card">
      <div class="eyebrow">Design score</div>
      <svg width="190" height="190" viewBox="0 0 190 190">
        <circle cx="95" cy="95" r="{r}" fill="none" stroke="#f1f5f9" stroke-width="14"/>
        <circle cx="95" cy="95" r="{r}" fill="none" stroke="{color}" stroke-width="14"
                stroke-linecap="round" stroke-dasharray="{filled:.1f} {c:.1f}"
                transform="rotate(-90 95 95)"/>
        <text x="95" y="98" text-anchor="middle" class="ring-num">{score:.1f}</text>
        <text x="95" y="124" text-anchor="middle" class="ring-sub">out of 9</text>
      </svg>
      <div class="pill" style="color:{color};background:{bg};">{label.upper()} · {text}</div>
    </div>"""


def severity_tag(sev):
    if sev >= 1.5:
        return '<span class="tag tag-high">High priority</span>'
    if sev >= 0.9:
        return '<span class="tag tag-med">Medium</span>'
    return '<span class="tag tag-low">Minor</span>'


# =====================================================================
# PAGE STYLE
# =====================================================================
st.set_page_config(page_title="Website Design Critic", page_icon="🎨", layout="wide",
                   initial_sidebar_state="collapsed")

html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', sans-serif !important;}
#MainMenu, footer, header, [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none !important;}
.stApp {background: #fafafa;}
.block-container {max-width: 1080px; padding-top: 2.5rem; padding-bottom: 4rem;}

.brand {display:flex; align-items:center; gap:.6rem; font-weight:700; font-size:1.05rem; color:#111827;}
.brand-dot {width:28px; height:28px; border-radius:8px; background:#111827; color:#fff;
            display:flex; align-items:center; justify-content:center; font-size:.9rem;}
.hero h1 {font-size:2.6rem; font-weight:800; letter-spacing:-.03em; color:#111827; margin:1.6rem 0 .4rem;}
.hero p {font-size:1.08rem; color:#6b7280; max-width:620px; line-height:1.6; margin:0;}

.card {background:#fff; border:1px solid #eef0f3; border-radius:18px; padding:1.4rem 1.5rem;
       box-shadow:0 1px 2px rgba(16,24,40,.04);}
.eyebrow {font-size:.75rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:#9ca3af;}
.score-card {text-align:center;}
.ring-num {font-size:44px; font-weight:800; fill:#111827; font-family:Inter, sans-serif;}
.ring-sub {font-size:13px; fill:#9ca3af; font-family:Inter, sans-serif;}
.pill {display:inline-block; padding:.4rem 1rem; border-radius:999px; font-weight:600; font-size:.85rem;}
.scale {display:flex; justify-content:space-between; font-size:.75rem; color:#9ca3af; margin-top:1rem;}

.section-title {font-size:1.15rem; font-weight:700; color:#111827; margin:2.2rem 0 .9rem;}
.issue {background:#fff; border:1px solid #eef0f3; border-radius:14px; padding:1rem 1.1rem; margin-bottom:.7rem;}
.issue p {margin:.45rem 0 0; color:#374151; font-size:.93rem; line-height:1.55;}
.tag {font-size:.72rem; font-weight:600; padding:.2rem .6rem; border-radius:999px;}
.tag-high {background:#fef2f2; color:#dc2626;} .tag-med {background:#fffbeb; color:#b45309;}
.tag-low {background:#f3f4f6; color:#4b5563;}
.good {display:flex; gap:.7rem; align-items:flex-start; background:#fff; border:1px solid #eef0f3;
       border-radius:14px; padding:.9rem 1.1rem; margin-bottom:.7rem; color:#374151; font-size:.93rem;}
.check {color:#16a34a; font-weight:700;}

.metric {background:#fff; border:1px solid #eef0f3; border-radius:14px; padding:1rem 1.1rem; height:100%;}
.metric .name {font-size:.8rem; color:#6b7280; font-weight:500;}
.metric .val {font-size:1.45rem; font-weight:700; color:#111827; margin:.2rem 0;}
.metric .ref {font-size:.75rem; color:#9ca3af;}
.dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.35rem;}

.steps {display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:2rem;}
.step {background:#fff; border:1px solid #eef0f3; border-radius:16px; padding:1.2rem;}
.step b {display:block; color:#111827; margin:.5rem 0 .3rem;}
.step span {color:#6b7280; font-size:.9rem; line-height:1.5;}
.num {width:28px; height:28px; border-radius:50%; background:#f3f4f6; color:#111827; font-weight:700;
      display:flex; align-items:center; justify-content:center; font-size:.85rem;}
.foot {margin-top:3rem; padding-top:1.2rem; border-top:1px solid #eef0f3; color:#9ca3af; font-size:.82rem;}

[data-testid="stFileUploader"] section {background:#fff; border:1.5px dashed #d1d5db; border-radius:16px; padding:1.4rem;}
.stTabs [data-baseweb="tab-list"] {gap:.3rem;}
.stTabs [data-baseweb="tab"] {font-weight:600;}
[data-testid="stImage"] img {border-radius:12px; border:1px solid #eef0f3;}
</style>
""")

# =====================================================================
# HEADER
# =====================================================================
html("""
<div class="brand"><div class="brand-dot">✦</div>Design Critic</div>
<div class="hero">
  <h1>How good is your website's design?</h1>
  <p>Upload a screenshot or paste a website link. A Vision Transformer trained on human ratings scores the design,
     and image analysis explains what works and what to fix.</p>
</div>
""")
st.write("")

try:
    model, ckpt = load_model()
    ref = load_reference()
except Exception as e:
    st.error("Could not load the model or the reference file. Check HF_REPO_ID in app.py, "
             "and that website_critic_model.pth and critique_reference.json are in your Hugging Face repo.")
    st.exception(e)
    st.stop()


# ---------------- Input: upload OR website link ----------------
def capture_website(url):
    """Take a 1366x768 screenshot of a live website using a free screenshot service.
    Tries thum.io first, then microlink.io as a backup. Returns a PIL image."""
    from urllib.parse import quote
    from urllib.request import Request, urlopen
    services = [
        f"https://image.thum.io/get/width/1366/crop/768/viewportWidth/1366/noanimate/{url}",
        f"https://api.microlink.io/?url={quote(url, safe='')}&screenshot=true&meta=false"
        f"&viewport.width=1366&viewport.height=768&waitForTimeout=2000&embed=screenshot.url",
    ]
    last_error = None
    for service in services:
        try:
            req = Request(service, headers={"User-Agent": "Mozilla/5.0 (DesignCritic)"})
            data = urlopen(req, timeout=60).read()
            img = Image.open(io.BytesIO(data))
            img.load()
            if img.width >= 400 and img.height >= 300:      # ignore tiny "error" images
                return img.convert("RGB")
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Could not capture this website ({last_error}).")


@st.cache_data(ttl=3600, show_spinner=False)
def capture_cached(url):
    img = capture_website(url)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()


def clean_url(text):
    text = text.strip()
    if not text:
        return None
    if not text.startswith(("http://", "https://")):
        text = "https://" + text
    from urllib.parse import urlparse
    host = urlparse(text).netloc
    return text if "." in host and " " not in text else None


def use_upload():
    st.session_state.source = "upload"


if "source" not in st.session_state:
    st.session_state.source = None

in1, in2 = st.tabs(["⬆  Upload screenshot", "🔗  Website link"])
with in1:
    uploaded = st.file_uploader("Upload a website screenshot (PNG or JPG)", on_change=use_upload,
                                type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
with in2:
    with st.form("url_form", border=False):
        u1, u2 = st.columns([4, 1])
        url_text = u1.text_input("Website link", placeholder="e.g. apple.com or https://www.example.com",
                                 label_visibility="collapsed")
        submitted = u2.form_submit_button("Analyse", use_container_width=True, type="primary")
    st.caption("The app takes a screenshot of the page's first screen (1366×768) and rates it.")
    if submitted:
        url = clean_url(url_text)
        if url is None:
            st.error("Please enter a valid website address, for example apple.com")
        else:
            with st.spinner(f"Taking a screenshot of {url} ... (10–30 seconds)"):
                try:
                    st.session_state.url_png = capture_cached(url)
                    st.session_state.url_name = url
                    st.session_state.source = "url"
                except Exception as e:
                    st.error(f"Could not open this website. Check the link, or upload a screenshot instead.\n\n{e}")


def footer():
    spearman = ckpt.get("best_val_spearman")
    extra = f" · validation Spearman {spearman:.3f}" if spearman is not None else ""
    html(f'<div class="foot">Model: ViT-Base/16 (ImageNet-21k) fine-tuned on 300 rated website screenshots'
         f'{extra} · Classes: low &lt; {ckpt["Q1"]:.2f} ≤ medium &lt; {ckpt["Q2"]:.2f} ≤ high</div>')


# ---------------- Empty state ----------------
image_bytes, image_name = None, None
if st.session_state.source == "url" and "url_png" in st.session_state:
    image_bytes, image_name = st.session_state.url_png, st.session_state.url_name
elif uploaded is not None:
    image_bytes, image_name = uploaded.getvalue(), uploaded.name

if image_bytes is None:
    html("""
    <div class="steps">
      <div class="step"><div class="num">1</div><b>Upload or paste a link</b>
        <span>A screenshot or a website address. Only the first screen (before scrolling) is rated.</span></div>
      <div class="step"><div class="num">2</div><b>AI scores the design</b>
        <span>A fine-tuned Vision Transformer predicts how attractive people would find it, from 1 to 9.</span></div>
      <div class="step"><div class="num">3</div><b>Get clear feedback</b>
        <span>Contrast, clutter, colours, balance and white space are compared with well-rated websites.</span></div>
    </div>""")
    footer()
    st.stop()

# ---------------- Read image ----------------
try:
    image = Image.open(io.BytesIO(image_bytes))
    image.load()
except Exception:
    st.error("This file is not a valid image. Please upload a PNG or JPG screenshot.")
    st.stop()

if image.width < 200 or image.height < 150:
    st.warning("This image is very small, so the result may not be reliable.")

with st.spinner("Analysing the design..."):
    score, label = rate_image(model, ckpt, image)
    m = measure(image, with_maps=True)
    issues, good = critique(m, ref)
    overlay = problem_overlay(m)

# ---------------- Result: image + score ----------------
st.write("")
left, right = st.columns([1.75, 1], gap="large")
with left:
    tab1, tab2 = st.tabs(["Screenshot", "Problem areas"])
    tab1.image(image, use_container_width=True)
    tab1.caption(image_name)
    tab2.image(overlay, use_container_width=True)
    tab2.caption("🟥 Low-contrast text   🟧 Busiest area of the page")

with right:
    html(score_ring(score, label))
    html(f"""
    <div class="card" style="margin-top:1rem;">
      <div class="eyebrow">Summary</div>
      <div style="display:flex;justify-content:space-between;margin-top:.8rem;">
        <div><div style="font-size:1.6rem;font-weight:800;color:#dc2626;">{len(issues)}</div>
             <div style="font-size:.8rem;color:#6b7280;">issues found</div></div>
        <div><div style="font-size:1.6rem;font-weight:800;color:#16a34a;">{len(good)}</div>
             <div style="font-size:.8rem;color:#6b7280;">strengths</div></div>
        <div><div style="font-size:1.6rem;font-weight:800;color:#111827;">{m['palette_size']}</div>
             <div style="font-size:.8rem;color:#6b7280;">main colours</div></div>
      </div>
      <div class="scale"><span>Low &lt; {ckpt['Q1']:.1f}</span><span>Medium</span><span>High ≥ {ckpt['Q2']:.1f}</span></div>
    </div>""")

# ---------------- Critique ----------------
c1, c2 = st.columns([1.35, 1], gap="large")
with c1:
    html('<div class="section-title">What to improve</div>')
    if issues:
        for sev, text in issues:
            html(f'<div class="issue">{severity_tag(sev)}<p>{text}</p></div>')
    else:
        html('<div class="good"><span class="check">✓</span>No problems found. Nice work.</div>')
with c2:
    html('<div class="section-title">What works</div>')
    for text in good or ["No clear strengths detected."]:
        html(f'<div class="good"><span class="check">✓</span><span>{text}</span></div>')

# ---------------- Measurements ----------------
html('<div class="section-title">Design measurements</div>')


def in_range(v, lo, hi):
    return lo <= v <= hi


tc = m["text_contrast"]
metrics = [
    ("Text contrast", f"{tc:.1f}:1" if np.isfinite(tc) else "—", "WCAG target ≥ 4.5:1",
     np.isfinite(tc) and tc >= 4.5),
    ("Text share", f"{m['text_share']:.0%}", f"Good: up to {ref['text_share'][1]:.0%}",
     m["text_share"] <= ref["text_share"][1]),
    ("Clutter", f"{m['clutter']:.1%}", f"Good: up to {ref['clutter'][1]:.1%}",
     m["clutter"] <= ref["clutter"][1]),
    ("White space", f"{m['white_space']:.0%}", "Good: {:.0%} – {:.0%}".format(*ref["white_space"]),
     in_range(m["white_space"], *ref["white_space"])),
    ("Colours", f"{m['palette_size']}", "Good: {:.0f} – {:.0f}".format(*ref["palette_size"]),
     in_range(m["palette_size"], *ref["palette_size"])),
    ("Balance", f"{m['balance']:.2f}", f"Good: up to {ref['balance'][1]:.2f}",
     m["balance"] <= ref["balance"][1]),
    ("Colourfulness", f"{m['colourfulness']:.0f}", "For information", None),
    ("Brightness", f"{m['brightness']:.2f}", "Good: {:.2f} – {:.2f}".format(*ref["brightness"]),
     in_range(m["brightness"], *ref["brightness"])),
]
for row in range(2):
    cols = st.columns(4, gap="small")
    for col, (name, val, refline, ok) in zip(cols, metrics[row * 4:(row + 1) * 4]):
        dot = "#9ca3af" if ok is None else ("#16a34a" if ok else "#dc2626")
        col.markdown(f'<div class="metric"><div class="name"><span class="dot" style="background:{dot}"></span>{name}</div>'
                     f'<div class="val">{val}</div><div class="ref">{refline}</div></div>',
                     unsafe_allow_html=True)
    st.write("")

st.caption("Green = within the range of well-rated websites (10th–90th percentile of the top-rated third "
           "of training screenshots). Red = outside it.")
footer()
