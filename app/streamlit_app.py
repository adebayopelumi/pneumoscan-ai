import streamlit as st
from PIL import Image
import os, sys, pathlib, datetime, json, hashlib, tempfile, base64, io, re
from html import escape
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

st.set_page_config(
    page_title="PneumoScan",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEME_CSS = pathlib.Path(__file__).parent / "assets" / "theme.css"
st.markdown(f"<style>{THEME_CSS.read_text()}</style>", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

def heatmap_region(cam: np.ndarray) -> str:
    """Name the dominant region of the raw Grad-CAM activation map.

    Takes the grayscale CAM (0-1), not the colour overlay: the overlay blends in
    the X-ray itself, so a bright chest would sway the region regardless of where
    the model actually looked.
    """
    heat = cam.astype(float)
    h, w = heat.shape[:2]
    tv, bv = heat[:h//2, :].mean(), heat[h//2:, :].mean()
    lv, rv = heat[:, :w//2].mean(), heat[:, w//2:].mean()
    dv, dh = abs(tv - bv), abs(lv - rv)
    if dv < 0.02 and dh < 0.02:
        return "bilateral lung fields"
    if dv > dh:
        return ("upper" if tv > bv else "lower") + " lung fields"
    # Radiographs are displayed facing the patient: the image's left half is the
    # patient's right lung (the "R" marker sits on that side).
    return ("right" if lv > rv else "left") + "-sided lung field"


def build_explanation(prediction: str, confidence: float, cam: np.ndarray) -> str:
    region = heatmap_region(cam)
    pct = f"{confidence:.1%}"  # .0% rounded 99.5% up to a misleading "100%"
    if prediction == "Pneumonia":
        level = "high" if confidence > 0.85 else "moderate"
        return (
            f"The model predicted **Pneumonia** with **{pct} confidence** ({level} certainty). "
            f"The Grad-CAM heatmap highlights the **{region}** as the primary area of concern. "
            f"Pneumonia typically appears on X-rays as increased opacity or whitening caused by "
            f"fluid, pus, or inflammatory tissue filling the air sacs (alveoli). "
            f"The model detected density patterns in that region consistent with such changes. "
            f"Similar appearances can also occur with consolidation, pleural effusion, or atelectasis - "
            f"a clinical evaluation is essential for an accurate diagnosis."
        )
    # Grad-CAM targets the predicted class and is min-max scaled per image, so a
    # Normal heatmap always has a hot spot: it marks evidence *for* a normal
    # reading, not weak or absent pneumonia signal.
    return (
        f"The model predicted **Normal** with **{pct} confidence**. "
        f"For a Normal prediction, the Grad-CAM heatmap shows the regions that most supported "
        f"a normal reading - here they are strongest in the **{region}**. "
        f"The heatmap is scaled per image, so its warm areas show relative influence, not "
        f"abnormality. "
        f"Clear lung fields (appearing dark on X-ray) with no areas of consolidation or increased "
        f"opacity are consistent with healthy lung tissue, and the model did not find the density "
        f"patterns it associates with pneumonia."
    )


def md_bold_to_html(text: str) -> str:
    """Escape text, then turn the explanation's **bold** markers into <strong>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(text))


def image_data_uri(img: Image.Image, max_side: int | None = None, fmt: str = "JPEG") -> str:
    """Encode a PIL image for inline display inside st.html blocks."""
    if max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=88)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


@st.cache_data(show_spinner=False, max_entries=8)
def build_pdf(_image, _arr, prediction, confidence, explanation, cache_key):
    """Build the PDF report. Cached on cache_key (a digest of the uploaded file)
    so it is generated once per upload rather than on every widget rerun.
    The leading-underscore args are excluded from Streamlit's hashing."""
    image, arr = _image, _arr
    from fpdf import FPDF

    # Palette from DESIGN.md, so the report matches the app.
    STONE, INK, ASH = (74, 71, 65), (28, 27, 26), (131, 130, 128)
    CANVAS, GOLD, GOLD_DEEP = (247, 241, 232), (175, 117, 27), (104, 77, 7)
    CLAY, FOREST = (107, 68, 61), (34, 66, 40)

    class PDF(FPDF):
        def header(self):
            self.set_fill_color(*STONE)
            self.rect(0, 0, 210, 20, 'F')
            self.set_font("Helvetica", "B", 13)
            self.set_text_color(*CANVAS)
            self.set_xy(10, 4)
            self.cell(0, 12, "PneumoScan - Diagnostic Report", ln=True)
            self.set_text_color(0, 0, 0)

        def footer(self):
            self.set_y(-13)
            self.set_font("Helvetica", "I", 7)
            self.set_text_color(*ASH)
            self.cell(0, 8, "FOR EDUCATIONAL & RESEARCH USE ONLY - NOT FOR CLINICAL DIAGNOSIS", align="C")

    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=16)

    now = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*ASH)
    pdf.set_xy(10, 24)
    pdf.cell(0, 6, f"Generated: {now}", ln=True)
    pdf.ln(3)

    color = CLAY if prediction == "Pneumonia" else FOREST
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*STONE)
    pdf.cell(0, 7, "PREDICTION RESULT", ln=True)
    pdf.set_font("Times", "", 24)
    pdf.set_text_color(*color)
    pdf.cell(0, 12, f"{'[!]' if prediction == 'Pneumonia' else '[OK]'}  {prediction}", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*STONE)
    pdf.cell(0, 6, f"Confidence: {confidence:.1%}", ln=True)
    pdf.ln(5)

    # A private temp dir per report — fixed /tmp paths would collide between
    # concurrent users on a shared deployment.
    with tempfile.TemporaryDirectory(prefix="pneumoscan_") as tmpdir:
        def save_tmp(img, name):
            p = os.path.join(tmpdir, f"{name}.jpg")
            img.save(p, "JPEG", quality=90)
            return p

        orig_p = save_tmp(image.resize((300, 300)), "orig")
        heat_p = save_tmp(Image.fromarray(arr).resize((300, 300)), "heat")

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*STONE)
        pdf.cell(95, 6, "Original X-ray", align="C")
        pdf.cell(10, 6, "")
        pdf.cell(95, 6, "Grad-CAM Heatmap", align="C", ln=True)
        y = pdf.get_y()
        pdf.image(orig_p, x=10,  y=y, w=90, h=90)
        pdf.image(heat_p, x=110, y=y, w=90, h=90)

    pdf.set_y(y + 94)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*STONE)
    pdf.cell(0, 7, "WHY DID THE MODEL PREDICT THIS?", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 6, explanation.replace("**", ""))
    pdf.ln(5)

    pdf.set_fill_color(*CANVAS)
    pdf.set_draw_color(*GOLD)
    pdf.set_font("Helvetica", "BI", 9)
    pdf.set_text_color(*GOLD_DEEP)
    pdf.multi_cell(0, 6,
        "DISCLAIMER: This report is AI-generated for educational/research purposes only. "
        "It is NOT a substitute for professional medical diagnosis or clinical decision-making. "
        "Consult a qualified healthcare professional for any medical concerns.",
        border=1, fill=True)

    return bytes(pdf.output())


# ── Page sections (static HTML) ────────────────────────────────────────────────

def top_html(compact: bool) -> str:
    hero_cls = "ps-hero ps-hero--compact" if compact else "ps-hero"
    return f"""
<div class="ps">
  <div class="ps-announce">
    <p class="ps-eyebrow">Educational &amp; research use only &middot; Not a substitute for professional diagnosis</p>
  </div>
  <nav class="ps-nav" id="top">
    <a class="ps-wordmark" href="#top">PneumoScan</a>
    <div class="ps-navlinks">
      <a href="#analyse">Analyse</a>
      <a href="#model">The model</a>
      <a href="#about">About</a>
    </div>
  </nav>
  <section class="{hero_cls}">
    <p class="ps-eyebrow">Chest X-ray analysis &middot; ResNet18 + Grad-CAM</p>
    <h1 class="ps-display">See what the model <em>sees</em>.</h1>
    <p class="ps-lead">Upload a chest X-ray. A deep-learning model estimates whether it shows
    signs of pneumonia, and a Grad-CAM heatmap shows the regions that drove its answer.</p>
  </section>
</div>
"""


UPLOAD_COPY_HTML = """
<div class="ps ps-upload-copy" id="analyse">
  <p class="ps-eyebrow">Analyse</p>
  <h2 class="ps-h2">Start with an X-ray</h2>
  <p class="ps-body ps-stone">Drop in a frontal chest radiograph. The prediction, heatmap and
  explanation appear below in a few seconds.</p>
  <div class="ps-pills">
    <span class="ps-pill">PNG</span><span class="ps-pill">JPG</span><span class="ps-pill">JPEG</span>
  </div>
</div>
"""

HOW_IT_WORKS_HTML = """
<section class="ps ps-band ps-band--tight-top">
  <div class="ps-section-head">
    <p class="ps-eyebrow">How it works</p>
    <h2 class="ps-h2">Three steps, a few seconds</h2>
  </div>
  <div class="ps-steps">
    <article class="ps-card">
      <span class="ps-step-num">01</span>
      <h3 class="ps-title">Upload</h3>
      <p class="ps-body-sm ps-stone">Add a frontal chest X-ray as a PNG or JPG file.</p>
    </article>
    <article class="ps-card">
      <span class="ps-step-num">02</span>
      <h3 class="ps-title">Predict</h3>
      <p class="ps-body-sm ps-stone">A fine-tuned ResNet18 classifies the image as Normal or
      Pneumonia and reports its confidence.</p>
    </article>
    <article class="ps-card">
      <span class="ps-step-num">03</span>
      <h3 class="ps-title">Explain</h3>
      <p class="ps-body-sm ps-stone">A Grad-CAM heatmap and a plain-English summary show what
      drove the result. Download it all as a PDF report.</p>
    </article>
  </div>
</section>
"""

FOOTER_HTML = """
<footer class="ps ps-footer" id="about">
  <div class="ps-footer-top">
    <div class="ps-footer-brand">
      <span class="ps-wordmark">PneumoScan</span>
      <p class="ps-body-sm ps-mute">Explainable chest X-ray classification: an educational
      deep-learning project built with transfer learning and Grad-CAM.</p>
    </div>
    <div class="ps-footer-cols">
      <div>
        <p class="ps-eyebrow">Model</p>
        <ul><li>ResNet18</li><li>ImageNet pretrained</li><li>Transfer learning</li></ul>
      </div>
      <div>
        <p class="ps-eyebrow">Explainability</p>
        <ul><li>Grad-CAM</li><li>Final conv block</li><li>Plain-English summary</li></ul>
      </div>
      <div>
        <p class="ps-eyebrow">Data</p>
        <ul><li>Chest X-Ray Images (Pneumonia)</li><li>Kaggle</li></ul>
      </div>
      <div>
        <p class="ps-eyebrow">Built with</p>
        <ul><li>PyTorch</li><li>Streamlit</li><li>Docker</li></ul>
      </div>
    </div>
  </div>
  <div class="ps-footer-note">
    <p class="ps-caption ps-mute"><strong>Disclaimer.</strong> PneumoScan is for educational and
    research purposes only. It is not a medical device and is not a substitute for professional
    diagnosis, treatment decisions or clinical judgement. Always consult a qualified healthcare
    professional.</p>
    <p class="ps-caption ps-mute">PneumoScan</p>
  </div>
</footer>
"""


def model_html(metrics: dict) -> str:
    img_size = metrics.get("image_size", 224)
    if "val_f1" in metrics:
        f1_num = f"{metrics['val_f1']:.3f}"
        val_size = metrics.get("val_size")
        f1_cap = f"validation F1 (n={val_size})" if val_size else "validation F1"
    else:
        f1_num, f1_cap = "&mdash;", "validation F1 not yet recorded"

    stats = [
        ("18", "layer ResNet backbone"),
        (str(img_size), "pixel square input"),
        ("2", "classes: Normal and Pneumonia"),
        (f1_num, f1_cap),
    ]
    badges = "".join(
        f'<div class="ps-stat"><span class="ps-stat-num">{num}</span>'
        f'<span class="ps-stat-cap">{cap}</span></div>'
        for num, cap in stats
    )
    return f"""
<section class="ps ps-band ps-band--sage" id="model">
  <div class="ps-section-head ps-section-head--center">
    <p class="ps-eyebrow">The model</p>
    <h2 class="ps-h2">A ResNet18, fine-tuned on chest X-rays</h2>
    <p class="ps-body ps-stone">Pretrained on ImageNet, then retrained to tell normal radiographs
    from those showing pneumonia. Grad-CAM reads its final convolutional block to show which
    regions drove each prediction.</p>
  </div>
  <div class="ps-stats">{badges}</div>
</section>
"""


def verdict_html(prediction: str, confidence: float) -> str:
    is_pneu = prediction == "Pneumonia"
    p_pneu = confidence if is_pneu else 1 - confidence
    p_norm = 1 - p_pneu
    certainty = "high" if confidence > 0.85 else "moderate"
    summary = (
        f"The model detected features associated with pneumonia, with {certainty} certainty."
        if is_pneu else
        f"The model found no significant signs of pneumonia, with {certainty} certainty."
    )
    variant = "pneumonia" if is_pneu else "normal"
    norm_cls = "" if is_pneu else ' class="is-pred"'
    pneu_cls = ' class="is-pred"' if is_pneu else ""
    return f"""
<section class="ps ps-band ps-verdict ps-verdict--{variant}">
  <div class="ps-verdict-grid">
    <div class="ps-verdict-copy">
      <p class="ps-eyebrow">Model prediction</p>
      <h2 class="ps-display-2">{prediction}</h2>
      <p class="ps-body-lg">{summary}</p>
      <span class="ps-verdict-note">A model estimate, not a diagnosis. Please consult a clinician.</span>
    </div>
    <div class="ps-verdict-data">
      <div class="ps-stat ps-stat--lg">
        <span class="ps-stat-num">{confidence:.1%}</span>
        <span class="ps-stat-cap">confidence</span>
      </div>
      <div class="ps-split" role="img"
           aria-label="Normal {p_norm:.1%}, Pneumonia {p_pneu:.1%}">
        <div class="ps-split-labels">
          <span{norm_cls}>Normal {p_norm:.1%}</span>
          <span{pneu_cls}>Pneumonia {p_pneu:.1%}</span>
        </div>
        <div class="ps-split-bar">
          <span class="ps-seg-normal" style="flex-basis:{p_norm * 100:.2f}%"></span>
          <span class="ps-seg-pneumonia" style="flex-basis:{p_pneu * 100:.2f}%"></span>
        </div>
      </div>
    </div>
  </div>
</section>
"""


def scan_html(image: Image.Image, heatmap_arr: np.ndarray, prediction: str, region: str) -> str:
    orig_uri = image_data_uri(image, max_side=1000)
    heat_uri = image_data_uri(Image.fromarray(heatmap_arr), fmt="PNG")
    w, h = image.size
    if prediction == "Pneumonia":
        reading = (f"Warm areas influenced the prediction most. Here the strongest activation "
                   f"sits in the <strong>{region}</strong>.")
    else:
        reading = (f"Warm areas show what supported the normal reading. Here they are "
                   f"strongest in the <strong>{region}</strong>. The map is scaled per image, "
                   f"so warm means relative influence, not abnormality.")
    return f"""
<section class="ps ps-band ps-band--flush-bottom">
  <div class="ps-section-head">
    <p class="ps-eyebrow">The scan</p>
    <h2 class="ps-h2">Where the model looked</h2>
    <p class="ps-body ps-stone">{reading}</p>
  </div>
  <div class="ps-scan-grid">
    <figure class="ps-scan">
      <div class="ps-scan-frame"><img src="{orig_uri}" alt="Uploaded chest X-ray"></div>
      <figcaption>
        <span class="ps-eyebrow">Original X-ray</span>
        <span class="ps-caption">{w} &times; {h} px</span>
      </figcaption>
    </figure>
    <figure class="ps-scan">
      <div class="ps-scan-frame"><img src="{heat_uri}" alt="Grad-CAM heatmap over the X-ray"></div>
      <figcaption>
        <span class="ps-eyebrow">Grad-CAM heatmap</span>
        <span class="ps-legend">Less<i></i>More influence</span>
      </figcaption>
    </figure>
  </div>
</section>
"""


def interpretation_html(explanation: str) -> str:
    return f"""
<section class="ps ps-band">
  <div class="ps-interpret">
    <div class="ps-interpret-head">
      <p class="ps-eyebrow">Interpretation</p>
      <h2 class="ps-h2">Why the model predicted this</h2>
    </div>
    <p class="ps-prose ps-body-lg">{md_bold_to_html(explanation)}</p>
  </div>
</section>
"""


REPORT_COPY_HTML = """
<div class="ps ps-report-copy">
  <p class="ps-eyebrow">Report</p>
  <h3 class="ps-title">Take the full report with you</h3>
  <p class="ps-body-sm ps-stone">A PDF with the prediction, both images and the explanation,
  ready to share with a clinician or keep for your records.</p>
</div>
"""

# ── Model check ────────────────────────────────────────────────────────────────
MODEL_PATH = "models/pneumonia_model.pth"
METRICS_PATH = "models/metrics.json"


@st.cache_data(show_spinner=False)
def load_metrics():
    """Read the metrics written by training.train, so the figures shown here
    track the checkpoint actually in models/ instead of a hardcoded number."""
    try:
        with open(METRICS_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


METRICS = load_metrics()

# The uploader's value from the previous run is already in session state, so the
# hero can shrink before the uploader itself is drawn.
has_upload = st.session_state.get("xray") is not None
st.html(top_html(compact=has_upload))

if not os.path.exists(MODEL_PATH):
    st.error("No trained model found at `models/pneumonia_model.pth`.")
    st.html(FOOTER_HTML)
    st.stop()

from app.inference import predict_with_gradcam  # noqa: E402

# ── Upload ─────────────────────────────────────────────────────────────────────
with st.container(key="analyse", gap=None):
    col_copy, col_drop = st.columns([5, 7], gap="large", vertical_alignment="center")
    with col_copy:
        st.html(UPLOAD_COPY_HTML)
    with col_drop:
        with st.container(key="dropcard", gap=None):
            uploaded_file = st.file_uploader(
                "Upload a chest X-ray",
                type=["png", "jpg", "jpeg"],
                key="xray",
                label_visibility="collapsed",
            )

if uploaded_file is None:
    # Before an upload the uploader is the decisive action, so it takes the one
    # action-blue moment; afterwards that moves to the report download.
    st.markdown("""<style>
.st-key-dropcard [data-testid="stBaseButton-secondary"] {
  background: var(--primary); color: var(--on-primary); border-color: var(--primary);
}
.st-key-dropcard [data-testid="stBaseButton-secondary"]:hover {
  background: var(--primary); color: var(--on-primary); filter: brightness(0.92);
}
</style>""", unsafe_allow_html=True)
    st.html(HOW_IT_WORKS_HTML)
else:
    # ── Inference ──────────────────────────────────────────────────────────────
    file_bytes = uploaded_file.getvalue()
    upload_key = hashlib.sha256(file_bytes).hexdigest()
    image      = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Analysing X-ray…"):
        prediction, confidence, heatmap, cam = predict_with_gradcam(image)

    arr         = np.array(heatmap) if not isinstance(heatmap, np.ndarray) else heatmap
    explanation = build_explanation(prediction, confidence, cam)

    st.html(verdict_html(prediction, confidence))
    st.html(scan_html(image, arr, prediction, heatmap_region(cam)))
    st.html(interpretation_html(explanation))

    # ── PDF download ───────────────────────────────────────────────────────────
    pdf_bytes = build_pdf(image, arr, prediction, confidence, explanation, upload_key)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    with st.container(key="report", gap=None):
        col_text, col_btn = st.columns([3, 2], gap="large", vertical_alignment="center")
        with col_text:
            st.html(REPORT_COPY_HTML)
        with col_btn:
            st.download_button(
                label="Download PDF report",
                data=pdf_bytes,
                file_name=f"pneumoscan_{ts}.pdf",
                mime="application/pdf",
                key="download_report",
                on_click="ignore",
                width="stretch",
            )

st.html(model_html(METRICS))
st.html(FOOTER_HTML)
