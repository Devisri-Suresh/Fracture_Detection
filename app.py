
import streamlit as st
import torch
import torchvision

from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

from PIL import Image, ImageDraw, ImageOps
from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FractureAI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_fracture_model.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b1220;
    color: #e8eef7;
}

[data-testid="stHeader"] {
    background: rgba(11,18,32,0.95);
}

[data-testid="stSidebar"] {
    background: #111c2e;
    border-right: 1px solid #26364d;
}

[data-testid="stSidebar"] * {
    color: #e8eef7;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #142b40, #123b45);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #245365;
    margin-bottom: 28px;
}

.hero-tag {
    color: #5eead4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.info-card {
    background: #142238;
    border: 1px solid #293e59;
    border-radius: 15px;
    padding: 20px;
    min-height: 105px;
}

.info-label {
    color: #91a8bf;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.info-value {
    color: #5eead4;
    font-size: 22px;
    font-weight: 800;
    margin-top: 12px;
}

.panel {
    background: #142238;
    border: 1px solid #293e59;
    padding: 22px;
    border-radius: 17px;
    margin-bottom: 18px;
}

.result-card {
    background: #142e2b;
    border: 1px solid #247a68;
    border-radius: 15px;
    padding: 22px;
}

.warning-card {
    background: #30291a;
    border: 1px solid #80652d;
    border-radius: 15px;
    padding: 22px;
}

.small-muted {
    color: #91a8bf;
    font-size: 13px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f1f5f9;
    margin: 24px 0 18px 0;
}

div.stButton > button {
    background: #0d9488;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 48px;
}

div.stButton > button:hover {
    background: #14b8a6;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #142238;
    border: 1px dashed #47718a;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: #142238;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #293e59;
}

hr {
    border-color: #293e59;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes=2
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model


# ==========================================
# FRACTURE PREDICTION
# ==========================================

def predict(image, confidence):

    model = load_model()

    image_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():

        prediction = model([image_tensor])[0]

    boxes = prediction["boxes"].cpu()
    scores = prediction["scores"].cpu()
    labels = prediction["labels"].cpu()

    results = []

    for box, score, label in zip(boxes, scores, labels):

        if label.item() == 1 and score.item() >= confidence:

            results.append({
                "box": box.tolist(),
                "score": float(score)
            })

    # Sort predictions by confidence
    results = sorted(
        results,
        key=lambda x: x["score"],
        reverse=True
    )

    # Keep maximum 3 detections
    results = results[:3]

    return results


# ==========================================
# DRAW BOUNDING BOXES
# ==========================================

def draw_predictions(image, results):

    output = image.copy()

    draw = ImageDraw.Draw(output)

    for index, item in enumerate(results):

        x1, y1, x2, y2 = item["box"]

        score = item["score"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="#ff3b5c",
            width=5
        )

        draw.text(
            (x1, max(0, y1 - 22)),
            f"Region {index + 1}: {score:.1%}",
            fill="#ff3b5c",
            stroke_width=1,
            stroke_fill="white"
        )

    return output


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#5eead4;'>🦴 FractureAI</h2>",
        unsafe_allow_html=True
    )

    st.caption("INTELLIGENT BONE ANALYSIS")

    st.divider()

    st.markdown("### ⚙️ Analysis Settings")

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.50,
        max_value=0.99,
        value=0.90,
        step=0.01
    )

    st.caption(
        "Only predictions above this confidence threshold "
        "will be displayed. This does not guarantee accuracy."
    )

    st.divider()

    st.markdown("### 🧠 Model Information")

    st.write("**Architecture:** Faster R-CNN")
    st.write("**Backbone:** ResNet50 + FPN")
    st.write("**Dataset:** FracAtlas")
    st.write("**Classes:** Background / Fractured")
    st.write("**Device:**", str(device).upper())

    st.divider()

    st.markdown("### 📌 About Project")

    st.caption(
        "AI-based bone fracture detection "
        "using deep learning and computer vision."
    )


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        AI-POWERED MEDICAL IMAGE ANALYSIS
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# INFORMATION CARDS
# ==========================================

c1, c2, c3 = st.columns(3)

with c1:

    st.markdown("""
    <div class="info-card">
        <div class="info-label">DETECTION MODEL</div>
        <div class="info-value">Faster R-CNN</div>
    </div>
    """, unsafe_allow_html=True)

with c2:

    st.markdown("""
    <div class="info-card">
        <div class="info-label">BACKBONE</div>
        <div class="info-value">ResNet50 + FPN</div>
    </div>
    """, unsafe_allow_html=True)

with c3:

    st.markdown("""
    <div class="info-card">
        <div class="info-label">DATASET</div>
        <div class="info-value">FracAtlas</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# UPLOAD SECTION
# ==========================================

st.markdown(
    '<div class="section-title">01 / Upload X-ray Image</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.4, 1])

with left:

    st.markdown(
        '<div class="panel">',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Drag and drop your X-ray image",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown(
        '<p class="small-muted">Supported formats: JPG, JPEG and PNG</p>',
        unsafe_allow_html=True
    )

    st.markdown('</div>', unsafe_allow_html=True)


with right:

    st.markdown(
        '<div class="panel">',
        unsafe_allow_html=True
    )

    st.markdown("### 🔍 Analysis Process")

    st.write("01. Upload X-ray image")
    st.write("02. Image preprocessing")
    st.write("03. Faster R-CNN inference")
    st.write("04. Fracture localization")
    st.write("05. Confidence visualization")

    st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# IMAGE PREVIEW AND ANALYSIS
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    image = ImageOps.exif_transpose(image).convert("RGB")

    st.markdown(
        '<div class="section-title">02 / Image Preview</div>',
        unsafe_allow_html=True
    )

    st.image(
        image,
        caption="Uploaded X-ray Image",
        use_container_width=True
    )

    if st.button(
        "🚀 Analyze X-ray Image",
        use_container_width=True
    ):

        with st.spinner("Analyzing X-ray image..."):

            try:

                results = predict(image, confidence)

                output_image = draw_predictions(
                    image,
                    results
                )

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">03 / Detection Results</div>',
                    unsafe_allow_html=True
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown("### Original X-ray")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with col2:

                    st.markdown("### AI Detection Output")

                    st.image(
                        output_image,
                        use_container_width=True
                    )

                st.markdown("---")

                if results:

                    st.markdown("""
                    <div class="result-card">
                        <h3 style="color:#5eead4;">
                            Potential Fracture Regions Detected
                        </h3>
                        <p style="color:#c4d7e4;">
                            The model identified regions above
                            the selected confidence threshold.
                            These predictions require clinical review.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    m1, m2 = st.columns(2)

                    with m1:

                        st.metric(
                            "Displayed Regions",
                            len(results)
                        )

                    with m2:

                        highest = max(
                            r["score"] for r in results
                        )

                        st.metric(
                            "Highest Model Score",
                            f"{highest:.2%}"
                        )

                    st.markdown("### Detection Details")

                    for index, result in enumerate(results):

                        st.write(
                            f"**Region {index + 1}**"
                        )

                        st.progress(
                            result["score"],
                            text=(
                                f"Model confidence score: "
                                f"{result['score']:.2%}"
                            )
                        )

                else:

                    st.markdown("""
                    <div class="warning-card">
                        <h3 style="color:#facc15;">
                            No Detections Above Threshold
                        </h3>
                        <p style="color:#e5d5ae;">
                            The model did not produce any
                            fracture detections above the selected
                            threshold. This does not rule out
                            a fracture.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                st.caption(
                    "Research demonstration only. Model scores "
                    "are not probabilities of a confirmed fracture. "
                    "This system is not a medical diagnosis. "
                    "Consult a qualified radiologist."
                )

            except Exception as e:

                st.error(f"Prediction Error: {e}")

else:

    st.info(
        "👆 Upload an X-ray image to begin analysis."
    )


# ==========================================
# END OF APP
# ==========================================
