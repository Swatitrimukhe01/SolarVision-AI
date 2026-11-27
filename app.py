import streamlit as st
import torch
import json
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
import json
import os
import datetime
import io
import uuid

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SolarVision AI | Intelligent Solar Inspection",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "final_models")

YOLO_PATH = os.path.join(MODEL_DIR, "solarvision_yolo_best.pt")
CNN_PATH = os.path.join(MODEL_DIR, "solarvision_mobilenet_best.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Cell", "Cell-Multi", "Cracking", "Diode",
    "Diode-Multi", "Hot-Spot", "Hot-Spot-Multi",
    "No-Anomaly", "Offline-Module", "Shadowing",
    "Soiling", "Vegetation"
]

SOLAR_IMAGES = {
    "overview": "https://images.unsplash.com/photo-1509391366360-2e959784a276?auto=format&fit=crop&w=1800&q=85",
    "inspection": "https://images.unsplash.com/photo-1497435334941-8c899ee9e8e9?auto=format&fit=crop&w=1800&q=85",
    "copilot": "https://images.unsplash.com/photo-1508514177221-188b1cf16e9d?auto=format&fit=crop&w=1800&q=85",
    "insights": "https://images.unsplash.com/photo-1677137264629-5dab16c48d16?auto=format&fit=crop&w=1800&q=85",
    "history": "https://images.unsplash.com/photo-1509391366360-2e959784a276?auto=format&fit=crop&w=1800&q=85"
}

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, rgba(16,185,129,0.12), transparent 30%),
        radial-gradient(circle at 90% 80%, rgba(14,165,233,0.10), transparent 30%),
        #07111e;
    color: #f1f5f9;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071827, #0b2430);
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.sidebar-logo {
    text-align: center;
    padding: 18px 8px 22px 8px;
    border-bottom: 1px solid rgba(255,255,255,0.12);
    margin-bottom: 20px;
}

.sidebar-logo .sun {
    font-size: 42px;
}

.sidebar-logo h2 {
    color: #34d399;
    font-size: 24px;
    font-weight: 800;
    margin: 5px 0 0 0;
}

.sidebar-logo p {
    color: #94a3b8;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 5px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.hero-subtitle {
    color: #a7b7c8;
    font-size: 15px;
    margin-bottom: 20px;
}

.section-title {
    font-size: 25px;
    font-weight: 750;
    color: #f8fafc;
    margin-top: 12px;
    margin-bottom: 8px;
}

.section-subtitle {
    font-size: 14px;
    color: #94a3b8;
    margin-bottom: 20px;
}

.metric-card {
    background: linear-gradient(145deg, rgba(15,40,53,0.95), rgba(10,27,40,0.95));
    border: 1px solid rgba(52,211,153,0.20);
    border-radius: 16px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #34d399;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.metric-note {
    color: #94a3b8;
    font-size: 11px;
    margin-top: 5px;
}

.info-card {
    background: rgba(15,35,49,0.85);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h3 {
    color: #34d399;
    font-size: 17px;
}

.info-card p {
    color: #bdcbd8;
    font-size: 13px;
    line-height: 1.7;
}

.stButton > button {
    background: linear-gradient(90deg, #059669, #10b981);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 9px 20px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #047857, #059669);
    transform: translateY(-2px);
}

div[data-testid="stFileUploader"] {
    background: rgba(15,35,49,0.6);
    border: 1px dashed rgba(52,211,153,0.45);
    border-radius: 12px;
    padding: 12px;
}


.brand-hero {
    text-align: center;
    padding: 34px 20px 18px 20px;
}
.brand-hero .sun {
    font-size: 72px;
    line-height: 1.1;
}
.brand-hero h1 {
    font-size: clamp(48px, 7vw, 82px);
    font-weight: 900;
    letter-spacing: -3px;
    color: #ffffff;
    margin: 8px 0 0 0;
}
.brand-hero h1 span { color: #34d399; }
.brand-hero p {
    color: #b8c8d5;
    font-size: 17px;
    letter-spacing: 2px;
    margin-top: 8px;
}
.welcome-panel {
    background: linear-gradient(135deg, rgba(7,24,39,.96), rgba(10,55,54,.90));
    border: 1px solid rgba(52,211,153,.28);
    border-radius: 22px;
    padding: 28px;
    text-align: center;
    margin: 10px auto 20px auto;
    max-width: 900px;
}
.welcome-panel h2 { color: #ffffff; font-size: 27px; }
.welcome-panel p { color: #cbd5e1; line-height: 1.8; }
.sidebar-logo h2 { font-size: 29px; }
.sidebar-logo .sun { font-size: 48px; }
footer, #MainMenu { visibility: hidden; }

</style>
""", unsafe_allow_html=True)

# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_yolo():
    if not os.path.exists(YOLO_PATH):
        raise FileNotFoundError(f"YOLO model not found: {YOLO_PATH}")
    return YOLO(YOLO_PATH)


@st.cache_resource
def load_cnn():
    if not os.path.exists(CNN_PATH):
        raise FileNotFoundError(f"CNN model not found: {CNN_PATH}")

    checkpoint = torch.load(
        CNN_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(CLASS_NAMES)
    )

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# CNN CLASSIFICATION
# ============================================================

cnn_transform = transforms.Compose([
    transforms.Resize((96, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def classify_thermal_image(image, model):
    image = image.convert("RGB")
    input_tensor = cnn_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probabilities, dim=1)

    predicted_class = CLASS_NAMES[predicted.item()]
    confidence_value = float(confidence.item())

    all_probabilities = probabilities[0].cpu().numpy()

    results = {
        CLASS_NAMES[i]: float(all_probabilities[i])
        for i in range(len(CLASS_NAMES))
    }

    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return predicted_class, confidence_value, sorted_results


# ============================================================
# YOLO DETECTION
# ============================================================

def detect_defects(image, model):
    image_array = np.array(image.convert("RGB"))

    results = model.predict(
        source=image_array,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    result = results[0]
    annotated = result.plot()[:, :, ::-1]

    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        class_name = model.names[class_id]
        coordinates = box.xyxy[0].tolist()

        detections.append({
            "class": class_name,
            "confidence": round(confidence, 4),
            "bounding_box": [
                round(float(value), 2)
                for value in coordinates
            ]
        })

    return annotated, detections


# ============================================================
# GEMINI AI ASSISTANT
# ============================================================

def get_gemini_response(question, inspection_context):
    api_key = os.environ.get("GEMINI_API_KEY")

    try:
        if not api_key:
            api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass

    if not api_key:
        return (
            "Gemini API key is not configured. Add GEMINI_API_KEY "
            "to your environment variables or Streamlit secrets "
            "to activate the AI Copilot."
        )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        prompt = f"""
You are SolarVision AI, an assistant for solar panel thermal inspection.

Use only the verified model outputs below.
Do not invent temperature readings, electrical measurements,
damage severity or maintenance history.

YOLO detects and localizes diode and hotspot regions.
MobileNetV3 classifies the complete image into one of 12 categories.
A confidence score is not a measure of physical defect severity.

Inspection context:
{json.dumps(inspection_context, indent=2)}

User question:
{question}

Give a clear, technically useful answer.
Explain possible implications and suggest appropriate follow-up
inspection steps where relevant.
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"AI service error: {str(e)}"


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_inspection" not in st.session_state:
    st.session_state.latest_inspection = None

if "copilot_messages" not in st.session_state:
    st.session_state.copilot_messages = []

if "entered_dashboard" not in st.session_state:
    st.session_state.entered_dashboard = False


# ============================================================
# REUSABLE UI FUNCTIONS
# ============================================================

def show_banner(image_url, title, subtitle):
    st.image(image_url, use_container_width=True)

    st.markdown(
        f"""
        <div style="
            background:linear-gradient(90deg,rgba(5,25,35,0.98),rgba(5,25,35,0.72));
            border-left:4px solid #34d399;
            border-radius:10px;
            padding:17px 22px;
            margin-top:-8px;
            margin-bottom:22px;
        ">
            <div style="font-size:27px;font-weight:800;color:white;">
                {title}
            </div>
            <div style="font-size:13px;color:#b8c8d5;margin-top:5px;">
                {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_heading(title, subtitle):
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def image_to_png_bytes(image_array_or_pil):
    buffer = io.BytesIO()
    if isinstance(image_array_or_pil, Image.Image):
        image_to_save = image_array_or_pil.convert("RGB")
    else:
        image_to_save = Image.fromarray(np.asarray(image_array_or_pil).astype("uint8")).convert("RGB")
    image_to_save.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer

def create_pdf_report(latest):
    """Build a downloadable PDF containing inspection details and both images."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        Image as RLImage, PageBreak
    )

    inspection = latest["data"]
    original = latest["original_image"]
    annotated = latest["annotated_image"]
    output = io.BytesIO()

    doc = SimpleDocTemplate(
        output, pagesize=A4,
        rightMargin=17*mm, leftMargin=17*mm,
        topMargin=16*mm, bottomMargin=16*mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SolarTitle", parent=styles["Title"], fontSize=23,
        leading=28, textColor=colors.HexColor("#087f5b"),
        alignment=TA_CENTER, spaceAfter=5
    ))
    styles.add(ParagraphStyle(
        name="SolarSub", parent=styles["Normal"], fontSize=9,
        leading=13, textColor=colors.HexColor("#52616b"),
        alignment=TA_CENTER, spaceAfter=16
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading2"], fontSize=13,
        textColor=colors.HexColor("#087f5b"), spaceBefore=12, spaceAfter=7
    ))
    styles.add(ParagraphStyle(
        name="SmallText", parent=styles["BodyText"], fontSize=8,
        leading=11
    ))

    story = [
        Paragraph("SOLARVISION AI", styles["SolarTitle"]),
        Paragraph("INTELLIGENT SOLAR PANEL INSPECTION REPORT", styles["SolarSub"]),
        Paragraph("Inspection Summary", styles["Section"])
    ]

    summary_rows = [
        ["Inspection ID", inspection.get("inspection_id", "N/A")],
        ["Date & Time", inspection.get("timestamp", "N/A")],
        ["Image Source", inspection.get("image_source", "Uploaded image")],
        ["Image Dimensions", f'{inspection.get("image_size", {}).get("width", "N/A")} × {inspection.get("image_size", {}).get("height", "N/A")} pixels'],
        ["YOLO11n detections", str(len(inspection.get("detections", [])))],
        ["MobileNetV3-Small prediction", inspection.get("cnn_prediction", "N/A")],
        ["Classification confidence", f'{inspection.get("cnn_confidence", 0)*100:.2f}%']
    ]
    summary_table = Table(summary_rows, colWidths=[55*mm, 112*mm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#e8f5ef")),
        ("TEXTCOLOR", (0,0), (-1,-1), colors.HexColor("#24323a")),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#cbd5d1")),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING", (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    story.extend([summary_table, Paragraph("Original Thermal Image", styles["Section"])])

    def report_image(pil_image, max_width=165*mm, max_height=92*mm):
        buf = image_to_png_bytes(pil_image)
        im = RLImage(buf, width=max_width, height=max_height, kind="proportional")
        im.hAlign = "CENTER"
        return im

    story.extend([report_image(original), Paragraph("YOLO11n Annotated Detection Image", styles["Section"]), report_image(annotated)])
    story.append(Paragraph("YOLO11n Detection Details", styles["Section"]))

    detections = inspection.get("detections", [])
    if detections:
        detection_rows = [["Class", "Confidence", "Bounding box (x1, y1, x2, y2)"]]
        for item in detections:
            coords = ", ".join(str(round(v, 1)) for v in item.get("bounding_box", []))
            detection_rows.append([
                item.get("class", "N/A"),
                f'{item.get("confidence", 0)*100:.2f}%',
                coords
            ])
        dt = Table(detection_rows, colWidths=[35*mm, 30*mm, 102*mm], repeatRows=1)
        dt.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#087f5b")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#cbd5d1")),
            ("FONTSIZE", (0,0), (-1,-1), 7),
            ("TOPPADDING", (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]))
        story.append(dt)
    else:
        story.append(Paragraph(
            "No detections were produced above the configured confidence threshold (0.25). "
            "This does not establish that the panel is defect-free.",
            styles["BodyText"]
        ))

    story.append(Paragraph("CNN Classification Probabilities", styles["Section"]))
    probability_rows = [["Category", "Probability"]]
    for name, probability in sorted(
        inspection.get("cnn_probabilities", {}).items(),
        key=lambda x: x[1], reverse=True
    ):
        probability_rows.append([name, f"{probability*100:.2f}%"])
    if len(probability_rows) > 1:
        pt = Table(probability_rows, colWidths=[85*mm, 82*mm], repeatRows=1)
        pt.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#087f5b")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#cbd5d1")),
            ("FONTSIZE", (0,0), (-1,-1), 8),
            ("TOPPADDING", (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ]))
        story.append(pt)

    recommendation = latest.get("ai_recommendation", "")
    if recommendation:
        story.append(Paragraph("AI Copilot Explanation & Recommendations", styles["Section"]))
        safe_text = (recommendation.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"))
        story.append(Paragraph(safe_text, styles["SmallText"]))

    story.extend([
        Spacer(1, 12),
        Paragraph("Models: YOLO11n object detector (diode/hotspot) and MobileNetV3-Small image classifier (12 thermal categories).", styles["SmallText"]),
        Spacer(1, 5),
        Paragraph(
            "Disclaimer: This report is an AI-assisted analysis of the supplied image, not a confirmed electrical diagnosis. "
            "Confidence scores are not physical defect-severity measurements. Verify findings using suitable thermal inspection "
            "equipment and qualified personnel. Visible-light camera images are not equivalent to infrared thermal images.",
            styles["SmallText"]
        )
    ])

    doc.build(story)
    output.seek(0)
    return output.getvalue()


# ============================================================
# WELCOME / ENTRY SCREEN
# ============================================================

if not st.session_state.entered_dashboard:
    st.markdown("""
    <div class="brand-hero">
        <div class="sun">☀️</div>
        <h1>Solar<span>Vision</span> AI</h1>
        <p>INTELLIGENT SOLAR PANEL INSPECTION SYSTEM</p>
    </div>
    """, unsafe_allow_html=True)

    st.image(
        SOLAR_IMAGES["overview"],
        use_container_width=True,
        caption="AI-assisted inspection for solar panel thermal imagery"
    )
    st.markdown("""
    <div class="welcome-panel">
        <h2>See beyond the surface.</h2>
        <p>
        Detect and localize selected thermal anomalies with YOLO11n,
        classify thermal images into 12 categories with MobileNetV3-Small,
        and explore model results with the SolarVision AI Copilot.
        </p>
    </div>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.4, 1])
    with center:
        if st.button("ENTER SOLARVISION AI  →", use_container_width=True):
            st.session_state.entered_dashboard = True
            st.rerun()
    st.caption("Use infrared thermal images for meaningful model analysis. A standard webcam is not a thermal camera.")
    st.stop()

# ============================================================
# JSON REPORT GENERATION
# ============================================================

def create_report(inspection):
    report = {
        "application": "SolarVision AI",
        "report_generated": datetime.datetime.now().isoformat(),
        "inspection": inspection
    }

    return json.dumps(report, indent=4)
# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sun">☀️</div>
        <h2>SolarVision AI</h2>
        <p>INTELLIGENT SOLAR INSPECTION</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "New Inspection",
            "AI Copilot",
            "Model Insights",
            "Inspection History"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### System Status")
    st.success("Dashboard Active")
    st.caption(f"Processing device: {DEVICE}")
    st.caption("YOLO11n + MobileNetV3-Small")
    st.markdown("---")
    st.caption("Deep Learning • Computer Vision • Generative AI")


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    show_banner(
        SOLAR_IMAGES["overview"],
        "Intelligent Solar Inspection",
        "AI-powered thermal defect detection, classification and maintenance assistance."
    )

    st.markdown(
        '<div class="hero-title" style="font-size:52px;">SolarVision AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="hero-subtitle">A computer vision platform designed to support solar panel inspection using deep learning.</div>',
        unsafe_allow_html=True
    )

    total_inspections = len(st.session_state.history)
    total_detections = sum(
        len(item["detections"])
        for item in st.session_state.history
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card("Total Inspections", total_inspections, "Inspections in this session")

    with col2:
        metric_card("Detected Objects", total_detections, "YOLO detection results")

    with col3:
        metric_card("CNN Categories", "12", "Thermal anomaly categories")

    st.markdown("<br>", unsafe_allow_html=True)

    section_heading(
        "How SolarVision AI Works",
        "Two deep learning models work together to provide complementary analysis."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>01 | YOLO11n Object Detection</h3>
            <p>Detects and localizes diode and hotspot regions in infrared solar panel images using bounding boxes.</p>
            <p><b>Output:</b> Defect category, confidence and location.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>02 | MobileNetV3-Small Classification</h3>
            <p>Classifies an infrared image into one of twelve thermal anomaly categories.</p>
            <p><b>Output:</b> Predicted category and class probabilities.</p>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>03 | GenAI Assistant</h3>
            <p>Gemini explains model predictions and provides inspection guidance based on available results.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>04 | Inspection Analytics</h3>
            <p>Review detection outputs, classification results, confidence values and downloadable reports.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.info("Select New Inspection from the sidebar to analyse an infrared image.")


# ============================================================
# PAGE 2 — NEW INSPECTION
# ============================================================

elif page == "New Inspection":

    show_banner(
        SOLAR_IMAGES["inspection"],
        "Solar Panel Inspection",
        "Upload an infrared image or capture one using your camera."
    )

    section_heading(
        "New Thermal Inspection",
        "Both models analyse the supplied image independently."
    )

    input_method = st.radio(
        "Select image input method",
        ["Upload Image", "Choose Sample Image", "Capture Using Camera"],
        horizontal=True
    )

    uploaded_image = None
    image_source = "Uploaded image"
    sample_folders = [
        os.path.join(BASE_DIR, "sample_images"),
        os.path.join(BASE_DIR, "dataset", "test", "images"),
        os.path.join(BASE_DIR, "dataset", "valid", "images"),
        os.path.join(BASE_DIR, "dataset", "train", "images"),
        os.path.join(BASE_DIR, "data", "test", "images"),
        os.path.join(BASE_DIR, "data", "valid", "images")
    ]

    if input_method == "Upload Image":
        uploaded_file = st.file_uploader(
            "Choose an infrared solar panel image from your computer",
            type=["jpg", "jpeg", "png"],
            help="Select a thermal/infrared image. Visible-light photos are not equivalent."
        )
        if uploaded_file:
            uploaded_image = Image.open(uploaded_file).convert("RGB")
            image_source = uploaded_file.name

    elif input_method == "Choose Sample Image":
        sample_files = []
        for folder in sample_folders:
            if os.path.isdir(folder):
                for root, _, files in os.walk(folder):
                    for filename in files:
                        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                            sample_files.append(os.path.join(root, filename))
                    if len(sample_files) >= 150:
                        break
            if len(sample_files) >= 150:
                break

        if sample_files:
            sample_files = sorted(set(sample_files))
            selected_sample = st.selectbox(
                "Select a local dataset/sample image",
                sample_files,
                format_func=lambda path: os.path.relpath(path, BASE_DIR)
            )
            if selected_sample:
                uploaded_image = Image.open(selected_sample).convert("RGB")
                image_source = os.path.relpath(selected_sample, BASE_DIR)
        else:
            st.warning(
                "No local sample images found. Create a 'sample_images' folder "
                "beside app.py and place JPG/PNG images inside it, or select "
                "an existing dataset folder under dataset/test/images, "
                "dataset/valid/images or dataset/train/images."
            )

    else:
        camera_file = st.camera_input(
            "Capture an image using your camera"
        )
        if camera_file:
            uploaded_image = Image.open(camera_file).convert("RGB")
            image_source = "Webcam capture (visible-light; not thermal)"


    if uploaded_image is not None:

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Original Image")
            st.image(uploaded_image, use_container_width=True)

        with col2:
            st.markdown("### Image Information")
            st.write(f"Width: {uploaded_image.width} pixels")
            st.write(f"Height: {uploaded_image.height} pixels")
            st.write("Format: RGB")

            st.info(
                "For meaningful thermal analysis, use an infrared "
                "solar panel image. Ordinary visible-light camera "
                "images are not a substitute for thermal imagery."
            )

        if st.button("Run AI Inspection", use_container_width=True):

            try:
                with st.spinner("Loading deep learning models..."):
                    yolo_model = load_yolo()
                    cnn_model = load_cnn()

                with st.spinner("Running YOLO11n object detection..."):
                    annotated_image, detections = detect_defects(
                        uploaded_image,
                        yolo_model
                    )

                with st.spinner("Running MobileNetV3 classification..."):
                    predicted_class, cnn_confidence, probabilities = (
                        classify_thermal_image(
                            uploaded_image,
                            cnn_model
                        )
                    )

                timestamp = datetime.datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                inspection = {
                    "inspection_id": "SV-" + uuid.uuid4().hex[:8].upper(),
                    "image_source": image_source,
                    "timestamp": timestamp,
                    "image_size": {
                        "width": uploaded_image.width,
                        "height": uploaded_image.height
                    },
                    "detections": detections,
                    "cnn_prediction": predicted_class,
                    "cnn_confidence": round(cnn_confidence, 4),
                    "cnn_probabilities": {
                        name: round(float(prob), 4)
                        for name, prob in probabilities
                    }
                }

                st.session_state.latest_inspection = {
                    "data": inspection,
                    "original_image": uploaded_image.copy(),
                    "annotated_image": annotated_image,
                    "ai_recommendation": ""
                }

                st.session_state.history.append(inspection)

                st.success("Inspection completed successfully!")
                st.rerun()

            except Exception as e:
                st.error(f"Inspection failed: {str(e)}")

    if st.session_state.latest_inspection is not None:

        result = st.session_state.latest_inspection
        inspection = result["data"]

        st.markdown("---")

        section_heading(
            "Inspection Results",
            "Results generated by the trained deep learning models."
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### YOLO11n Detection")

            st.image(
                result["annotated_image"],
                caption="Annotated image with detected bounding boxes",
                use_container_width=True
            )

            if inspection["detections"]:
                detection_df = pd.DataFrame(inspection["detections"])

                st.dataframe(
                    detection_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(
                    "No detections above the configured confidence "
                    "threshold of 0.25."
                )

        with col2:
            st.markdown("### MobileNetV3 Classification")

            st.success(
                f"Predicted Category: {inspection['cnn_prediction']}"
            )

            st.metric(
                "Classification Confidence",
                f"{inspection['cnn_confidence'] * 100:.2f}%"
            )

            probability_df = pd.DataFrame(
                inspection["cnn_probabilities"].items(),
                columns=["Category", "Probability"]
            )

            probability_df["Probability"] *= 100

            probability_df = probability_df.sort_values(
                "Probability",
                ascending=False
            )

            st.bar_chart(probability_df.set_index("Category"))

        st.markdown("---")
        st.markdown("### Download Inspection Report")

        try:
            pdf_bytes = create_pdf_report(result)
            st.download_button(
                label="📄 Download Inspection Report (PDF)",
                data=pdf_bytes,
                file_name=f"SolarVision_{inspection.get('inspection_id', 'report')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as pdf_error:
            st.error(f"Could not create PDF report: {pdf_error}")
            st.info("Install the PDF dependency with: pip install reportlab")

        report_json = create_report(inspection)
        st.download_button(
            label="Download Raw Results (JSON)",
            data=report_json,
            file_name="solarvision_inspection_results.json",
            mime="application/json"
        )


# ============================================================
# PAGE 3 — AI COPILOT
# ============================================================

elif page == "AI Copilot":

    show_banner(
        SOLAR_IMAGES["copilot"],
        "SolarVision AI Copilot",
        "Ask questions about your inspection results and thermal anomaly predictions."
    )

    section_heading(
        "AI-Powered Inspection Assistant",
        "Gemini explains the available model results and suggests appropriate follow-up checks."
    )

    if st.session_state.latest_inspection is None:

        st.info(
            "Run an inspection first. The AI Copilot uses the latest "
            "inspection results as its context."
        )

    else:

        inspection = st.session_state.latest_inspection["data"]

        st.markdown("### Current Inspection Context")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("CNN Classification", inspection["cnn_prediction"])

        with col2:
            st.metric("YOLO Detections", len(inspection["detections"]))

        st.markdown("---")
        st.markdown("### Ask SolarVision AI")

        for message in st.session_state.copilot_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask about the detected defects or classification..."
        )

        if question:

            st.session_state.copilot_messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Analysing inspection context..."):
                    answer = get_gemini_response(
                        question,
                        inspection
                    )
                    st.session_state.latest_inspection["ai_recommendation"] = answer

                    st.markdown(answer)

            st.session_state.copilot_messages.append({
                "role": "assistant",
                "content": answer
            })

        if st.button("Clear Chat"):
            st.session_state.copilot_messages = []
            st.rerun()


# ============================================================
# PAGE 4 — MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":

    show_banner(
        SOLAR_IMAGES["insights"],
        "Deep Learning Model Insights",
        "Explore the architectures, outputs and training information behind SolarVision AI."
    )

    section_heading(
        "Model Architecture",
        "The application uses two independently trained models."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>YOLO11n</h3>
            <p><b>Type:</b> Object Detection</p>
            <p><b>Framework:</b> Ultralytics</p>
            <p><b>Architecture:</b> YOLO11 Nano</p>
            <p><b>Classes:</b> Diode, Hotspot</p>
            <p><b>Input:</b> Infrared solar panel image</p>
            <p><b>Output:</b> Bounding boxes and confidence scores</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>MobileNetV3-Small</h3>
            <p><b>Type:</b> Image Classification</p>
            <p><b>Framework:</b> PyTorch</p>
            <p><b>Architecture:</b> MobileNetV3-Small</p>
            <p><b>Classes:</b> 12 thermal anomaly categories</p>
            <p><b>Input:</b> Infrared module image</p>
            <p><b>Output:</b> Predicted class and probabilities</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    section_heading(
        "CNN Classification Categories",
        "The classifier predicts one image-level category from twelve classes."
    )

    class_descriptions = {
        "Cell": "Thermal anomaly associated with an individual solar cell.",
        "Cell-Multi": "Thermal anomaly involving multiple cells.",
        "Cracking": "Crack-related thermal anomaly.",
        "Diode": "Thermal anomaly associated with a diode.",
        "Diode-Multi": "Multiple diode-related thermal anomalies.",
        "Hot-Spot": "Localized hot region.",
        "Hot-Spot-Multi": "Multiple localized hot regions.",
        "No-Anomaly": "Image labelled as having no anomaly in the dataset.",
        "Offline-Module": "Module-related offline anomaly category.",
        "Shadowing": "Thermal anomaly associated with shadowing.",
        "Soiling": "Thermal anomaly associated with surface soiling.",
        "Vegetation": "Vegetation-related anomaly category."
    }

    category_df = pd.DataFrame({
        "Category": CLASS_NAMES,
        "Description": [
            class_descriptions[name] for name in CLASS_NAMES
        ]
    })

    st.dataframe(
        category_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.markdown("### Training Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "CNN Validation Accuracy",
            "80.97%",
            "Best validation accuracy at epoch 11"
        )

    with col2:
        metric_card("Training Epochs", "12", "CNN training")

    with col3:
        metric_card("CNN Input Size", "96 × 160", "Height × width")

    st.warning(
        "80.97% is the best validation accuracy recorded during "
        "training. It is not an independent test-set accuracy."
    )

    st.markdown("---")
    st.markdown("### Important Model Limitations")

    st.markdown("""
    - YOLO11n localizes only the two trained object classes: diode and hotspot.
    - MobileNetV3-Small performs image-level classification across twelve categories.
    - The CNN does not generate bounding boxes.
    - The two models use their own datasets and predictions; their outputs are not paired labels.
    - Model confidence is not a measurement of physical defect severity.
    - Visible-light camera images are not equivalent to thermal infrared images.
    """)


# ============================================================
# PAGE 5 — INSPECTION HISTORY
# ============================================================

elif page == "Inspection History":

    show_banner(
        SOLAR_IMAGES["history"],
        "Inspection History & Analytics",
        "Review the inspection results generated during your current application session."
    )

    section_heading(
        "Inspection Records",
        "Your inspection history is maintained in the current Streamlit session."
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No inspection records available yet. Run your first inspection."
        )

    else:

        history_df = pd.DataFrame([
            {
                "Timestamp": item["timestamp"],
                "CNN Prediction": item["cnn_prediction"],
                "CNN Confidence": f"{item['cnn_confidence'] * 100:.2f}%",
                "YOLO Detections": len(item["detections"])
            }
            for item in history
        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Classification Distribution")
            class_counts = history_df["CNN Prediction"].value_counts()
            st.bar_chart(class_counts)

        with col2:
            st.markdown("### Detection Count")
            detection_counts = history_df[
                ["Timestamp", "YOLO Detections"]
            ].set_index("Timestamp")

            st.bar_chart(detection_counts)

        all_history_json = json.dumps(history, indent=4)

        st.download_button(
            "Download Complete History (JSON)",
            data=all_history_json,
            file_name="solarvision_inspection_history.json",
            mime="application/json"
        )

        st.caption(
            "History is stored in Streamlit session state. "
            "It may not persist after a session ends or the application restarts."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    padding:15px;
    color:#64748b;
    font-size:12px;
">
    ☀️ SolarVision AI | Intelligent Solar Inspection<br>
    Deep Learning • Computer Vision • Generative AI
</div>
""", unsafe_allow_html=True)