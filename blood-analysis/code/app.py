"""
Blood Cell Analysis Dashboard - Streamlit
Tab 1: Object Detection -> Count WBCs in an image
Tab 2: Classification -> Neutrophil / Eosinophil / Monocyte / Lymphocyte
"""

import streamlit as st
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from groq import Groq
from dotenv import dotenv_values
import os

# ============================================================
#  Settings - update these paths to match your project folders
# ============================================================
DETECTION_MODEL_PATH = r"C:\Users\asus\OneDrive\Documents\GitHub\An-End-to-End-AI-Medical-Assistant-for-Blood-Cell-Analysis-\blood-analysis\code\object_detection\runs\detect\runs\wbc_detect_v2\weights\best.pt"
CLASSIFICATION_MODEL_PATH = r"C:\Users\asus\OneDrive\Documents\GitHub\An-End-to-End-AI-Medical-Assistant-for-Blood-Cell-Analysis-\blood-analysis\code\classification\wbc_classifier_resnet18.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="Blood Cell Analysis",
    page_icon="🩸",
    layout="wide"
)

# ============================================================
#  Custom CSS (Premium Buttons)
# ============================================================
st.markdown("""
    <style>
    /* Make the button look modern and professional */
    div.stButton > button:first-child {
        background-color: #005b96 !important;
        color: white !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 10px 24px !important;
        font-weight: bold !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1) !important;
        transition: all 0.3s ease !important;
    }
    /* Make the button lift up when the mouse is over it */
    div.stButton > button:first-child:hover {
        background-color: #004370 !important;
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.2) !important;
        transform: translateY(-2px) !important;
    }
    /* Make the button go down when clicked */
    div.stButton > button:first-child:active {
        transform: translateY(0px) !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1) !important;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
#  Load models (cached so they don't reload every time)
# ============================================================
@st.cache_resource
def load_detection_model():
    try:
        model = YOLO(DETECTION_MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Failed to load Detection model: {e}")
        return None


@st.cache_resource
def load_classification_model():
    try:
        checkpoint = torch.load(CLASSIFICATION_MODEL_PATH, map_location=DEVICE)
        class_names = checkpoint['class_names']

        model = models.resnet18(weights=None)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, len(class_names))
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(DEVICE)
        model.eval()

        return model, class_names
    except Exception as e:
        st.error(f"Failed to load Classification model: {e}")
        return None, None


classification_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225]),
])


# ============================================================
#  Sidebar
# ============================================================
st.sidebar.title("🩸 Blood Cell Analysis")
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Available Tools:**
    - 🔍 Object Detection: count WBC cells in a blood sample image
    - 🧪 Classification: identify the cell type (Neutrophil / Eosinophil / Monocyte / Lymphocyte)
    - ⚡ Full Pipeline: detect + classify every WBC in one shot
    """
)
st.sidebar.markdown("---")
st.sidebar.caption("Built with YOLOv8s + PyTorch ResNet18")

# ============================================================
#  Tabs
# ============================================================
tab1, tab2, tab3 = st.tabs([
    "🔍 Object Detection (WBC Count)",
    "🧪 Classification",
    "⚡ Full Pipeline"
])

# ------------------------------------------------------------
#  Tab 1: Object Detection
# ------------------------------------------------------------
with tab1:
    st.header("Object Detection - Count WBC Cells")
    st.markdown("Upload an image of a blood sample, and bounding boxes will be drawn around each WBC with a count.")

    detection_model = load_detection_model()

    uploaded_file_det = st.file_uploader(
        "Choose an image", type=["png", "jpg", "jpeg", "bmp"], key="detection_upload"
    )

    if uploaded_file_det is not None and detection_model is not None:
        image = Image.open(uploaded_file_det).convert("RGB")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        with st.spinner("Analyzing image..."):
            results = detection_model.predict(
                source=image, conf=0.5, verbose=False
            )
            result = results[0]
            annotated = result.plot()  # numpy array BGR
            annotated_rgb = annotated[:, :, ::-1]  # BGR -> RGB

        with col2:
            st.subheader("Result")
            st.image(annotated_rgb, use_container_width=True)

        num_wbcs = len(result.boxes)
        st.success(f"### WBC Cells Detected: **{num_wbcs}**")

        # Confidence chart for each detected cell
        if num_wbcs > 0:
            confidences = result.boxes.conf.cpu().numpy()
            st.markdown("**Confidence score for each detected cell:**")
            st.bar_chart(confidences)

    elif detection_model is None:
        st.warning("⚠️ Detection model failed to load. Please check the file path.")


# ------------------------------------------------------------
#  Tab 2: Classification
# ------------------------------------------------------------
with tab2:
    st.header("Classification - Identify White Blood Cell Type")
    st.markdown("Upload an image of a single cell, and it will be classified into one of 4 types.")

    classification_model, class_names = load_classification_model()

    uploaded_file_cls = st.file_uploader(
        "Choose an image", type=["png", "jpg", "jpeg", "bmp"], key="classification_upload"
    )

    if uploaded_file_cls is not None and classification_model is not None:
        image = Image.open(uploaded_file_cls).convert("RGB")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with st.spinner("Classifying..."):
            input_tensor = classification_transforms(image).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                outputs = classification_model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                predicted_idx = torch.argmax(probabilities).item()

        predicted_class = class_names[predicted_idx]
        confidence = probabilities[predicted_idx].item() * 100

        with col2:
            st.subheader("Result")
            st.success(f"### Type: **{predicted_class}**")
            st.metric("Confidence", f"{confidence:.1f}%")

            st.markdown("**Probability for each type:**")
            probs_dict = {
                class_names[i]: probabilities[i].item()
                for i in range(len(class_names))
            }
            st.bar_chart(probs_dict)

    elif classification_model is None:
        st.warning("⚠️ Classification model failed to load. Please check the file path.")


# ------------------------------------------------------------
#  Tab 3: Full Pipeline (Detection + Classification combined)
# ------------------------------------------------------------
with tab3:
    st.header("Full Pipeline - Detect & Classify Every Cell")
    st.markdown(
        "Upload a blood sample image. The app will find every WBC cell, "
        "crop it, and classify its type - all in one step."
    )

    if detection_model is None or classification_model is None:
        st.warning("⚠️ Both models must be loaded correctly to use this feature. "
                   "Check the Detection and Classification tabs above for errors.")
    else:
        uploaded_file_pipe = st.file_uploader(
            "Choose an image", type=["png", "jpg", "jpeg", "bmp"], key="pipeline_upload"
        )

        conf_threshold = st.slider(
            "Detection confidence threshold", 0.1, 0.9, 0.5, 0.05
        )

        if uploaded_file_pipe is not None:
            image = Image.open(uploaded_file_pipe).convert("RGB")

            with st.spinner("Step 1/2: Detecting WBC cells..."):
                results = detection_model.predict(
                    source=image, conf=conf_threshold, verbose=False
                )
                result = results[0]
                boxes = result.boxes.xyxy.cpu().numpy()

            if len(boxes) == 0:
                st.warning("No WBC cells were detected in this image. Try lowering the confidence threshold.")
                st.image(image, use_container_width=True)
            else:
                with st.spinner(f"Step 2/2: Classifying {len(boxes)} cell(s)..."):
                    from PIL import ImageDraw

                    annotated_image = image.copy()
                    draw = ImageDraw.Draw(annotated_image)

                    cell_results = []

                    for box in boxes:
                        x1, y1, x2, y2 = [int(v) for v in box]
                        crop = image.crop((x1, y1, x2, y2))

                        input_tensor = classification_transforms(crop).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            outputs = classification_model(input_tensor)
                            probs = torch.softmax(outputs, dim=1)[0]
                            pred_idx = torch.argmax(probs).item()

                        cell_type = class_names[pred_idx]
                        cell_conf = probs[pred_idx].item() * 100
                        cell_results.append({"type": cell_type, "confidence": cell_conf})

                        # Draw box + label on the image
                        draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
                        label = f"{cell_type} {cell_conf:.0f}%"
                        draw.rectangle([x1, y1 - 20, x1 + len(label) * 7, y1], fill="lime")
                        draw.text((x1 + 2, y1 - 18), label, fill="black")

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Original Image")
                    st.image(image, use_container_width=True)
                with col2:
                    st.subheader("Detected & Classified")
                    st.image(annotated_image, use_container_width=True)

                st.success(f"### Total WBC Cells Found: **{len(boxes)}**")

                # Summary table: count of each cell type
                st.markdown("**Breakdown by cell type:**")
                type_counts = {}
                for c in cell_results:
                    type_counts[c["type"]] = type_counts.get(c["type"], 0) + 1
                st.bar_chart(type_counts)

                with st.expander("See details for each detected cell"):
                    for i, c in enumerate(cell_results, 1):
                        st.write(f"Cell {i}: **{c['type']}** ({c['confidence']:.1f}% confidence)")
                
                # --- NEW: AI Doctor Report with Groq ---
                st.markdown("---")
                st.header("🤖 AI Medical Assistant Report")
                
                if st.button("Generate Professional AI Report"):
                    with st.spinner("AI is writing the report..."):
                        try:
                            # Load env and get key safely
                            env_path = os.path.join(os.path.dirname(__file__), "groq", "app.env")
                            env_values = dotenv_values(env_path)
                            my_key = env_values.get('groq_api')
                            
                            if not my_key:
                                st.error("⚠️ API Key not found in groq/app.env. Please make sure it is named 'groq_api'.")
                            else:
                                client = Groq(api_key=my_key)
                                
                                # Format counts into a nice string
                                counts_str = ", ".join([f"{count} {ctype}(s)" for ctype, count in type_counts.items()])
                                if not counts_str:
                                    counts_str = "no cells detected"
                                
                                instructions = (
                                    f"A blood sample analysis shows: {counts_str}. "
                                    "You are an expert medical AI assistant. Write a short, professional medical "
                                    "summary for the doctor explaining what these levels might indicate for the patient's health. "
                                    "Keep it short, clear, and professional."
                                )
                                
                                chat_completion = client.chat.completions.create(
                                    messages=[{"role": "user", "content": instructions}],
                                    model="llama-3.1-8b-instant", 
                                )
                                
                                answer = chat_completion.choices[0].message.content
                                
                                st.success("Report is ready!")
                                st.info(answer)
                        except Exception as e:
                            st.error(f"⚠️ Error generating AI report: {e}")


# ============================================================
#  Footer
# ============================================================
st.markdown("---")
st.caption("Blood Cell Analysis Dashboard | Built with YOLOv8 + PyTorch ResNet18")