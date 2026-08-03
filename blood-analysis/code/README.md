# 🩸 End-to-End Blood Cell Analysis & AI Diagnostic Assistant

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Object_Detection-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLaMA_3.1-orange)

An end-to-end computer vision and generative AI pipeline for automated blood cell detection, classification, and medical report generation. 

This project was built to assist medical professionals by automating the tedious process of counting and classifying white blood cells (WBCs) and providing an instant, AI-generated diagnostic summary based on the results.

## 🎥 Live Demo

**[🌐 Click here to view the live Streamlit App Demo!](https://your-app-name.streamlit.app/)**
*(Note to developer: Put your real Streamlit Cloud link in the line above if you deploy it!)*

**App Preview:**
*(Replace the line below with a screenshot or GIF of your app!)*
`![App Demo](screenshot.png)`

## 🧠 System Architecture

The project uses a 3-step architecture combining Computer Vision and a Large Language Model (LLM).

```mermaid
graph TD;
    A[Doctor Uploads Blood Image] -->|Input| B[Streamlit Dashboard];
    
    subgraph Computer Vision Pipeline
    B --> C{YOLOv8 Detection Model};
    C -->|Detects WBCs| D[Crop Cells];
    D --> E{PyTorch ResNet18 Model};
    E -->|Classifies Cell Type| F[Cell Counts];
    end
    
    subgraph Generative AI Pipeline
    F --> G[Groq API / LLaMA 3.1];
    G -->|Generates Insight| H[Professional Medical Report];
    end
    
    H -->|Output| B;
```

1.  **Input:** User uploads a microscopic blood sample image via the UI.
2.  **Detection (YOLOv8):** The image passes through the detection model to locate all White Blood Cells.
3.  **Cropping & Classification (ResNet18):** Each detected cell is cropped and passed to the classifier to determine its specific cell type (Neutrophil, Eosinophil, Monocyte, and Lymphocyte).
4.  **Generative AI Diagnostics (Groq):** The aggregated cell counts are sent to the LLaMA model to generate a professional medical summary.
5.  **Output:** The user is presented with the annotated image, statistical charts, and the AI report.

## 🚀 Key Features

*   **🔍 Object Detection:** Custom-trained **YOLOv8** model to accurately detect and draw bounding boxes around WBCs.
*   **🧪 Image Classification:** **ResNet18** Convolutional Neural Network (CNN) built with PyTorch.
*   **🤖 Smart Reports:** Integrates the **Groq API** (running LLaMA 3.1 8B) to instantly read the cell counts and generate context-aware medical notes.
*   **📊 Interactive Dashboard:** A premium, responsive UI built with **Streamlit**, featuring custom CSS styling and data visualization.

## 🛠️ Tech Stack

*   **Computer Vision:** YOLOv8, PyTorch, Torchvision, OpenCV, PIL
*   **Generative AI:** Groq API (LLaMA-3.1)
*   **Frontend / UI:** Streamlit, Custom CSS
*   **Environment / Security:** Python-dotenv

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MrMazen101/An-End-to-End-AI-Medical-Assistant-for-Blood-Cell-Analysis-
   cd blood-analysis/code
   ```

2. **Install dependencies:**
   ```bash
   pip install torch torchvision ultralytics streamlit groq python-dotenv pillow
   ```

3. **Set up Environment Variables:**
   Create an `app.env` file inside the `groq/` directory and add your Groq API key:
   ```env
   groq_api=gsk_YOUR_API_KEY_HERE
   ```

4. **Run the Application:**
   ```bash
   streamlit run app.py
   ```
