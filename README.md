🩸 End-to-End Blood Cell Analysis & AI Diagnostic Assistant
Python PyTorch YOLOv8 Streamlit Groq

An end-to-end computer vision and generative AI pipeline for automated blood cell detection, classification, and medical report generation.

This project was built to assist medical professionals by automating the tedious process of counting and classifying white blood cells (WBCs) and providing an instant, AI-generated diagnostic summary based on the results.

🚀 Key Features
🔍 Object Detection: Utilizes a custom-trained YOLOv8 model to accurately detect and draw bounding boxes around White Blood Cells in microscopic blood sample images.
🧪 Image Classification: Employs a ResNet18 Convolutional Neural Network (CNN) built with PyTorch to classify detected cells into four distinct categories: Neutrophil, Eosinophil, Monocyte, and Lymphocyte.
🤖 Generative AI Diagnostics: Integrates the Groq API (running LLaMA 3.1 8B) to instantly read the cell counts and generate a professional, context-aware medical summary for the doctor.
📊 Interactive Dashboard: A premium, responsive UI built with Streamlit, featuring custom CSS styling, data visualization, and an intuitive 3-step pipeline.
🧠 Architecture Workflow
Input: User uploads a microscopic blood sample image via the UI.
Detection (YOLOv8): The image passes through the detection model to locate all WBCs.
Cropping & Classification (ResNet18): Each detected cell is cropped and passed to the classifier to determine its specific cell type.
Aggregation: The system aggregates the total counts for each cell type.
LLM Inference (Groq): The counts are structured into a prompt and sent to the LLaMA model to generate a medical hypothesis/summary.
Output: The user is presented with the annotated image, statistical charts, and the AI-generated medical report.
🛠️ Tech Stack
Computer Vision: YOLOv8, PyTorch, Torchvision, OpenCV, PIL
Generative AI: Groq API (LLaMA-3.1)
Frontend / UI: Streamlit, Custom CSS
Environment / Security: Python-dotenv
⚙️ Installation & Setup
Clone the repository:

git clone https://github.com/MrMazen101/Projects.git
cd Projects/cv/3
Install dependencies:

pip install torch torchvision ultralytics streamlit groq python-dotenv pillow
Set up Environment Variables: Create an app.env file inside the groq/ directory and add your Groq API key:

groq_api=gsk_YOUR_API_KEY_HERE
Run the Application:

streamlit run app.py
