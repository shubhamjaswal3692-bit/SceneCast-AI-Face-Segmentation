# SceneCast AI — Real-Time Face Segmentation for Movie Cast Identification

An end-to-end Deep Learning and Computer Vision application that segments actor faces from movie scene images using a **MobileNetV2 U-Net** architecture and overlays binary masks and bounding boxes inside an interactive **Streamlit** dashboard.

## Features
- **EDA & Preprocessing (`src/eda.py`)**: Extracts movie scene images and binary face masks, resizes to `256x256`, and generates visual EDA plots.
- **Deep Learning Models (`src/train_models.py`)**: Compares Baseline U-Net, MobileNetV2 U-Net (frozen encoder + custom BCE + Dice Loss), and Fine-Tuned MobileNetV2 U-Net with saved `.h5` weights and `.keras` model artifacts.
- **Streamlit Dashboard (`app.py`)**: Supports movie scene image upload, live webcam capture, confidence threshold control, mask & bounding-box overlays, performance metrics dashboard, and CSV detection log export.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
