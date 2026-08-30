# Transparent CNN Image Prediction and Feature Extraction Visualization

A research-grade Explainable AI (XAI) web application built with **Streamlit**, **TensorFlow / Keras**, **OpenCV**, and **Plotly** for exploring the internal mechanics of Convolutional Neural Networks (CNNs).

---

## 🌟 Overview & Core Objective

The purpose of this application is to make the black-box nature of deep Convolutional Neural Networks transparent. When a user uploads an image, the application visually details every single stage of the computational pipeline:

1. **Step 1: Input Image Inspection** — View original image, dimensions $(W \times H)$, color mode, and format.
2. **Step 2: Image Preprocessing** — Step-by-step transformation: `Original → Resize (224×224) → Normalize → Batch Tensor (1, 224, 224, 3)`.
3. **Step 3: CNN Layer-by-Layer Processing** — Interactive exploration of all convolutional layers with live feature map extraction and tensor shape inspection.
4. **Step 4: Hierarchical Feature Extraction** — Visual comparison across **Early** (edges/lines/corners), **Middle** (textures/motifs/shapes), and **Deep** (abstract semantic visual representations) convolutional layers.
5. **Step 5: CNN Prediction & Softmax Probabilities** — Top-1 predicted class with confidence %, plus interactive horizontal probability distribution for all top-ranked classes.
6. **Step 6: Explainable AI with Grad-CAM** — Side-by-side comparison: *Original Image | Grad-CAM Heatmap | Superimposed Overlay* showing spatial attribution.
7. **Step 7: Decision Synthesis** — Automated natural language diagnostic report explaining why the model predicted the target class without anthropomorphic language.

---

## 🛠️ Technology Stack (100% Local)

- **Frontend & Dashboard:** Streamlit, Custom Dark UI Glassmorphic Styling, Plotly
- **Deep Learning Engine:** TensorFlow 2.x / Keras (ImageNet-pretrained `MobileNetV2`, `ResNet50`, `VGG16`)
- **Computer Vision & Image Processing:** OpenCV, Pillow, NumPy, Matplotlib, scikit-learn
- **Zero Cloud APIs:** Runs 100% locally on CPU or GPU.

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Application
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 📂 Project Structure

```
├── app.py                  # Main Streamlit interactive dashboard
├── predict.py              # Model loader, preprocessing, inference & top-k decoding
├── feature_extraction.py   # Layer introspection, intermediate activations & feature map grids
├── gradcam.py              # Mathematical Grad-CAM calculation & heatmap overlay generation
├── dll_setup.py            # Windows MSVC runtime helper
├── test_pipeline.py        # Automated end-to-end unit and integration test
├── download_real_samples.py# Script to fetch sample test images
├── samples/                # Curated sample images (Cat, Dog, Sports Car, Elephant, Coffee Mug)
├── requirements.txt        # Python package dependencies
└── README.md               # Documentation and project manual
```
