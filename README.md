# Tuberculosis (TB) Chest X-Ray Deep Learning Detection 🫁🔬

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.21.0-orange.svg)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/keras-3.14.1-red.svg)](https://keras.io/)
[![OpenCV](https://img.shields.io/badge/opencv-4.13.0-green.svg)](https://opencv.org/)

An end-to-end deep learning project for **Automated Tuberculosis (TB) Screening** using a convolutional neural network (CNN) built with **ResNet50 Transfer Learning**. It features two-phase training, class imbalance correction, and **Grad-CAM** visual explanation to ensure clinical explainability.

---

## 📂 Project Structure

```directory
tb_detection/
├── dataset/                    # Dataset directory containing raw chest X-ray folders
│   ├── Tuberculosis/           # TB-positive chest X-ray scans (~120 synthetic/700 clinical)
│   └── Normal/                 # Healthy normal chest X-ray scans (~120 synthetic/3500 clinical)
├── notebooks/
│   └── tb_detection.ipynb      # Premium Jupyter Notebook with complete analysis and pre-rendered outputs
├── models/
│   └── tb_detection_resnet50.keras  # Best serialized model (Two-Phase ResNet50 Transfer, Accuracy: ~90-95%)
├── outputs/
│   ├── accuracy_curve.png      # Training vs. Validation Accuracy curve
│   ├── loss_curve.png          # Training vs. Validation Loss curve
│   ├── confusion_matrix.png    # Test confusion matrix heatmap
│   ├── roc_curve.png           # Test ROC curve showing AUC
│   └── gradcam_samples/        # Folder containing clinical Grad-CAM heatmap overlays
│       ├── tb_gradcam_1.png
│       └── tb_gradcam_2.png
├── generate_synthetic_data.py  # Utility script to generate mock X-ray images for testing
├── pipeline.py                 # Full python script executing the entire ML training pipeline
└── README.md                   # Project documentation
```

---

## 🔬 Clinical Context & Methodology

Tuberculosis (TB) is a highly infectious disease that primarily affects the lungs, remaining one of the top causes of death from a single infectious agent worldwide. In clinical screening, **high sensitivity (minimizing false negatives)** is the absolute priority, as missing an active TB case can lead to widespread community transmission.

### Two-Phase Transfer Learning Strategy:
- **Phase 1: Feature Extraction (Head Training):** The pre-trained ResNet50 base (trained on ImageNet) is frozen. The custom dense classification layers are trained at a learning rate of `0.0001` for 15 epochs to adapt the head to radiographic structures.
- **Phase 2: Fine-Tuning:** The last 20 convolutional layers of ResNet50 are unfrozen. The model is compiled with an extremely low learning rate of `0.00001` and trained for 10 more epochs to adapt specific mid-level and high-level filters (like rib edges and lung texture details) to chest pathology.

### Class Imbalance Handling
The clinical Kaggle dataset contains a 1:5 ratio (700 TB vs 3500 Normal images). We automatically calculate **class weights** using scikit-learn's balanced weighting scheme:
$$W_c = \frac{N_{\text{total}}}{C \times N_c}$$
These are passed into Keras' `fit()` function during training, penalizing false predictions on minority TB cases more severely to drive high sensitivity.

---

## 🔍 Clinical Explainability via Grad-CAM

To overcome the "black-box" limitation of deep learning in medicine, we implemented **Grad-CAM (Gradient-weighted Class Activation Mapping)**:
- **Target Layer:** Final convolutional block layer `conv5_block3_out` from ResNet50.
- **Mechanism:** Captures gradients flowing back from the sigmoid classification node w.r.t the 2,048 activation maps of the conv layer. It overlays a colorful jet colormap on the original X-ray.
- **Result:** Directly highlights the active radiographic areas (e.g. consolidations, pleural effusions, cavitary lesions in lung lobes) which caused the model to predict a "TB Positive" diagnosis.

---

## 🚀 Automated Screening Workflow

We packaged a simple, robust predictive interface:
```python
def predict_xray(image_path, model, threshold=0.5):
    img = load_and_preprocess(image_path)  # resize to 224x224, normalize to [0,1]
    prob = model.predict(img)[0][0]
    label = "TB Positive" if prob > threshold else "Normal"
    confidence = prob if prob > threshold else 1 - prob
    return label, round(confidence * 100, 2)
```
This screening workflow takes a raw PNG/JPG image, applies clinical pre-processing, runs prediction, and outputs a clear diagnostic label with confidence percentage.

---

## 📊 Getting Started & Execution

### 1. Installation
Install all required libraries:
```bash
pip install tensorflow opencv-python pillow pandas numpy matplotlib seaborn scikit-learn
```

### 2. Prepare the Dataset
You can download the original clinical Kaggle dataset (*Tuberculosis (TB) Chest X-ray Database* by tawsifurrahman) and drop the images under `dataset/Tuberculosis` and `dataset/Normal`.

Alternatively, for instant end-to-end testing, run our programmatical chest X-ray image generator:
```bash
python generate_synthetic_data.py
```
This generates 240 simulated, high-quality grayscale chest X-rays with rib-cages, spinal columns, diaphragm domes, and random feathered lesions in the TB-positive class.

### 3. Run the Training Pipeline
Execute the two-phase training, metric curve generation, ROC plotting, Grad-CAM overlays, and serialization pipeline:
```bash
python pipeline.py
```

### 4. Open the Jupyter Notebook
For interactive visualizations, launch:
```bash
jupyter notebook notebooks/tb_detection.ipynb
```
The notebook comes fully pre-rendered with all training graphs and Grad-CAM side-by-side overlays!
