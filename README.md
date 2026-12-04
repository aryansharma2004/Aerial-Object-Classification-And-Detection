# Aerial Object Classification & Detection (Bird vs Drone)

A deep learning and computer vision solution to classify aerial images into **Bird** or **Drone** using TensorFlow/Keras (Custom CNN + Transfer Learning) and optionally detect/localize objects in real-time using **YOLOv8**, deployed interactively via **Streamlit**.

## Project Structure

```text
Aerial Object Classification & Detection/
├── app.py                              # Streamlit web application
├── configs/
│   └── data.yaml                       # YOLOv8 dataset configuration
├── notebooks/
│   └── aerial_classification_and_detection.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, hyperparameters, constants
│   ├── data_exploration.py             # Dataset inspection & EDA plots
│   ├── data_loader.py                  # [0, 1] normalization, augmentation, class weights
│   ├── models.py                       # Custom CNN & Transfer Learning architectures
│   ├── train_classifier.py             # Training pipeline with EarlyStopping & Checkpoints
│   ├── evaluate.py                     # Test evaluation, confusion matrices, comparison report
│   └── train_yolo.py                   # Optional YOLOv8 training, validation & inference
├── classification_dataset/             # Place your classification dataset here
├── object_detection_Dataset/           # Place your YOLOv8 dataset here
├── models/                             # Saved .keras and .pt model weights
├── reports/                            # EDA summary, training curves, comparison report
├── requirements.txt
└── README.md
```

## Setup

1. **Create & activate a virtual environment** (Python 3.10–3.11 recommended for TensorFlow):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Place the datasets** in the project root:
   - `classification_dataset/` with `train/`, `valid/`, `test/` subfolders (`bird/`, `drone/`)
   - `object_detection_Dataset/` with `train/`, `valid/`, `test/` subfolders (`images/`, `labels/`)

## Usage

### 1. Exploratory Data Analysis (EDA)
```bash
python -m src.data_exploration
```
Generates `reports/eda_summary.md`, `reports/plots/class_distribution.png`, and `reports/plots/sample_images.png`.

### 2. Train Classification Models (Custom CNN + Transfer Learning)
```bash
python -m src.train_classifier --models CustomCNN MobileNetV2 EfficientNetB0 --epochs 25 --fine-tune-epochs 10
```
You can also include `ResNet50` in `--models`. Saves best checkpoints to `models/` and training curves to `reports/plots/`.

### 3. Evaluate & Compare Models
```bash
python -m src.evaluate
```
Generates confusion matrices, `reports/model_comparison.csv`, `reports/model_comparison_report.md`, and copies the top-performing model to `models/best_classifier.keras`.

### 4. (Optional) Train YOLOv8 Object Detection
```bash
python -m src.train_yolo --epochs 30 --imgsz 640 --batch 16
```
Saves best weights to `models/best_yolov8.pt` and sample test predictions to `reports/yolo_predictions/`.

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```
