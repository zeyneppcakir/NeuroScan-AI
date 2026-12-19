# NeuroScan-AI

## Overview

NeuroScan-AI is an academic deep learning project designed to detect intracranial hemorrhage in brain CT images.

The project compares two convolutional neural network architectures, ResNet-18 and MyCNN v3, and integrates model inference into a web-based application.

Developed as part of an undergraduate Deep Learning course at Düzce University, with individual experimentation and collaborative development.

## Features

- Brain CT image classification
- Hemorrhage and non-hemorrhage prediction
- ResNet-18 and MyCNN v3 model comparison
- Prediction confidence visualization
- Model performance evaluation
- Web-based user interface
- REST API integration

## Technologies

- Python
- PyTorch
- FastAPI
- React
- TypeScript
- Vite
- Tailwind CSS
- NumPy
- Matplotlib

## Model Performance

The models were evaluated on a test set of 30 samples.

| Metric | ResNet-18 | MyCNN v3 |
|---|---:|---:|
| Accuracy | 93.33% | 86.67% |
| Sensitivity | 86.67% | 100% |
| Specificity | 100% | 73.33% |
| F1 Score | 92.86% | 88.24% |

These results are preliminary and limited to the experimental test dataset.

### Confusion Matrices

![Confusion Matrices](training_outputs/combined_confusion_matrices_resnet_mycnn.png)

### Training and Validation Accuracy

![Accuracy](training_outputs/combined_train_val_accuracy_resnet_mycnn.png)

### Training and Validation Loss

![Loss](training_outputs/combined_train_val_loss_resnet_mycnn.png)

## Project Structure

```text
NeuroScan-AI/
├── training/
├── training_outputs/
├── web/
├── api_server.py
├── inference.py
├── class_labels.py
├── mycnn_train.py
├── requirements.txt
└── README.md
```

## Installation

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install frontend dependencies:

```bash
cd web
npm install
```

## Running the Application

Start the backend from the project root:

```bash
python -m uvicorn api_server:app --host 127.0.0.1 --port 8765
```

Start the frontend in a separate terminal:

```bash
cd web
npm run dev
```

Open http://localhost:5173 in your browser.

## Dataset and Model Weights

The dataset and trained model weights are not included in this repository. Compatible model checkpoints must be provided separately to run inference.

## Disclaimer

This project was developed for academic and educational purposes. It is not clinically validated and must not be used for medical diagnosis.
