# 🔥 Smoke Color Detection & Chemical Threat Analysis System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An intelligent Deep Learning (CNN) vision system designed to classify smoke colors from images and immediately map them to potential chemical composition, hazard danger levels, health risks, and recommended emergency response protocols.

---

## 📌 Features

- **Multi-Class Smoke Color Classification**: Detects 5 smoke color categories: `white`, `black`, `red`, `blue`, and `green`.
- **Chemical Threat Assessment**: Instant lookup matrix for chemical composition, danger level (0–4), description, and safety action.
- **Deep Convolutional Neural Network**: Built with TensorFlow/Keras using data augmentation, Batch Normalization, Dropout, and class weight balancing.
- **Visual Analytics**: Automatically plots confidence distributions (bar charts & pie charts) and epoch metric progress (Loss, Accuracy, Precision, Recall, AUC, Top-3 Accuracy).
- **Interactive CLI & Command Line Support**: Provides both quick single-line CLI commands and an interactive user menu.

---


---

## 📁 Repository Structure

```
ISE/
├── train.py                  # Train the CNN model & save training metrics
├── predict.py                # Perform smoke classification & chemical risk prediction
├── ISE_project.ipynb         # Original Jupyter Notebook
├── requirements.txt          # Python package dependencies
├── .gitignore                # Git ignore configuration
└── README.md                 # Project documentation
```

---


##  Usage

### 1. Training the Model

Organize your dataset inside a folder with subdirectories named after each class:
```
dataset/
├── black/
├── blue/
├── green/
├── red/
└── white/
```

Run the training script:
```bash
python train.py --dataset-path dataset --epochs 20 --batch-size 16
```

#### Training Arguments:
- `--dataset-path`: Path to dataset folder (default: `dataset`).
- `--img-height`: Target image height (default: `256`).
- `--img-width`: Target image width (default: `256`).
- `--batch-size`: Training batch size (default: `16`).
- `--epochs`: Number of training epochs (default: `20`).
- `--model-output`: Output file for trained model (default: `smoke-color-model.h5`).

The script automatically saves the trained model (`smoke-color-model.h5`) and evaluation plot images inside the `plots/` directory.

---

### 2. Predicting Smoke Color & Hazards

#### Command Line Mode:
```bash
python predict.py --image test_images/sample.jpg --model smoke-color-model.h5 --visualize
```

#### Interactive CLI Mode:
Simply run:
```bash
python predict.py
```
Follow the on-screen prompts to input image paths and display hazard analysis.

---

## 📊 Sample Output Format

```text
============================================================
📸 Image: testblack.jpg
🟢 Detected Color: GREEN
🎯 Confidence: 100.00% (High)
📊 Reliability: ✅ Reliable
📃 Description: Highly toxic chlorine gases, immediate health threat
💀 Health Risk: Severe lung damage, chemical burns, death risk
🚨 Action: EMERGENCY EVACUATION - Contact hazmat team immediately
🕒 Timestamp: 2026-08-04 20:15:00
============================================================
```

---

## 🧠 Model Architecture

The model utilizes a custom Convolutional Neural Network (CNN):
- **Convolutional Layers**: 3 Blocks of `Conv2D` (32, 64, 128 filters) with ReLU activations.
- **Normalization & Pooling**: `BatchNormalization` and `MaxPooling2D (2x2)` after each convolution.
- **Regularization**: `Dropout (0.5 and 0.3)` to reduce overfitting.
- **Dense Classifier**: Fully connected layers outputting 5 categorical class probabilities via `Softmax`.
- **Metrics Tracked**: Accuracy, Precision, Recall, AUC, and Top-3 Categorical Accuracy.

---



This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

