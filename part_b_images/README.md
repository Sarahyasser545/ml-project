# 🌸 Flower Classification – Image Processing & Machine Learning

## 📌 Project Overview

This project focuses on flower image classification using Machine Learning techniques.

The project applies image preprocessing and feature extraction techniques to prepare flower images for classification.

The main goal is to extract meaningful visual features and use them to classify images into five flower categories.

## 📂 Dataset

The dataset used in this project is **Flowers Recognition**, published by Alexander Mamaev on Kaggle.

**Dataset Link:**  
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

The dataset contains five flower categories:

- Daisy
- Dandelion
- Rose
- Sunflower
- Tulip

## 📥 Dataset Download

The dataset is downloaded automatically using KaggleHub when running the notebook.

There is no need to manually download or upload the dataset.

The notebook checks the dataset location and downloads it if it is not already available.

### Automatic Download

```python
!pip install -q kagglehub

import kagglehub
from pathlib import Path

DATASET_ID = "alxmamaev/flowers-recognition"

dataset_dir = Path(
    kagglehub.dataset_download(DATASET_ID)
)

flower_dir = next(
    (p for p in dataset_dir.rglob("flowers") if p.is_dir()),
    None
)

if flower_dir is None:
    raise FileNotFoundError("Flowers folder not found!")

print("Dataset downloaded successfully!")
print("Dataset path:", flower_dir)
```

## 🛠️ Data Preprocessing

The project applies the following preprocessing steps:

1. Loading flower images from the dataset.
2. Organizing images into their respective categories.
3. Converting images into RGB format.
4. Resizing images to 64 × 64 pixels.
5. Normalizing pixel values to the range [0, 1].
6. Handling corrupted or unreadable images.
7. Converting images and labels into NumPy arrays.

## 🔍 Feature Extraction

Two main feature extraction techniques are used:

- **HOG (Histogram of Oriented Gradients):** Extracts shape and edge information from images.
- **Color Histogram:** Extracts color distribution information from images.

The extracted features are also combined to create a third feature set.

## 📊 Data Splitting

The dataset is divided into three subsets:

- Training Set (70%)
- Validation Set (15%)
- Testing Set (15%)

Stratified splitting is used to preserve class distribution across the subsets.

## ⚙️ Feature Scaling

StandardScaler is applied separately to each feature set.

The scaler is fitted on the training data only and then applied to the validation and testing data.

## 💻 Technologies & Libraries

- Python
- NumPy
- Pandas
- Pillow (PIL)
- OpenCV
- Scikit-learn
- Scikit-image
- KaggleHub

## 🚀 How to Run the Project

1. Clone or download this repository.
2. Open the notebook using Google Colab or Jupyter Notebook.
3. Install the required libraries.
4. Run the notebook cells in order.
5. The dataset will be downloaded automatically when needed.
6. Continue with preprocessing and feature extraction.

## 👥 Team Project

Developed as part of a Machine Learning project.

## 📚 Dataset Attribution

Dataset: Flowers Recognition  
Author: Alexander Mamaev  
Source: Kaggle  
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
