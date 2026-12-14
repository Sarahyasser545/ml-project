# GUI – Streamlit Application

## Overview

This folder contains the Streamlit GUI application that connects the three Machine Learning tasks.

The application allows users to interact with the trained models through a simple graphical interface without needing to run the training notebooks.

---

## Requirements

Before running the GUI, install the project dependencies from the root directory:

```bash
pip install -r requirements.txt
```

Make sure that all required model files are available inside the `models` directory.

### Important Compatibility Note

The saved Part A models contain scikit-learn version metadata 1.9.1, while Part C models contain version metadata 1.6.1.

The current requirements file specifies version 1.6.1.

Since loading models across different scikit-learn versions is not guaranteed to work, test all model files in the final environment before running the application.

---

## How to Run the GUI

Open a terminal in the project root directory and execute:

```bash
python -m streamlit run gui/app.py
```

The application will open in your browser.

---

## Application Features

The GUI consists of three main tabs:

### 1. Numbers – Used Car Price Prediction

This tab allows users to enter used-car information, such as:

- Model year
- Mileage
- Horsepower
- Engine size
- Car brand
- Fuel type
- Transmission
- Other vehicle features

After entering the required information, the application displays predictions from:

- Linear Regression
- KNN Regressor
- Voting Regressor

The application converts the model year into vehicle age using the saved reference year:

```python
age = 2025 - model_year
```

It then applies the saved preprocessing object before passing the input to the trained models.

The predicted log-price is converted back to the original price scale.

### 2. Image – Flower Classification

This tab allows users to upload a flower image.

Supported image formats:
- JPG
- JPEG
- PNG

The application classifies the uploaded image into one of three categories:

- Daisy
- Sunflower
- Tulip

The predictions are generated using:

- Logistic Regression
- KNN
- K-Means
- Hybrid Ensemble

The application extracts the required image features and uses the saved feature transformation objects and trained models.

### 3. Text – SMS Spam Classification

This tab allows users to enter an SMS message.

The application processes the message using the same text-cleaning steps used during training.

The saved TF-IDF vectorizer transforms the message into numerical features.

The trained models then classify the message as:

- Ham
- Spam

The predictions are generated using:

- Logistic Regression
- Linear SVM

---

## Model Files

The GUI loads its trained models and preprocessing objects from:

```text
models/
├── part A/
├── Part B/
└── Part_c/
```

Do not rename or move these files unless the corresponding paths in the GUI code are updated.

---

## Troubleshooting

### ModuleNotFoundError
Make sure the virtual environment is activated and all project dependencies are installed.

### Model Loading Errors
Check the installed scikit-learn version and the version used when the model was saved.

### Image Prediction Errors
Make sure all required image models and feature extraction dependencies are installed.

### Missing Model Files
Check that the required files exist in the correct subfolders inside `models`.

### Streamlit Command Not Found
Install the project requirements and run the command again from the project root directory.

---

## Important

The GUI uses saved models and preprocessing objects. Model training and evaluation are performed separately in the project notebooks.
