# Machine Learning Project
## Regression, Image Classification, and Text Classification

This project implements three machine learning tasks and combines them into one Streamlit application:

- **Part A – Numerical Data:** Used Car Price Prediction.
- **Part B – Image Data:** Flower Image Classification.
- **Part C – Text Data:** SMS Spam Classification.

The project includes data preprocessing, feature extraction, model training, hyperparameter tuning, evaluation, and a graphical user interface (GUI) that uses the saved trained models to make predictions.

---

## 1. Project Structure

```text
ml-project-main/
│
├── gui/
│   ├── app.py
│   ├── img_features.py
│   ├── num_features.py
│   └── txt_features.py
│
├── models/
│   ├── part A/
│   ├── Part B/
│   └── Part_c/
│
├── part_a_numerical/
│   ├── part_a_numerical.ipynb
│   ├── part_a_numerical_full_.ipynb
│   └── used_cars.csv
│
├── part_b_images/
│   ├── Image Classifcation.ipynb
│   └── Image_Classifcation__modeling&evaluation.ipynb
│
├── part_c_text/
│   ├── Part_c_preprocessing(2).ipynb
│   ├── Part_c (2).ipynb
│   └── spam.csv
│
├── report/
│
├── requirements.txt
└── README.md
```

---

## 2. Requirements

### Python Version

**Python 3.12.x is required to run this project.**

Please use Python 3.12 when creating the environment and installing the project dependencies.

### Install Dependencies

First, clone or download the project repository and open a terminal in the project root directory.

Create virtual environment using Python 3.12:

```bash
py -3.12 -m venv venv
```

Activate virtual environment:

```bash
.\venv\Scripts\Activate.ps1
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run Streamlit GUI:
```bash
python -m streamlit run gui/app.py
```

The dependencies include NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Scikit-image, OpenCV, Pillow, Joblib, KaggleHub, and Streamlit.

---

## 3. Datasets

### Part A – Used Car Price Prediction

The used car dataset is provided in the project:

```text
part_a_numerical/used_cars.csv
```

### Part B – Flowers Recognition

The Flowers Recognition dataset is available on Kaggle:

**Dataset link:**  
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

The dataset is downloaded automatically using `kagglehub` when the image preprocessing notebook is executed.

The dataset is not included in this repository.

### Part C – SMS Spam Classification

The SMS Spam dataset is provided in the project:

```text
part_c_text/spam.csv
```

---

## 4. Running the Notebooks

Run the notebooks using Jupyter Notebook or JupyterLab after installing the requirements.

Make sure to use the correct project folder as the working directory when running each notebook, so the relative dataset paths work correctly.

### Part A – Numerical Regression

Folder:

```text
part_a_numerical/
```

Notebooks:

1. `part_a_numerical.ipynb` – Data loading, cleaning, preprocessing, and preparation.
2. `part_a_numerical_full_.ipynb` – Full numerical project notebook.

The dataset `used_cars.csv` is located in the same folder.

### Part B – Image Classification

Folder:

```text
part_b_images/
```

Run the notebooks in this order:

1. `Image Classifcation.ipynb` – Image dataset loading, preprocessing, and feature extraction.
2. `Image_Classifcation__modeling&evaluation.ipynb` – Model training, hyperparameter tuning, and evaluation.

The Flowers Recognition dataset is downloaded through KaggleHub during execution.

### Part C – Text Classification

Folder:

```text
part_c_text/
```

Run the notebooks in this order:

1. `Part_c_preprocessing(2).ipynb` – Dataset loading, duplicate removal, and text cleaning.
2. `Part_c (2).ipynb` – TF-IDF feature extraction, model training, hyperparameter tuning, and evaluation.

The dataset `spam.csv` is located in the same folder.

---

## 5. Running the GUI

The project provides a Streamlit application with three tabs:

- **Numbers:** Predicts used car prices using the saved regression models.
- **Image:** Classifies uploaded flower images.
- **Text:** Classifies SMS messages as Ham or Spam.

### Launch the Application

Open a terminal in the project root directory, activate the virtual environment, and run:

```bash
python -m streamlit run gui/app.py
```

Streamlit will open the application in your browser.

### Important Notes

- The GUI loads the previously trained models and saved preprocessing components from the `models/` directory.
- Models are not retrained inside the GUI.
- The saved preprocessors are used to ensure that new inputs receive the same transformations applied during training.
- Keep the project folder structure unchanged so that the GUI can locate the required model files.

---

## 6. Saved Models

All trained models and their required preprocessing components are stored in the `models/` directory.

- **Part A:** Linear Regression, KNN Regressor, Voting Regressor, preprocessing pipeline, metadata, and NumPy implementation parameters.
- **Part B:** Logistic Regression, KNN Classifier, K-Means, cluster mapping, scalers, PCA models, and feature extraction components.
- **Part C:** Logistic Regression, Linear SVM, TF-IDF vectorizer, and metadata.

These saved files allow the GUI to make predictions without repeating the training process.

---

## 7. Evaluation

The project evaluates each task using metrics appropriate to its problem type.

### Part A – Regression

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Predicted vs Actual plots

### Part B – Image Classification

- Accuracy
- Confusion Matrix
- Precision, Recall, and F1-score per class
- Silhouette Score for K-Means

### Part C – Text Classification

- Accuracy
- Confusion Matrix
- Precision, Recall, and F1-score per class

---

## 8. Technologies Used

- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Scikit-image
- OpenCV
- Pillow
- Joblib
- KaggleHub
- Streamlit

---

## 9. Notes

- Use Python 3.12.x for this project.
- Install all dependencies from `requirements.txt` before running the notebooks or GUI.
- Run the notebooks from their appropriate project folders to ensure that dataset paths are resolved correctly.
- The GUI uses saved models and does not perform model training during prediction.
