import joblib 
import re
import string
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "Part_c"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\d+', ' ', text)

    translator = str.maketrans(
        string.punctuation,
        ' ' * len(string.punctuation)
    )
    text = text.translate(translator)

    stop_words = set(ENGLISH_STOP_WORDS)
    text = ' '.join(
        word for word in text.split()
        if word not in stop_words
    )

    return text


def load_text_models():
    lr_model = joblib.load(MODEL_DIR / "lr_final.joblib")
    svm_model = joblib.load(MODEL_DIR / "svm_final.joblib")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    metadata = joblib.load(MODEL_DIR / "meta.joblib")

    return lr_model, svm_model, vectorizer, metadata


def predict_text(text, lr_model, svm_model, vectorizer):
    cleaned_text = clean_text(text)
    text_vector = vectorizer.transform([cleaned_text])

    lr_prediction = lr_model.predict(text_vector)[0]
    svm_prediction = svm_model.predict(text_vector)[0]

    return lr_prediction, svm_prediction
