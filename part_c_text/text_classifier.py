import pandas as pd
import re
import string
from sklearn import svm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.svm import LinearSVC

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', '', text) 
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))

    stop_words = set(ENGLISH_STOP_WORDS)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df = pd.read_csv(r'C:\Users\melha\OneDrive\Desktop\spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

X = df['text']
y = df['label']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=(15/85), random_state=42, stratify=y_temp)

vectorizer = TfidfVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)

X_val_vec = vectorizer.transform(X_val) 
X_test_vec = vectorizer.transform(X_test)

param_grid = {'C': [0.01, 0.1, 1, 10]}

print("Training Logistic Regression model...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr_cv = GridSearchCV(lr, param_grid, cv = 3)
lr_cv.fit(X_train_vec, y_train) 

best_lr = lr_cv.best_estimator_
print(f"Best LR C-value: {best_lr.C}\n")

print("Training Linear SVM...")
svm = LinearSVC(max_iter=1000, random_state=42)
svm_cv = GridSearchCV(svm, param_grid, cv = 3)
svm_cv.fit(X_train_vec, y_train)

best_svm = svm_cv.best_estimator_
print(f"Best SVM C-value: {best_svm.C}\n")

final_model = {"logistic_regression": best_lr, "linear_svm": best_svm}

for model_name, model in final_model.items():
    print(f"{model_name}...")

    predictions = model.predict(X_test_vec)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}\n")
    print("confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nclassification report:")
    print(classification_report(y_test, predictions))