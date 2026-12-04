import pandas as pd
import re
import string
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text) 
    text = re.sub(r'\d+', ' ', text)     
    
    translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
    text = text.translate(translator)

    stop_words = set(ENGLISH_STOP_WORDS)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

# [تعديل 1] مسح التكرار المتطابق والمتكرر بـ labels مختلفة قبل التنظيف
dup_before = df.duplicated().sum()
df = df.drop_duplicates()
conflict_before = df.duplicated(subset=['text']).sum()
df = df.drop_duplicates(subset=['text'], keep=False)
print(f"Before cleaning -> Exact duplicates: {dup_before} | Conflicting labels: {conflict_before}")

df['text'] = df['text'].apply(clean_text)

dup_after = df.duplicated(subset=['label', 'text']).sum()
df = df.drop_duplicates(subset=['label', 'text'])
conflict_after = df.duplicated(subset=['text']).sum()
df = df.drop_duplicates(subset=['text'], keep=False)
print(f"After cleaning  -> Exact duplicates: {dup_after} | Conflicting labels: {conflict_after}\n")

df = df[df['text'].str.strip() != '']

print("=== Class Counts ===")
print(df['label'].value_counts())

X = df['text']
y = df['label']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=(15/85), random_state=42, stratify=y_temp)

print("\n=== Splits Sizes ===")
print(f"Train size: {len(X_train)} | {y_train.value_counts().to_dict()}")
print(f"Val size:   {len(X_val)}   | {y_val.value_counts().to_dict()}")
print(f"Test size:  {len(X_test)}  | {y_test.value_counts().to_dict()}")

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val) 
X_test_vec = vectorizer.transform(X_test)

print(f"\nVocabulary Size: {len(vectorizer.vocabulary_)} features\n")

param_grid = [0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50] 

print("Tuning Logistic Regression...")
lr_results = []  # [تعديل 4] تسجيل نتيجة كل C
best_lr_c = None
best_lr_f1 = -1

for c in param_grid:
    lr_temp = LogisticRegression(C=c, max_iter=1000, random_state=42)
    lr_temp.fit(X_train_vec, y_train)
    val_preds = lr_temp.predict(X_val_vec)
    score = f1_score(y_val, val_preds, pos_label='spam')
    
    lr_results.append({'C': c, 'Val_F1': round(score, 4)})
    print(f"  C = {c:<6} -> Validation F1: {score:.4f}")

    if score > best_lr_f1:
        best_lr_f1 = score
        best_lr_c = c

best_lr = LogisticRegression(C=best_lr_c, max_iter=1000, random_state=42)
best_lr.fit(X_train_vec, y_train)
print(f"Best LR C-Value: {best_lr_c}\n")

print("Tuning Linear SVM...")
svm_results = []  
best_svm_c = None
best_svm_f1 = -1

for c in param_grid:
    svm_temp = LinearSVC(C=c, max_iter=1000, random_state=42)
    svm_temp.fit(X_train_vec, y_train)
    val_preds = svm_temp.predict(X_val_vec)
    score = f1_score(y_val, val_preds, pos_label='spam')
    
    svm_results.append({'C': c, 'Val_F1': round(score, 4)})
    print(f"  C = {c:<6} -> Validation F1: {score:.4f}")

    if score > best_svm_f1:
        best_svm_f1 = score
        best_svm_c = c

best_svm = LinearSVC(C=best_svm_c, max_iter=1000, random_state=42)
best_svm.fit(X_train_vec, y_train)
print(f"Best SVM C-value: {best_svm.C}\n")

final_model = {"logistic_regression": best_lr, "linear_svm": best_svm}
labels_order = ['ham', 'spam'] 
for model_name, model in final_model.items():
    print(f"--- {model_name} ---")
    predictions = model.predict(X_test_vec)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}\n")
    
    cm = confusion_matrix(y_test, predictions, labels=labels_order)
    cm_df = pd.DataFrame(
        cm,
        index=['Actual: ham', 'Actual: spam'],
        columns=['Predicted: ham', 'Predicted: spam']
    )
    print("Confusion Matrix:")
    print(cm_df)
    
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_order)
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix - {model_name}")
    plt.show()
