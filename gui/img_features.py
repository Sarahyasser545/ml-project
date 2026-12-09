"""Image preprocessing + model loading + prediction for the GUI (no training here)."""
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern

# models/ is in the repo root, one level above the gui/ folder
MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "part B"

sift = cv2.SIFT_create()


# ---------- Feature extraction (copied from the notebook) ----------
def extract_hog_features(images):
    return np.array([
        hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
            block_norm="L2-Hys", transform_sqrt=True, channel_axis=-1)
        for img in images
    ])


def extract_hsv_histograms(images, bins=(12, 4, 4)):
    feats = []
    for img in images:
        img_uint8 = (img * 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        feats.append(hist.flatten())
    return np.array(feats)


def extract_lbp_features(images, grid=(2, 2), P=8, R=1):
    n_bins = P + 2
    feats = []
    for img in images:
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        h, w = lbp.shape
        parts = []
        for i in range(grid[0]):
            for j in range(grid[1]):
                cell = lbp[i*h//grid[0]:(i+1)*h//grid[0], j*w//grid[1]:(j+1)*w//grid[1]]
                hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
                parts.append(hist / (hist.sum() + 1e-9))
        feats.append(np.concatenate(parts))
    return np.array(feats)


def build_features(images):
    f_hog = extract_hog_features(images)
    f_hist = extract_hsv_histograms(images)
    f_lbp = extract_lbp_features(images)
    return f_hog, f_hist, np.hstack([f_hog, f_hist, f_lbp])


def dense_sift(img, step=8, size=16):
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    kps = [cv2.KeyPoint(float(x), float(y), size)
           for y in range(step, gray.shape[0] - step + 1, step)
           for x in range(step, gray.shape[1] - step + 1, step)]
    _, des = sift.compute(gray, kps)
    return des


def bovw_features(images, vocab, n_words):
    feats = []
    for img in images:
        words = vocab.predict(dense_sift(img))
        hist = np.bincount(words, minlength=n_words).astype(np.float32)
        hist /= hist.sum() + 1e-9
        feats.append(np.sqrt(hist))
    return np.array(feats)


# ---------- Helpers copied from the notebook ----------
def apply_cluster_mapping(cluster_ids, mapping):
    return np.array([mapping[c] for c in cluster_ids])


def majority_vote(pred_lr, pred_knn, pred_km, tie_break, n_classes):
    stacked = np.vstack([pred_lr, pred_knn, pred_km]).T
    final = []
    for row, tb in zip(stacked, tie_break):
        counts = np.bincount(row, minlength=n_classes)
        winners = np.flatnonzero(counts == counts.max())
        final.append(tb if len(winners) > 1 else winners[0])
    return np.array(final)


# ---------- Loading the saved models ----------
def load_models():
    load = lambda name: joblib.load(MODELS_DIR / name)
    return {
        "lr": load("lr_final.joblib"),
        "knn": load("knn_final.joblib"),
        "km": load("final_km.joblib"),
        "km_mapping": load("final_km_mapping.joblib"),
        "scaler_hog": load("scaler_hog.joblib"),
        "scaler_hist": load("scaler_hist.joblib"),
        "scaler_comb": load("scaler_comb.joblib"),
        "scaler_bovw": load("scaler_bovw.joblib"),
        "vocab": load("vocab.joblib"),
        "pca_models": load("pca_models.joblib"),
        "meta": load("meta.joblib"),
    }


# ---------- Prediction ----------
def feature_set(name, raw, M):
    """Build the exact feature set a model was trained on (e.g. 'All Features + PCA')."""
    base = name.replace(" + PCA", "")
    f_hog, f_hist, f_comb, f_bovw = raw
    if base == "HOG":
        X = M["scaler_hog"].transform(f_hog)
    elif base == "HSV Histogram":
        X = M["scaler_hist"].transform(f_hist)
    else:  # "All Features"
        X = np.hstack([M["scaler_comb"].transform(f_comb),
                       M["scaler_bovw"].transform(f_bovw)])
    return M["pca_models"][base].transform(X) if name.endswith(" + PCA") else X


def predict_image(pil_image, M):
    """Take a PIL image, return the class name predicted by every model."""
    meta = M["meta"]
    class_names = meta["class_names"]

    # Same preprocessing as the notebook: RGB -> resize -> values in 0..1
    img = pil_image.convert("RGB").resize(tuple(meta["image_size"]))
    batch = (np.array(img, dtype=np.float32) / 255.0)[np.newaxis]

    f_hog, f_hist, f_comb = build_features(batch)
    f_bovw = bovw_features(batch, M["vocab"], meta["n_words"])
    raw = (f_hog, f_hist, f_comb, f_bovw)

    fs = meta["feature_sets"]
    preds = {
        "Logistic Regression": M["lr"].predict(feature_set(fs["lr"], raw, M)),
        "KNN": M["knn"].predict(feature_set(fs["knn"], raw, M)),
        "K-Means": apply_cluster_mapping(
            M["km"].predict(feature_set(fs["km"], raw, M)), M["km_mapping"]),
    }
    vote = majority_vote(preds["Logistic Regression"], preds["KNN"], preds["K-Means"],
                         tie_break=preds[meta["tie_break_model"]],
                         n_classes=len(class_names))
    preds["Hybrid Ensemble (Majority Voting)"] = vote

    return {name: class_names[int(p[0])] for name, p in preds.items()}


# ---------- Quick test: python gui/features.py ----------
if __name__ == "__main__":
    M = load_models()
    print("Models loaded OK")
    print("Classes     :", M["meta"]["class_names"])
    print("Final model :", M["meta"]["final_model_name"])
    fake = Image.fromarray(np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8))
    print("Test run on a random image:")
    for model_name, label in predict_image(fake, M).items():
        print(f"  {model_name:<34} -> {label}")