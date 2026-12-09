
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "part A"


def load_numerical_models():
    load = lambda name: joblib.load(MODELS_DIR / name)

    return {
        "linear_regression": load("linear_regression.joblib"),
        "knn": load("best_knn.joblib"),
        "voting": load("voting_regressor.joblib"),
        "preprocessor": load("preprocessor.joblib"),
        "meta": load("metadata.joblib"),
    }


def predict_car_price(car, models):
    """
    car: dictionary containing the values entered by the user.
    model_name: the trained model to use.
    """

    meta = models["meta"]

    # Convert model year into vehicle age using the same reference year.
    car["age"] = meta["current_year"] - car["model_year"]

    # Build a DataFrame with the exact training column order.
    row = pd.DataFrame([car])
    row = row.reindex(columns=meta["raw_input_columns"])

    # Apply the saved preprocessing pipeline.
    X_new = models["preprocessor"].transform(row)

    predictions = {}

    model_names = {
        "Linear Regression": "linear_regression",
        "KNN": "knn",
        "Voting Regressor": "voting",
    }

    for display_name, model_key in model_names.items():
        pred_log = models[model_key].predict(X_new)
        predictions[display_name] = float(np.expm1(pred_log)[0])

    return predictions
