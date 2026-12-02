
# Saved Models

This folder contains the trained machine learning models and preprocessing components used by the GUI to predict used car prices.

## Files

- preprocessor.joblib: Preprocessing pipeline used to transform the input features.
- linear_regression.joblib: Trained Linear Regression model.
- best_knn.joblib: Best tuned KNN Regressor model.
- voting_regressor.joblib: Final Voting Regressor model.
- metadata.joblib: Stores the required input columns, feature information, preprocessing categories, and model settings.
- numpy_linear_regression.npz: Saved weights and bias for the Linear Regression model implemented from scratch using NumPy.

## Important Notes

- The models were trained using log1p(price) as the target transformation.
- The GUI must provide the input features in the expected format.
- The saved preprocessor must be used to ensure the input features are transformed consistently with the training data.
- Do not fit the preprocessor again when making predictions; use the saved fitted preprocessor.
