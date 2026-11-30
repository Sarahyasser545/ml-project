# Part B – Trained Models

This folder contains the trained machine learning models and preprocessing components used in Part B of the Flower Classification project.

## Model Files

 `lr_final.joblib`: Final Logistic Regression model 
 
 `knn_final.joblib`: Final K-Nearest Neighbors model 
 
 `final_km.joblib`: Final K-Means model 
 
 `final_km_mapping.joblib`: Maps cluster IDs to flower class names 
 
 `scaler_hog.joblib`: Scaler for HOG features 
 
 `scaler_hist.joblib`: Scaler for HSV histogram features 
 
 `scaler_comb.joblib`: Scaler for combined HOG, HSV, and LBP features 
 
 `scaler_bovw.joblib`: Scaler for BoVW features 
 
 `vocab.joblib`: Visual vocabulary used for BoVW 
 
 `pca_models.joblib`: PCA models for different feature sets 
 
 `meta.joblib`: Stores metadata such as class names, image size, and feature set information 

## Purpose
These files allow the trained models and preprocessing components to be loaded and reused in Part B without retraining the models.
