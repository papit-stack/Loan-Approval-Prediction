# Loan Approval Prediction

A machine learning project to predict loan approval status based on applicant features.

## Dataset

The dataset is sourced from [Kaggle](https://www.kaggle.com/datasets/ssiddharth408/loan-prediction-dataset) with 614 samples and 12 features including applicant income, coapplicant income, loan amount, credit history, and property area.

## Models Evaluated

- Logistic Regression (final model after tuning)
- Support Vector Machine (SVM)
- Random Forest
- XGBoost

## Results

Logistic Regression was selected as the best model after hyperparameter tuning with GridSearchCV, achieving an accuracy of **86%** on the test set.

## Requirements

- Python 3.x
- numpy
- pandas
- scikit-learn
- xgboost
- matplotlib
- seaborn
- joblib
- kagglehub

## Usage

1. Run `loan_prediction_classifier.ipynb` to train the model
2. The trained model is saved as `logistic_regression.pkl`
3. The scaler is saved as `scaler.pkl`
