# Telecom Customer Churn Prediction

A Flask web application that trains a Random Forest classifier on the authentic UCI Iranian Churn Dataset (2,850 unique customer records).

## Live demo

Try the deployed application: [Telecom Customer Churn Prediction](https://telecom-customer-churn-prediction-web.onrender.com/)

## Run locally

```powershell
cd C:\xampp\htdocs\telecom-churn-prediction
py -m pip install -r requirements.txt
py train_model.py
py app.py
```

Open http://127.0.0.1:5000

## Dataset

The application uses `data/Customer Churn.csv` for the Iranian Churn Dataset.

An optional MySQL export of the same records is available at `data/customer_churn.sql`. Import it into MySQL if you need a database copy; the Flask application itself continues to read the CSV.

The Analytics page reports data quality (missing cells and duplicates) and descriptive statistics for numeric columns, alongside churn exploration charts. Training excludes exact duplicate rows in memory and leaves the source CSV unchanged. It stops with a clear error if features contain missing values, are non-numeric, or the target is not binary.

Training uses a stratified 80/20 split. It fits a class-weighted Logistic Regression baseline and a class-weighted Random Forest on the training set, then compares both on the same held-out test set. The Random Forest uses sigmoid probability calibration with five-fold cross-validation on training data only. Evaluation includes accuracy, precision, recall, F1, ROC-AUC, PR-AUC, calibration scores, and a confusion matrix. Prediction results include SHAP-based feature explanations, risk priority, and customer-level retention actions.

The source dataset is not changed by training. No synthetic records are generated; model metrics and charts are produced from the deduplicated original dataset.
