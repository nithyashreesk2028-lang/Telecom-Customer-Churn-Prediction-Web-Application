# Telecom Customer Churn Prediction

A Flask web application that trains a Random Forest classifier on the authentic UCI Iranian Churn Dataset (2,850 unique customer records).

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

The training script removes exact duplicate records before splitting the data into training and test sets.

The model uses sigmoid probability calibration and five-fold calibration cross-validation. Prediction results include SHAP-based feature explanations, risk priority, and customer-level retention actions.

No synthetic records are generated. Model metrics and charts are produced from the cleaned, original dataset.
