from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"
MODEL_DIR = BASE_DIR / "models"


def main():
    df = pd.read_csv(DATA_PATH)
    original_records = len(df)
    df = df.drop_duplicates()
    removed_records = original_records - len(df)
    if removed_records:
        print(f"Excluded {removed_records} duplicate records from training.")

    target = "Churn"
    if target not in df.columns:
        raise ValueError(f"Dataset must contain the target column {target!r}.")
    if df.isna().any().any():
        missing = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Resolve missing values before training. Columns: {missing}")
    if not set(df[target].unique()).issubset({0, 1}):
        raise ValueError("Churn target must contain only 0 and 1.")

    X = df.drop(columns=[target])
    y = df[target].astype(int)
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All model features must be numeric before training.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    baseline.fit(X_train, y_train)
    baseline_probabilities = baseline.predict_proba(X_test)[:, 1]
    baseline_predictions = (baseline_probabilities >= 0.5).astype(int)

    base_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model = CalibratedClassifierCV(base_model, method="sigmoid", cv=5)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    cm = confusion_matrix(y_test, predictions).tolist()

    baseline_metrics = {
        "accuracy": round(float(accuracy_score(y_test, baseline_predictions)), 4),
        "precision": round(float(precision_score(y_test, baseline_predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, baseline_predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, baseline_predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, baseline_probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_test, baseline_probabilities)), 4),
    }
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probabilities)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probabilities)), 4),
        "log_loss": round(float(log_loss(y_test, probabilities)), 4),
        "confusion_matrix": cm,
        "test_records": int(len(y_test)),
        "training_records": int(len(y_train)),
        "unique_records": int(len(df)),
        "duplicates_removed": int(removed_records),
        "calibration": "sigmoid",
        "cross_validation_folds": 5,
        "baseline": baseline_metrics,
    }

    fitted_base_model = model.calibrated_classifiers_[0].estimator
    importance = [
        {"feature": name, "importance": round(float(value), 6)}
        for name, value in zip(X.columns, fitted_base_model.feature_importances_)
    ]
    importance.sort(key=lambda item: item["importance"], reverse=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "churn_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODEL_DIR / "feature_importance.json").write_text(
        json.dumps(importance, indent=2), encoding="utf-8"
    )
    (BASE_DIR / "data" / "feature_columns.json").write_text(
        json.dumps(X.columns.tolist(), indent=2), encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
