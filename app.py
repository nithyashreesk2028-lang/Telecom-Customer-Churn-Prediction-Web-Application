import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
import shap
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

df = pd.read_csv(DATA_PATH)
feature_columns = json.loads(
    (BASE_DIR / "data" / "feature_columns.json").read_text(encoding="utf-8")
)
model = joblib.load(MODEL_DIR / "churn_model.joblib")
metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
feature_importance = json.loads(
    (MODEL_DIR / "feature_importance.json").read_text(encoding="utf-8")
)
base_model = model.calibrated_classifiers_[0].estimator
tree_explainer = shap.TreeExplainer(base_model)


def plot_json(fig):
    return json.loads(plotly.io.to_json(fig))


def risk_label(probability):
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def retention_recommendations(customer, probability):
    recommendations = []
    if customer.get("Complains", 0) == 1:
        recommendations.append("Schedule a priority complaint-resolution call.")
    if customer.get("Frequency of use", 0) < df["Frequency of use"].median():
        recommendations.append("Offer a usage-based bundle or loyalty incentive.")
    if customer.get("Frequency of SMS", 0) < df["Frequency of SMS"].median():
        recommendations.append("Review plan suitability and promote a relevant messaging add-on.")
    if customer.get("Subscription  Length", 0) < df["Subscription  Length"].median():
        recommendations.append("Create a tenure-focused retention offer.")
    if customer.get("Seconds of Use", 0) < df["Seconds of Use"].median():
        recommendations.append("Investigate network experience and provide a targeted plan recommendation.")
    if probability >= 0.70:
        recommendations.insert(0, "Assign the customer to the retention team within 24 hours.")
    if not recommendations:
        recommendations.append("Maintain regular proactive service and satisfaction check-ins.")
    return recommendations[:5]


def explain_customer(customer):
    customer_df = pd.DataFrame([customer], columns=feature_columns)
    values = tree_explainer.shap_values(customer_df)

    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    else:
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]

    values = np.asarray(values).reshape(-1)
    explanations = [
        {
            "feature": feature,
            "effect": round(float(effect), 4),
            "direction": "increases" if effect > 0 else "decreases",
        }
        for feature, effect in zip(feature_columns, values)
    ]
    explanations.sort(key=lambda item: abs(item["effect"]), reverse=True)
    return explanations[:5]


def priority_label(probability):
    if probability >= 0.70:
        return "Immediate action"
    if probability >= 0.40:
        return "Proactive outreach"
    return "Monitor"


@app.context_processor
def navigation():
    return {"dataset_records": len(df), "churn_count": int(df["Churn"].sum())}


@app.route("/")
def home():
    churn_counts = df["Churn"].value_counts().sort_index()
    fig = px.pie(
        names=["Retained", "Churned"],
        values=[int(churn_counts.get(0, 0)), int(churn_counts.get(1, 0))],
        hole=0.58,
        color_discrete_sequence=["#2f80ed", "#f04438"],
    )
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), legend_title_text="")

    stats = {
        "total": len(df),
        "churned": int(df["Churn"].sum()),
        "retained": int((df["Churn"] == 0).sum()),
        "churn_rate": round(float(df["Churn"].mean() * 100), 2),
        "avg_age": round(float(df["Age"].mean()), 1),
        "avg_value": round(float(df["Customer Value"].mean()), 2),
    }
    return render_template("home.html", stats=stats, churn_chart=plot_json(fig))


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result = None
    if request.method == "POST":
        customer = {column: float(request.form[column]) for column in feature_columns}
        probabilities = model.predict_proba(pd.DataFrame([customer]))[0]
        probability = float(probabilities[1])
        result = {
            "probability": round(probability * 100, 2),
            "label": "Likely to churn" if probability >= 0.5 else "Likely to remain",
            "risk": risk_label(probability),
            "priority": priority_label(probability),
            "explanations": explain_customer(customer),
            "recommendations": retention_recommendations(customer, probability),
        }
    ranges = {
        "Call  Failure": (0, 20),
        "Complains": (0, 1),
        "Subscription  Length": (1, 50),
        "Charge  Amount": (0, 10),
        "Seconds of Use": (0, 20000),
        "Frequency of use": (0, 500),
        "Frequency of SMS": (0, 1000),
        "Distinct Called Numbers": (0, 300),
        "Age Group": (1, 5),
        "Tariff Plan": (1, 2),
        "Status": (1, 2),
        "Age": (15, 100),
        "Customer Value": (0, 2000),
    }
    return render_template("prediction.html", result=result, ranges=ranges)


@app.route("/analytics")
def analytics():
    numeric_columns = df.select_dtypes(include="number").columns
    summary = df[numeric_columns].describe().T
    summary_rows = [
        {
            "feature": column,
            "missing": int(df[column].isna().sum()),
            "unique": int(df[column].nunique(dropna=True)),
            "minimum": float(summary.loc[column, "min"]),
            "median": float(summary.loc[column, "50%"]),
            "maximum": float(summary.loc[column, "max"]),
        }
        for column in numeric_columns
    ]
    data_quality = {
        "records": int(len(df)),
        "features": int(df.shape[1] - 1),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "churn_rate": round(float(df["Churn"].mean() * 100), 2),
    }
    age_fig = px.histogram(
        df, x="Age", color=df["Churn"].map({0: "Retained", 1: "Churned"}),
        barmode="overlay", nbins=20,
        color_discrete_map={"Retained": "#2f80ed", "Churned": "#f04438"},
    )
    usage_fig = px.box(
        df, x=df["Churn"].map({0: "Retained", 1: "Churned"}),
        y="Seconds of Use", points="outliers",
        color=df["Churn"].map({0: "Retained", 1: "Churned"}),
        color_discrete_map={"Retained": "#2f80ed", "Churned": "#f04438"},
    )
    complaints = df.groupby("Complains")["Churn"].mean().reset_index()
    complaint_fig = px.bar(
        complaints, x="Complains", y="Churn",
        labels={"Complains": "Customer Complaint (0 = No, 1 = Yes)", "Churn": "Churn Rate"},
    )
    for fig in (age_fig, usage_fig, complaint_fig):
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    return render_template(
        "analytics.html",
        age_chart=plot_json(age_fig),
        usage_chart=plot_json(usage_fig),
        complaint_chart=plot_json(complaint_fig),
        data_quality=data_quality,
        summary_rows=summary_rows,
    )


@app.route("/risk")
def risk():
    probabilities = model.predict_proba(df[feature_columns])[:, 1]
    risk_df = df.copy()
    risk_df["Churn Probability"] = probabilities
    risk_df["Risk"] = [risk_label(value) for value in probabilities]
    risk_df["Priority"] = [priority_label(value) for value in probabilities]
    risk_df = risk_df.sort_values("Churn Probability", ascending=False)
    top_risk = risk_df.head(25)
    return render_template(
        "risk.html",
        risk_rows=top_risk.to_dict("records"),
        top_factors=feature_importance[:5],
    )


@app.route("/model")
def model_performance():
    cm = metrics["confusion_matrix"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Retained", "Predicted Churned"],
            y=["Actual Retained", "Actual Churned"],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
    return render_template("model.html", metrics=metrics, confusion_chart=plot_json(fig))


@app.route("/features")
def features():
    ordered = list(reversed(feature_importance))
    fig = go.Figure(
        go.Bar(
            x=[item["importance"] for item in ordered],
            y=[item["feature"] for item in ordered],
            orientation="h",
            marker_color="#2f80ed",
        )
    )
    fig.update_layout(
        margin=dict(l=180, r=30, t=20, b=40),
        xaxis_title="Random forest importance",
        yaxis_title="",
    )
    return render_template(
        "features.html",
        importance=feature_importance,
        feature_chart=plot_json(fig),
    )


@app.route("/recommendations")
def recommendations():
    actions = [
        ("Complaint resolution", "Follow up quickly when Complains = 1.", "Operational"),
        ("Engagement recovery", "Use usage-based offers for low-frequency customers.", "Retention"),
        ("Tenure strengthening", "Target customers in shorter subscription-length groups.", "Commercial"),
        ("Network experience", "Review low usage and potential connectivity dissatisfaction.", "Technical"),
        ("Proactive monitoring", "Prioritize high-risk customers identified by the model.", "Retention"),
    ]
    return render_template("recommendations.html", actions=actions)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        customer = {column: float(payload[column]) for column in feature_columns}
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Provide all required numeric feature fields."}), 400
    probability = float(model.predict_proba(pd.DataFrame([customer]))[0][1])
    return jsonify(
        {
            "churn_probability": round(probability, 6),
            "risk": risk_label(probability),
            "priority": priority_label(probability),
            "explanations": explain_customer(customer),
            "recommendations": retention_recommendations(customer, probability),
        }
    )


if __name__ == "__main__":
    app.run(debug=False)
