
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "logistic_regression.joblib"
HTML_PATH = ROOT / "app" / "index.html"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. Run python src\\predict.py first."
    )

model = joblib.load(MODEL_PATH)


# These must match the features used during model training.
FEATURE_COLUMNS = [
    "discount_pct",
    "qty",
    "corrected_order_value",
    "promised_delivery_days",
    "customer_prior_orders",
    "customer_prior_returns",
    "prior_return_rate",
    "order_month",
    "order_dayofweek",
    "order_is_weekend",
    "customer_tenure_days",
    "product_age_days",
    "warranty_months",
    "sales_channel",
    "payment_mode",
    "is_gift",
    "pincode_region",
    "city",
    "state",
    "shield_member",
    "family",
    "sku",
]



app = FastAPI(
    title="Kestrel Returns Risk API",
    description="Pre-dispatch order returns-risk scoring service",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    features: dict[str, Any]


def get_model_parts():
    """Find the preprocessing and logistic-regression steps."""

    if not hasattr(model, "named_steps"):
        return None, model

    transformer = None
    classifier = None

    for step in model.named_steps.values():
        if hasattr(step, "get_feature_names_out"):
            transformer = step

        if hasattr(step, "coef_"):
            classifier = step

    return transformer, classifier


def readable_feature_name(name):
    """Convert technical feature names into readable labels."""

    name = str(name)

    for prefix in (
        "numeric__",
        "categorical__",
        "num__",
        "cat__",
    ):
        name = name.replace(prefix, "")

    if "_" in name:
        parts = name.split("_", 1)
        if len(parts) == 2:
            name = parts[0].replace("_", " ") + ": " + parts[1]

    return name.replace("_", " ").replace("=", " = ")


def explain_prediction(row):
    """
    Return the strongest positive model contributions.
    These are model drivers, not proof of causation.
    """

    transformer, classifier = get_model_parts()

    if transformer is None or classifier is None:
        return [
            "The model generated a score, but feature-level explanations "
            "are unavailable for this model."
        ]

    try:
        transformed = transformer.transform(row)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        values = np.asarray(transformed).ravel()
        coefficients = np.asarray(classifier.coef_).ravel()

        contributions = values * coefficients
        feature_names = transformer.get_feature_names_out()

        if len(feature_names) != len(contributions):
            raise ValueError("Feature explanation dimensions do not match.")

        ranked = sorted(
            zip(feature_names, contributions),
            key=lambda item: item[1],
            reverse=True,
        )

        reasons = []

        for feature, contribution in ranked:
            if contribution <= 0:
                continue

            reasons.append(
                readable_feature_name(feature)
                + " (increased the model score)"
            )

            if len(reasons) == 3:
                break

        if not reasons:
            reasons.append(
                "No individual input feature strongly increased the model score."
            )

        return reasons

    except Exception:
        return [
            "The score was generated, but detailed feature explanations "
            "could not be calculated."
        ]


@app.get("/")
def home():
    if not HTML_PATH.exists():
        return {
            "message": "API is running. The employee screen has not been created yet.",
            "docs": "/docs",
        }

    return FileResponse(HTML_PATH)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in request.features
    ]

    if missing:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Missing required model features",
                "missing_features": missing,
            },
        )

    try:
        row = pd.DataFrame(
            [{column: request.features[column] for column in FEATURE_COLUMNS}],
            columns=FEATURE_COLUMNS,
        )

        score = float(model.predict_proba(row)[0][1])

        reasons = explain_prediction(row)

        return {
            "risk_score": round(score, 6),
            "score_type": "Model ranking score; not a calibrated probability",
            "interpretation": (
                "A higher score indicates higher relative return risk. "
                "Use this result to prioritise a confirmation call, "
                "not as an automatic dispatch hold."
            ),
            "top_model_contributions": reasons,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
