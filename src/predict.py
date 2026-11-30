
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression



RAW = Path("data/raw")
MODELS = Path("models")

MODELS.mkdir(exist_ok=True)

OUTPUT_FILE = Path("predictions.csv")
MODEL_FILE = MODELS / "logistic_regression.joblib"


def load(pattern):
    files = list(RAW.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"Could not find file matching: {pattern}"
        )

    if len(files) > 1:
        raise RuntimeError(
            f"Multiple files match {pattern}: {files}"
        )

    return pd.read_csv(files[0])


train = load("*train*.csv")
test = load("*test_unlabelled*.csv")
customers = load("*customers*.csv")
products = load("*products*.csv")
sample = load("*sample_submission*.csv")


print("Training rows before deduplication:", len(train))
print("Unlabelled test orders:", len(test))

train = (
    train.sort_values("source")
    .drop_duplicates(
        subset="order_id",
        keep="first"
    )
    .copy()
)

print("Training rows after deduplication:", len(train))

def make_features(df):

    df = df.copy()

    df["order_placed_at"] = pd.to_datetime(
        df["order_placed_at"],
        errors="coerce"
    )

    # Merge customer information.
    df = df.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    # Merge product information.
    df = df.merge(
        products,
        on="sku",
        how="left",
        validate="many_to_one"
    )

    # Correct order value using product price,
    # quantity and discount.
    df["corrected_order_value"] = (
        df["list_price_inr"]
        * df["qty"]
        * (1 - df["discount_pct"] / 100)
    )

    # Customer's historical return rate.
    df["prior_return_rate"] = (
        df["customer_prior_returns"]
        / df["customer_prior_orders"].replace(0, np.nan)
    ).fillna(0)

    # Order date features.
    df["order_month"] = (
        df["order_placed_at"].dt.month
    )

    df["order_dayofweek"] = (
        df["order_placed_at"].dt.day_of_week
    )

    df["order_is_weekend"] = (
        df["order_dayofweek"] >= 5
    ).astype(int)

    signup = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["customer_tenure_days"] = (
        df["order_placed_at"] - signup
    ).dt.days

    # Product age.
    launch = pd.to_datetime(
        df["launch_date"],
        errors="coerce"
    )

    df["product_age_days"] = (
        df["order_placed_at"] - launch
    ).dt.days
    df["pincode_region"] = (
        df["delivery_pincode"]
        .astype(str)
        .str.zfill(6)
        .str[:2]
    )

    return df


train = make_features(train)
test = make_features(test)


numeric_features = [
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
]

categorical_features = [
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

features = numeric_features + categorical_features

missing_train = set(features) - set(train.columns)
missing_test = set(features) - set(test.columns)

if missing_train:
    raise ValueError(
        f"Missing training feature columns: {missing_train}"
    )

if missing_test:
    raise ValueError(
        f"Missing test feature columns: {missing_test}"
    )

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "onehot",
        OneHotEncoder(handle_unknown="ignore")
    ),
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    ),
])


model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42,
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model),
])


X_train = train[features]
y_train = train["returned"].astype(int)

print("\n========== FINAL MODEL TRAINING ==========")

print("Training orders:", len(X_train))
print("Training return rate:", round(y_train.mean(), 4))

pipeline.fit(X_train, y_train)

print("Model training completed successfully.")
joblib.dump(pipeline, MODEL_FILE)

print("Saved model:", MODEL_FILE)


X_test = test[features]

scores = pipeline.predict_proba(X_test)[:, 1]

if not np.isfinite(scores).all():
    raise ValueError("Model generated invalid prediction scores.")

if ((scores < 0) | (scores > 1)).any():
    raise ValueError("Prediction scores must be between 0 and 1.")

predictions = pd.DataFrame({
    "order_id": test["order_id"],
    "score": scores,
})

if len(predictions) != len(sample):
    raise ValueError(
        "Prediction row count does not match sample submission."
    )

if not predictions["order_id"].reset_index(drop=True).equals(
    sample["order_id"].reset_index(drop=True)
):
    raise ValueError(
        "Order IDs or their order do not match sample_submission.csv."
    )

if predictions["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs found in predictions.")

predictions.to_csv(
    OUTPUT_FILE,
    index=False
)

saved = pd.read_csv(OUTPUT_FILE)

print("\n========== PREDICTION SUMMARY ==========")

print("Predictions generated:", len(saved))
print("Unique order IDs:", saved["order_id"].nunique())

print("Minimum score:", round(saved["score"].min(), 6))
print("Maximum score:", round(saved["score"].max(), 6))
print("Average score:", round(saved["score"].mean(), 6))

print("\nFirst five predictions:")
print(saved.head().to_string(index=False))

print("\nSaved file:", OUTPUT_FILE)
print("Saved model:", MODEL_FILE)

print("\nAll prediction checks passed.")
