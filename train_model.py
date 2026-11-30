
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
)

RAW = Path("data/raw")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


def load(pattern):
    files = list(RAW.glob(pattern))

    if not files:
        raise FileNotFoundError(f"Missing file: {pattern}")

    return pd.read_csv(files[0])


train = load("*train*.csv")
customers = load("*customers*.csv")
products = load("*products*.csv")


train = (
    train.sort_values("source")
    .drop_duplicates(subset="order_id", keep="first")
    .copy()
)

print("Training orders after deduplication:", len(train))



def make_features(df):

    df = df.copy()

    df["order_placed_at"] = pd.to_datetime(
        df["order_placed_at"],
        errors="coerce"
    )

    # Customer information
    df = df.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    # Product information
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

    # Customer previous return rate
    df["prior_return_rate"] = (
        df["customer_prior_returns"]
        / df["customer_prior_orders"].replace(0, np.nan)
    ).fillna(0)

    # Order date features
    df["order_month"] = (
        df["order_placed_at"].dt.month
    )

    df["order_dayofweek"] = (
        df["order_placed_at"].dt.day_of_week
    )

    df["order_is_weekend"] = (
        df["order_dayofweek"] >= 5
    ).astype(int)

    # Customer tenure
    signup = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["customer_tenure_days"] = (
        df["order_placed_at"] - signup
    ).dt.days

    # Product age
    launch = pd.to_datetime(
        df["launch_date"],
        errors="coerce"
    )

    df["product_age_days"] = (
        df["order_placed_at"] - launch
    ).dt.days

    # Pincode region instead of full pincode
    df["pincode_region"] = (
        df["delivery_pincode"]
        .astype(str)
        .str.zfill(6)
        .str[:2]
    )

    return df


train = make_features(train)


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



cutoff = pd.Timestamp("2026-04-01")

train_dates = train["order_placed_at"]

fit_mask = train_dates < cutoff
valid_mask = train_dates >= cutoff

X_train = train.loc[fit_mask, features]
y_train = train.loc[fit_mask, "returned"].astype(int)

X_valid = train.loc[valid_mask, features]
y_valid = train.loc[valid_mask, "returned"].astype(int)

print("\n========== VALIDATION SPLIT ==========")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_valid))

print(
    "Training return rate:",
    round(y_train.mean(), 4)
)

print(
    "Validation return rate:",
    round(y_valid.mean(), 4)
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

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=8,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    ),
}

results = []

for name, model in models.items():

    print(f"\n========== {name} ==========")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_valid)[:, 1]

    if name == "Logistic Regression":

        print("\n========== BUSINESS EVALUATION ==========")

        for share in [0.05, 0.10, 0.15, 0.20]:

            count = max(
                1,
                int(len(probabilities) * share)
            )

            top_indices = np.argsort(probabilities)[-count:]

            actual_return_rate = (
                y_valid.iloc[top_indices].mean()
            )

            expected_prevented = (
                count * actual_return_rate * 0.35
            )

            expected_return_cost_saved = (
                expected_prevented * 1150
            )

            call_cost = count * 45

            estimated_net = (
                expected_return_cost_saved - call_cost
            )

            print(
                f"\nTop {int(share * 100)}% risk group"
            )

            print("Orders to call:", count)

            print(
                "Observed return rate:",
                round(actual_return_rate, 4)
            )

            print(
                "Estimated returns prevented:",
                round(expected_prevented, 1)
            )

            print(
                "Estimated call cost: Rs.",
                round(call_cost, 2)
            )

            print(
                "Estimated net benefit: Rs.",
                round(estimated_net, 2)
            )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    roc = roc_auc_score(
        y_valid,
        probabilities
    )

    pr = average_precision_score(
        y_valid,
        probabilities
    )

    precision = precision_score(
        y_valid,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid,
        predictions,
        zero_division=0
    )

    top_count = max(
        1,
        int(len(probabilities) * 0.10)
    )

    top_indices = np.argsort(probabilities)[-top_count:]

    top_precision = (
        y_valid.iloc[top_indices].mean()
    )

    print("\nROC AUC:", round(roc, 4))
    print("Average precision:", round(pr, 4))

    print(
        "Precision at 0.50:",
        round(precision, 4)
    )

    print(
        "Recall at 0.50:",
        round(recall, 4)
    )

    print(
        "Orders flagged at 0.50:",
        int(predictions.sum())
    )

    print(
        "Top 10% precision:",
        round(top_precision, 4)
    )

    results.append({
        "model": name,
        "roc_auc": roc,
        "average_precision": pr,
        "precision_at_0_50": precision,
        "recall_at_0_50": recall,
        "flagged_at_0_50": int(predictions.sum()),
        "top_10_percent_precision": top_precision,
    })


results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS / "validation_model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.to_string(index=False)
)

print(
    "\nSaved: reports/validation_model_comparison.csv"
)

print(
    "\nValidation complete. "
    "No final model or test predictions saved yet."
)
