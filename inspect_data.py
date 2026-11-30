
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

def load_csv(pattern):
    files = list(RAW.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Could not find: {pattern}")
    return pd.read_csv(files[0])

train = load_csv("*train*.csv")
test = load_csv("*test_unlabelled*.csv")
customers = load_csv("*customers*.csv")
products = load_csv("*products*.csv")
sample = load_csv("*sample_submission*.csv")

print("\n========== DATASET SIZES ==========")
print("Train:", train.shape)
print("Test:", test.shape)
print("Customers:", customers.shape)
print("Products:", products.shape)
print("Sample submission:", sample.shape)

print("\n========== TARGET DISTRIBUTION ==========")
print(train["returned"].value_counts(dropna=False))
print("\nReturn rate:", round(train["returned"].mean() * 100, 2), "%")

print("\n========== DUPLICATE CHECK ==========")
print("Duplicate training rows:", train.duplicated().sum())
print("Duplicate training order IDs:",
      train["order_id"].duplicated().sum())
print("Duplicate test order IDs:",
      test["order_id"].duplicated().sum())

labels_per_order = train.groupby("order_id")["returned"].nunique()
print("Orders with conflicting return labels:",
      int((labels_per_order > 1).sum()))

print("\n========== MISSING VALUES: TRAIN ==========")
print(train.isna().sum().to_string())

print("\n========== MISSING VALUES: TEST ==========")
print(test.isna().sum().to_string())

print("\n========== TRAINING DATE RANGE ==========")
dates = pd.to_datetime(train["order_placed_at"], errors="coerce")
print("Start:", dates.min())
print("End:", dates.max())

print("\n========== RETURN RATE BY SOURCE ==========")
print(train.groupby("source")["returned"].agg(["count", "mean"]))

print("\n========== RETURN RATE BY SALES CHANNEL ==========")
print(train.groupby("sales_channel")["returned"].agg(["count", "mean"]))

print("\n========== RETURN RATE BY PAYMENT MODE ==========")
print(train.groupby("payment_mode")["returned"].agg(["count", "mean"]))

print("\n========== CUSTOMER / PRODUCT JOIN CHECK ==========")
print("Train customers without customer record:",
      int((~train["customer_id"].isin(customers["customer_id"])).sum()))
print("Train SKUs without product record:",
      int((~train["sku"].isin(products["sku"])).sum()))
print("Test customers without customer record:",
      int((~test["customer_id"].isin(customers["customer_id"])).sum()))
print("Test SKUs without product record:",
      int((~test["sku"].isin(products["sku"])).sum()))

print("\n========== TEST / SUBMISSION ALIGNMENT ==========")
print("Same number of rows:", len(test) == len(sample))
print("Same order IDs in same order:",
      test["order_id"].reset_index(drop=True).equals(
          sample["order_id"].reset_index(drop=True)
      ))

print("\n========== PAYMENT VALUE CHECK ==========")
train_check = train.merge(
    products[["sku", "list_price_inr"]],
    on="sku",
    how="left"
)
train_check["expected_value"] = (
    train_check["list_price_inr"]
    * train_check["qty"]
    * (1 - train_check["discount_pct"] / 100)
)
train_check["value_ratio"] = (
    train_check["order_value_inr"] /
    train_check["expected_value"]
)
print("Payment value ratio summary:")
print(train_check["value_ratio"].describe())
print("\nRatio counts (rounded):")
print(train_check["value_ratio"].round(2).value_counts().head(15))

print("\n========== MONTHLY PAYMENT RATIO ==========")
train_check["month"] = pd.to_datetime(
    train_check["order_placed_at"], errors="coerce"
).dt.to_period("M").astype(str)
print(train_check.groupby("month")["value_ratio"].median().to_string())

print("\n========== TEXT DOCUMENTS ==========")
for file in RAW.glob("*.txt"):
    print("\n---", file.name, "---")
    print(file.read_text(encoding="utf-8", errors="replace"))
