
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

def load(pattern):
    files = list(RAW.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return pd.read_csv(files[0])

train = load("*train*.csv")
customers = load("*customers*.csv")

print("\n========== DUPLICATE ORDER INVESTIGATION ==========")

duplicated = train[train["order_id"].duplicated(keep=False)].copy()

print("Rows belonging to duplicated order IDs:", len(duplicated))
print("Unique duplicated order IDs:", duplicated["order_id"].nunique())

compare_cols = [c for c in train.columns if c not in ["source"]]

differences = (
    duplicated.groupby("order_id")[compare_cols]
    .nunique(dropna=False)
)

different_orders = differences.gt(1).any(axis=1)

print("Duplicate orders differing beyond source:",
      int(different_orders.sum()))

print("\nSource combinations for duplicate orders:")
print(
    duplicated.groupby("order_id")["source"]
    .agg(lambda x: ",".join(sorted(set(x))))
    .value_counts()
)

print("\n========== SHIELD MEMBERSHIP ==========")

data = train.merge(
    customers[["customer_id", "shield_member"]],
    on="customer_id",
    how="left"
)

print("Shield membership counts:")
print(data["shield_member"].value_counts(dropna=False))

print("\nReturn rate by Shield membership:")
print(
    data.groupby("shield_member")["returned"]
    .agg(["count", "sum", "mean"])
)

print("\n========== RETURN RATE BY CUSTOMER HISTORY ==========")

data["prior_return_rate"] = (
    data["customer_prior_returns"] /
    data["customer_prior_orders"].replace(0, pd.NA)
)

print("Prior return rate summary:")
print(data["prior_return_rate"].describe())

print("\n========== SERVICE EVENT CHECK (LEAKAGE INVESTIGATION) ==========")

print("Service event counts:")
print(data["last_service_event_type"].value_counts(dropna=False))

print("\nReturn rate by service event:")
print(
    data.groupby("last_service_event_type")["returned"]
    .agg(["count", "mean"])
)

print("\nPickup timestamp availability by return label:")
print(
    data.assign(
        pickup_present=data["pickup_scheduled_at"].notna()
    ).groupby("returned")["pickup_present"].agg(["count", "sum", "mean"])
)

print("\n========== ORDER DATE / OCTOBER CHECK ==========")

data["order_month"] = pd.to_datetime(
    data["order_placed_at"], errors="coerce"
).dt.to_period("M").astype(str)

print(
    data.groupby("order_month")["returned"]
    .agg(["count", "sum", "mean"])
    .to_string()
)

print("\nAudit completed.")
