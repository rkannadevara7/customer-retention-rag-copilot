import pandas as pd

subscribers = pd.read_csv("data/raw/subscribers.csv")

print("Rows before cleaning:",len(subscribers))

subscribers = subscribers.drop_duplicates()

print("Rows after removing duplicates:",len(subscribers))

city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

print("\n=== CITY DISTRIBUTION ===")

city_counts = (
    subscribers["city"]
    .value_counts()
)
print(city_counts.sort_index())

auto_renew_mapping = {
    "Y": "Yes",
    "yes": "Yes",
    "N": "No",
    "no": "No",
    "Yes": "Yes",
    "No": "No"
}
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .replace(auto_renew_mapping)
)

print("\n=== AUTO RENEW DISTRIBUTION ===")
auto_counts = (
    subscribers["auto_renew"]
    .value_counts()
)
print(auto_counts)

subscribers.loc[
    (subscribers["age"] < 10)
    | (subscribers["age"] > 100),
    "age"
] = pd.NA

print("\n=== AGE VALIDATION ===")
missing_age = subscribers["age"].isna().sum()
print("Missing age:", missing_age)

print("\n=== FINAL SUBSCRIBER VALIDATION ===")
missing_payment_mode = (
    subscribers["payment_mode"]
    .isna()
    .sum()
)

churned_count = (
    subscribers["churned"]
    .sum()
)

churn_percentage = (
    subscribers["churned"]
    .mean() * 100
)

print("Missing payment_mode:", missing_payment_mode)
print("Churned subscribers:", churned_count)
print("Churn percentage:", round(churn_percentage, 2))

subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)
print(
    "\nClean subscribers saved successfully."
)

recharges = pd.read_csv("data/raw/recharges.csv")

print("\n=== RECHARGES BEFORE CLEANING ===")
print("Rows:", len(recharges))

recharges = recharges.drop_duplicates()
print(
    "Rows after duplicate removal:",
    len(recharges)
)

valid_subscriber_ids = set(
    subscribers["subscriber_id"]
)
recharges = recharges[
    recharges["subscriber_id"]
    .isin(valid_subscriber_ids)
]
print(
    "Rows after removing orphan subscribers:",
    len(recharges)
)

recharges["status"] = (
    recharges["status"]
    .str.lower()
)

print("\n=== STATUS DISTRIBUTION ===")
status_counts = (
    recharges["status"]
    .value_counts()
)
print(status_counts)

# Create lookup from cleaned subscribers
subscriber_amount_lookup = (
    subscribers.set_index("subscriber_id")
    ["monthly_recharge_inr"]
)

# Identify non-numeric recharge amounts
amount_numeric = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)
non_numeric_mask = amount_numeric.isna()
amounts_rebuilt = non_numeric_mask.sum()
print(
    "\nAmounts needing rebuild:",
    amounts_rebuilt
)

# Convert column to object before replacing

recharges["amount_inr"] = (
    recharges["amount_inr"]
    .astype("object")
)

# Rebuild from subscriber monthly recharge
recharges.loc[
    non_numeric_mask,
    "amount_inr"
] = (
    recharges.loc[
        non_numeric_mask,
        "subscriber_id"
    ]
    .map(subscriber_amount_lookup)
)

# Convert entire column to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"]
)
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

print(
    "Amounts rebuilt:",
    amounts_rebuilt
)
print(
    "Remaining non-numeric values:",
    pd.to_numeric(
        recharges["amount_inr"],
        errors="coerce"
    ).isna().sum()
)

print("\n=== RECHARGE DATE VALIDATION ===")
print(
    "recharge_date dtype:",
    recharges["recharge_date"].dtype
)

successful_recharges = recharges[
    recharges["status"] == "success"
]

total_success_amount = (
    successful_recharges["amount_inr"]
    .sum()
)

print("\n=== FINAL RECHARGE VALIDATION ===")
print(
    "Total successful recharge amount:",
    int(total_success_amount)
)

recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)
plans = pd.read_csv(
    "data/raw/plans.csv"
)
plans.to_csv(
    "data/clean/plans.csv",
    index=False
)
print("\nClean recharges saved successfully.")
print("Clean plans saved successfully.")