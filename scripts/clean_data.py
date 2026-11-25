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