import pandas as pd

def missing_value_report(df):
    report = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().sum() / len(df) * 100
        ).round(2)
    })
    return report

subscribers = pd.read_csv('data/raw/subscribers.csv')
recharges = pd.read_csv('data/raw/recharges.csv')

print("\n=== SHAPES ===")
print("Subscribers Shape:", subscribers.shape)
print("Recharges Shape:", recharges.shape)

print("\n=== SUBSCRIBERS DATA TYPES ===")
print(subscribers.dtypes)

print("\n=== RECHARGES DATA TYPES ===")
print(recharges.dtypes)

print("\n=== SUBSCRIBERS MISSING VALUES ===")
print(missing_value_report(subscribers))

print("\n=== RECHARGES MISSING VALUES ===")
print(missing_value_report(recharges))

print("\n=== DUPLICATE ROW AUDIT ===")
subscriber_duplicates = subscribers.duplicated().sum()
recharge_duplicates = recharges.duplicated().sum()

print("Subscriber duplicate rows:", subscriber_duplicates)
print("Recharge duplicate rows:", recharge_duplicates)

print("\n=== SUBSCRIBER AUDIT METRICS ===")

distinct_subscribers = subscribers["subscriber_id"].nunique()

blank_age = subscribers["age"].isna().sum()

invalid_age = (
    (subscribers["age"] < 10)
    | (subscribers["age"] > 100)
).sum()

blank_payment_mode = subscribers["payment_mode"].isna().sum()

distinct_city_spellings = subscribers["city"].nunique()

distinct_auto_renew_spellings = subscribers["auto_renew"].nunique()

blank_next_cycle_recharge = (
    subscribers["next_cycle_recharge_inr"]
    .isna()
    .sum()
)

print("Distinct subscriber_id:", distinct_subscribers)
print("Blank age:", blank_age)
print("Age values outside 10-100:", invalid_age)
print("Blank payment_mode:", blank_payment_mode)
print("Distinct raw city spellings:", distinct_city_spellings)
print("Distinct raw auto_renew spellings:", distinct_auto_renew_spellings)
print("Blank next_cycle_recharge_inr:", blank_next_cycle_recharge)

print("\n=== RECHARGES AUDIT METRICS ===")

distinct_recharge_ids = recharges["recharge_id"].nunique()

non_numeric_amounts = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
).isna().sum()

distinct_status_spellings = (
    recharges["status"]
    .nunique()
)

orphan_recharges = (
    ~recharges["subscriber_id"]
    .isin(subscribers["subscriber_id"])
).sum()

print("Distinct recharge_id:", distinct_recharge_ids)
print("Non-numeric amount_inr values:", non_numeric_amounts)
print("Distinct raw status spellings:", distinct_status_spellings)
print("Recharge rows with unknown subscriber_id:", orphan_recharges)