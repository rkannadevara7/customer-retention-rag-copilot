import sqlite3
import pandas as pd

connection = sqlite3.connect(
    "data/tataplay.db"
)

q1="""
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;
"""

result_q1 = pd.read_sql(q1,connection)

print("\n=== Q1: REVENUE BY PLAN ===")
print(result_q1)

q2 = """
SELECT
    s.*
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;
"""

result_q2 = pd.read_sql(q2, connection)

print("\n=== Q2: NEVER SUCCESSFULLY RECHARGED ===")
print("Subscribers:", len(result_q2))

tenure_zero = (
    result_q2["tenure_months"] == 0
).sum()

print("Tenure = 0:", tenure_zero)

q3 = """
WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.city,
        s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_recharge,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS rank_value,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS dense_rank_value,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC,
                 subscriber_id
    ) AS row_number_value

FROM subscriber_totals
"""

result_q3 = pd.read_sql(q3, connection)

print("\n=== Q3 VALIDATION ===")

rank1_counts = (
    result_q3[result_q3["rank_value"] == 1]
    .groupby("city")
    .size()
)

print("\nSubscribers with RANK() = 1")
print(rank1_counts.sort_index())

kolkata_top4 = (
    result_q3[result_q3["city"] == "Kolkata"]
    .sort_values(
        ["row_number_value"]
    )
    .head(4)
)

print("\nKolkata Top 4")
print(
    kolkata_top4[
        [
            "subscriber_id",
            "total_recharge",
            "rank_value",
            "dense_rank_value",
            "row_number_value",
        ]
    ]
)

q4 = """
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date,
         recharge_id;
"""

result_q4 = pd.read_sql(q4, connection)

print("\n=== Q4: RUNNING TOTAL ===")
print(result_q4)

print("\nRow count:", len(result_q4))
print(
    "Final running total:",
    result_q4["running_total"].iloc[-1]
)

connection.close()