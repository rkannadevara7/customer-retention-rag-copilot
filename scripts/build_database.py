import sqlite3
import pandas as pd

subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
)

recharges = pd.read_csv(
    "data/clean/recharges.csv"
)

plans = pd.read_csv(
    "data/clean/plans.csv"
)

connection = sqlite3.connect(
    "data/tataplay.db"
)

subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

tables = pd.read_sql(
    """
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    """,
    connection
)
print(tables)

connection.close()
print("Database created successfully.")