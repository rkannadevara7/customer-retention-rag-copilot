import pandas as pd

tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

print(tickets.shape)

print(tickets.head())