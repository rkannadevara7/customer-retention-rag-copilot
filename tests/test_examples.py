import pandas as pd

examples = pd.read_csv(
    "data/raw/few_shot_examples.csv"
)

print(examples.shape)

print(examples.head())

print("\nColumns:")
print(examples.columns.tolist())