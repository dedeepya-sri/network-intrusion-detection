import pandas as pd
from pathlib import Path

files = sorted(Path("data/deduplicated").glob("*.csv.gz"))

categorical_columns = [
    "srcip",
    "dstip",
    "proto",
    "state",
    "service"
]

unique_values = {
    col: set() for col in categorical_columns
}

for file in files:
    print(f"\nProcessing: {file.name}")

    for chunk in pd.read_csv(
        file,
        usecols=categorical_columns,
        dtype="string",
        chunksize=50000
    ):

        for col in categorical_columns:
            values = chunk[col].dropna().unique()
            unique_values[col].update(values)

print("\n========== CATEGORICAL FEATURE ANALYSIS ==========")

for col in categorical_columns:
    print(f"\nFeature: {col}")
    print("Distinct values:", len(unique_values[col]))

    if len(unique_values[col]) <= 30:
        print("Values:", sorted(unique_values[col]))
    else:
        print("Sample values:", sorted(unique_values[col])[:10])
