import pandas as pd
from pathlib import Path

files = sorted(Path("data/deduplicated").glob("*.csv.gz"))

total_rows = 0
missing_counts = {}
column_types = {}

for file in files:
    print(f"\nInspecting: {file.name}")

    for chunk in pd.read_csv(
        file,
        chunksize=50000,
        dtype="string"
    ):
        total_rows += len(chunk)

        for col in chunk.columns:

            missing = chunk[col].isna().sum()
            missing_counts[col] = (
                missing_counts.get(col, 0) + int(missing)
            )

            column_types.setdefault(col, set()).add(
                str(chunk[col].dtype)
            )

print("\n========== FEATURE INSPECTION ==========")

print("Total records:", f"{total_rows:,}")
print("Total columns:", len(column_types))

print("\nColumn names and data types:")

for col, types in column_types.items():
    print(f"{col:25s} {', '.join(sorted(types))}")

print("\nColumns containing missing values:")

for col, count in missing_counts.items():
    if count > 0:
        percentage = count / total_rows * 100
        print(f"{col:25s} {count:10,} ({percentage:.2f}%)")
