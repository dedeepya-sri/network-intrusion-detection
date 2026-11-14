import pandas as pd
from pathlib import Path

files = sorted(Path("data/processed").glob("*_cleaned.csv.gz"))

# Store hashes of records to identify duplicates
seen_hashes = set()

total_records = 0
duplicate_records = 0

file_results = {}

print("========== DUPLICATE ANALYSIS ==========")

for file in files:

    print(f"\nProcessing: {file.name}")

    file_total = 0
    file_duplicates = 0

    for chunk in pd.read_csv(
        file,
        chunksize=50000,
        dtype="string"
    ):

        # Generate a hash for each complete row
        row_hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        )

        for value in row_hashes:
            if value in seen_hashes:
                duplicate_records += 1
                file_duplicates += 1
            else:
                seen_hashes.add(value)

        file_total += len(chunk)
        total_records += len(chunk)

        print(
            f"Records checked: {total_records:,}",
            end="\r"
        )

    file_results[file.name] = (
        file_total,
        file_duplicates
    )

    print(f"\nRecords in file: {file_total:,}")
    print(f"Duplicate records: {file_duplicates:,}")

# Final results
unique_records = total_records - duplicate_records

duplicate_percentage = (
    duplicate_records / total_records
) * 100

print("\n========== FINAL DUPLICATE RESULTS ==========")

print(f"Total records: {total_records:,}")
print(f"Duplicate records: {duplicate_records:,}")
print(f"Unique records: {unique_records:,}")
print(f"Duplicate percentage: {duplicate_percentage:.2f}%")

print("\nNote: Duplicate detection uses row hashes.")
print("Hash collisions are theoretically possible.")
