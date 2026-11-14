import pandas as pd
from pathlib import Path

INPUT_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/deduplicated")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(INPUT_DIR.glob("*_cleaned.csv.gz"))

# Stores hashes of records already encountered
seen_hashes = set()

total_records = 0
unique_records = 0
duplicate_records = 0

print("========== DATASET DEDUPLICATION ==========")

for file in files:

    output_file = OUTPUT_DIR / (
        file.name.replace("_cleaned.csv.gz", "_deduplicated.csv.gz")
    )

    file_total = 0
    file_unique = 0
    file_duplicates = 0
    first_chunk = True

    print(f"\nProcessing: {file.name}")

    for chunk in pd.read_csv(
        file,
        chunksize=50000,
        dtype="string"
    ):

        # Generate hashes for complete rows
        row_hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        )

        # Keep only records not encountered previously
        keep_mask = []

        for value in row_hashes:
            if value in seen_hashes:
                keep_mask.append(False)
                file_duplicates += 1
                duplicate_records += 1
            else:
                seen_hashes.add(value)
                keep_mask.append(True)
                file_unique += 1
                unique_records += 1

        cleaned_chunk = chunk.loc[keep_mask]

        # Write unique records to compressed CSV
        if not cleaned_chunk.empty:
            cleaned_chunk.to_csv(
                output_file,
                index=False,
                mode="wt" if first_chunk else "at",
                header=first_chunk,
                compression="gzip"
            )
            first_chunk = False

        file_total += len(chunk)
        total_records += len(chunk)

        print(
            f"Total records checked: {total_records:,}",
            end="\r"
        )

    print(f"\nRecords processed: {file_total:,}")
    print(f"Unique records retained: {file_unique:,}")
    print(f"Duplicates removed: {file_duplicates:,}")
    print(f"Output: {output_file}")

print("\n========== FINAL RESULTS ==========")
print(f"Total records: {total_records:,}")
print(f"Unique records retained: {unique_records:,}")
print(f"Duplicate records removed: {duplicate_records:,}")

print("\nDeduplication completed.")
print("Original cleaned files remain unchanged.")
