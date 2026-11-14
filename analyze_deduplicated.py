import pandas as pd
from pathlib import Path

files = sorted(Path("data/deduplicated").glob("*.csv.gz"))

total_records = 0
label_counts = {}
category_counts = {}

for file in files:
    print(f"\nAnalyzing: {file.name}")

    for chunk in pd.read_csv(
        file,
        usecols=["Label", "attack_cat"],
        dtype={"Label": "int8", "attack_cat": "string"},
        chunksize=100000
    ):
        total_records += len(chunk)

        for label, count in chunk["Label"].value_counts().items():
            label_counts[int(label)] = (
                label_counts.get(int(label), 0) + int(count)
            )

        for category, count in chunk["attack_cat"].value_counts().items():
            category_counts[category] = (
                category_counts.get(category, 0) + int(count)
            )

print("\n========== DEDUPLICATED CLASS DISTRIBUTION ==========")

print(f"Total unique records: {total_records:,}")

print("\nBinary classification:")
print(f"Normal: {label_counts.get(0, 0):,}")
print(f"Attack: {label_counts.get(1, 0):,}")

print("\nMulticlass distribution:")

for category, count in sorted(category_counts.items()):
    percentage = count / total_records * 100
    print(f"{category:20s} {count:10,} ({percentage:.2f}%)")

print("\nTotal category records:", f"{sum(category_counts.values()):,}")
