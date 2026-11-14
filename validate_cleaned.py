import pandas as pd
from pathlib import Path

files = sorted(Path("data/processed").glob("*_cleaned.csv.gz"))

total_rows = 0
label_counts = {0: 0, 1: 0}
category_counts = {}

for file in files:
    print(f"\nChecking {file.name}")

    for chunk in pd.read_csv(
        file,
        usecols=["Label", "attack_cat"],
        dtype={"Label": "int8", "attack_cat": "string"},
        chunksize=100000
    ):
        total_rows += len(chunk)

        counts = chunk["Label"].value_counts()
        for label, count in counts.items():
            label_counts[int(label)] += int(count)

        categories = chunk["attack_cat"].value_counts()
        for category, count in categories.items():
            category_counts[category] = (
                category_counts.get(category, 0) + int(count)
            )

print("\n========== VALIDATION RESULTS ==========")
print("Total records:", f"{total_rows:,}")
print("Normal records:", f"{label_counts[0]:,}")
print("Attack records:", f"{label_counts[1]:,}")

print("\nAttack categories and Normal:")
for category, count in sorted(category_counts.items()):
    print(f"{category}: {count:,}")

print("\nMissing attack categories:", category_counts.get("<NA>", 0))
print("Backdoors present:", "Backdoors" in category_counts)
print("Total category records:", f"{sum(category_counts.values()):,}")
