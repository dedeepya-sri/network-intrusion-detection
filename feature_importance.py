from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassificationModel
import pandas as pd
import os

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Feature_Importance")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

model = RandomForestClassificationModel.load(
    "models/multiclass_random_forest"
)

df = spark.read.parquet(
    "hdfs://localhost:9000/network_intrusion_detection/multiclass/train_processed"
)

importance = model.featureImportances.toArray()

attributes = df.schema["features"].metadata.get(
    "ml_attr", {}
).get("attrs", {})

feature_names = {}

for attribute_group in attributes.values():
    for attribute in attribute_group:
        feature_names[attribute["idx"]] = attribute["name"]

results = []

for i, value in enumerate(importance):
    results.append({
        "Feature": feature_names.get(i, f"feature_{i}"),
        "Importance": float(value)
    })

results = sorted(
    results,
    key=lambda x: x["Importance"],
    reverse=True
)

os.makedirs("results/feature_analysis", exist_ok=True)

pd.DataFrame(results).to_csv(
    "results/feature_analysis/feature_importance.csv",
    index=False
)

print("\n========== TOP 20 IMPORTANT FEATURES ==========")

for item in results[:20]:
    print(f"{item['Feature']}: {item['Importance']:.6f}")

print("\nSaved to results/feature_analysis/feature_importance.csv")

spark.stop()
