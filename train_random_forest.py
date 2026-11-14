from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col
from pyspark.ml.classification import RandomForestClassifier

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Binary_Random_Forest")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/binary_split"

train_df = spark.read.parquet(base + "/train_processed")

# Calculate class weights using training data only.
counts = {
    row["binary_label"]: row["count"]
    for row in train_df.groupBy("binary_label").count().collect()
}

total = sum(counts.values())

normal_weight = total / (2.0 * counts[0.0])
attack_weight = total / (2.0 * counts[1.0])

train_df = train_df.withColumn(
    "class_weight",
    when(col("binary_label") == 1.0, attack_weight)
    .otherwise(normal_weight)
)

print("\n========== RANDOM FOREST ==========")
print("Normal class weight:", normal_weight)
print("Attack class weight:", attack_weight)

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="binary_label",
    weightCol="class_weight",
    numTrees=50,
    maxDepth=12,
    maxBins=32,
    featureSubsetStrategy="sqrt",
    seed=42
)

model = rf.fit(train_df)

print("\n========== TRAINING RESULTS ==========")
print("Number of trees:", model.getNumTrees)
print("Maximum tree depth:", model.getMaxDepth())

model.write().overwrite().save(
    "models/binary_random_forest"
)

print("\nRandom Forest model saved successfully.")

spark.stop()
