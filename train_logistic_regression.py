from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col
from pyspark.ml.classification import LogisticRegression

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Binary_Logistic_Regression")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/binary_split"

train_df = spark.read.parquet(base + "/train_processed")
test_df = spark.read.parquet(base + "/test_processed")

# Calculate balanced class weights using training data only.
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

print("\n========== LOGISTIC REGRESSION ==========")
print("Normal class weight:", normal_weight)
print("Attack class weight:", attack_weight)

lr = LogisticRegression(
    featuresCol="features",
    labelCol="binary_label",
    weightCol="class_weight",
    maxIter=50,
    regParam=0.01,
    elasticNetParam=0.0
)

model = lr.fit(train_df)

print("\n========== TRAINING RESULTS ==========")
print("Iterations:", model.summary.totalIterations)
print("Training objective:", model.summary.objectiveHistory[-1])

# Save trained model.
model.write().overwrite().save(
    "models/binary_logistic_regression"
)

print("\nLogistic Regression model saved successfully.")

spark.stop()
