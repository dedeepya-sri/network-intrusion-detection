from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Multiclass_Random_Forest")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/multiclass/"

train = spark.read.parquet(base + "train_processed")
test = spark.read.parquet(base + "test_processed")

print("\n========== TRAINING MULTICLASS RANDOM FOREST ==========")

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=50,
    maxDepth=12,
    seed=42,
    featureSubsetStrategy="sqrt"
)

model = rf.fit(train)

print("Training completed.")
print("Number of trees:", model.getNumTrees)

predictions = model.transform(test)

accuracy_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

accuracy = accuracy_evaluator.evaluate(predictions)
f1 = f1_evaluator.evaluate(predictions)

print("\n========== RANDOM FOREST RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Weighted F1 Score:", round(f1, 4))

model.write().overwrite().save("models/multiclass_random_forest")

print("\nModel saved successfully.")

spark.stop()
