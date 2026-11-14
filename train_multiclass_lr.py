from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Multiclass_Logistic_Regression")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/multiclass/"

train = spark.read.parquet(base + "train_processed")
test = spark.read.parquet(base + "test_processed")

print("\n========== TRAINING MULTICLASS LOGISTIC REGRESSION ==========")

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=50,
    regParam=0.01,
    elasticNetParam=0.0
)

model = lr.fit(train)

print("Training completed.")
print("Iterations:", model.summary.totalIterations)

# Evaluate on test data
predictions = model.transform(test)

evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

f1 = f1_evaluator.evaluate(predictions)

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Weighted F1 Score:", round(f1, 4))

# Save model
model.write().overwrite().save("models/multiclass_logistic_regression")

print("\nModel saved successfully.")

spark.stop()
