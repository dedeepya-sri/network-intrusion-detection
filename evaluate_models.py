from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, sum as spark_sum
from pyspark.ml.classification import (
    LogisticRegressionModel,
    RandomForestClassificationModel,
    GBTClassificationModel
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import os
import csv

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Model_Evaluation")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/binary_split"

test_df = spark.read.parquet(base + "/test_processed")

models = {
    "Logistic Regression": LogisticRegressionModel.load(
        "models/binary_logistic_regression"
    ),
    "Random Forest": RandomForestClassificationModel.load(
        "models/binary_random_forest"
    ),
    "Gradient-Boosted Tree": GBTClassificationModel.load(
        "models/binary_gbt"
    )
}

evaluator = BinaryClassificationEvaluator(
    labelCol="binary_label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

results = []

for name, model in models.items():

    print(f"\n========== {name.upper()} ==========")

    predictions = model.transform(test_df)

    counts = predictions.agg(
        spark_sum(
            when((col("binary_label") == 1.0) &
                 (col("prediction") == 1.0), 1).otherwise(0)
        ).alias("TP"),

        spark_sum(
            when((col("binary_label") == 0.0) &
                 (col("prediction") == 1.0), 1).otherwise(0)
        ).alias("FP"),

        spark_sum(
            when((col("binary_label") == 0.0) &
                 (col("prediction") == 0.0), 1).otherwise(0)
        ).alias("TN"),

        spark_sum(
            when((col("binary_label") == 1.0) &
                 (col("prediction") == 0.0), 1).otherwise(0)
        ).alias("FN")
    ).first()

    tp = counts["TP"]
    fp = counts["FP"]
    tn = counts["TN"]
    fn = counts["FN"]

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )
    specificity = tn / (tn + fp) if (tn + fp) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0

    auc = evaluator.evaluate(predictions)

    print("True Positives:", tp)
    print("False Positives:", fp)
    print("True Negatives:", tn)
    print("False Negatives:", fn)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Attack Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Specificity:", round(specificity, 4))
    print("False Negative Rate:", round(fnr, 4))
    print("ROC-AUC:", round(auc, 4))

    results.append({
        "Model": name,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Attack_Recall": recall,
        "F1_Score": f1,
        "Specificity": specificity,
        "False_Negative_Rate": fnr,
        "ROC_AUC": auc
    })

os.makedirs("results/model_evaluation", exist_ok=True)

with open(
    "results/model_evaluation/model_comparison.csv",
    "w",
    newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nModel comparison saved to:")
print("results/model_evaluation/model_comparison.csv")

spark.stop()
