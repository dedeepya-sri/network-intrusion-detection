from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegressionModel, RandomForestClassificationModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import os
import csv

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Multiclass_Evaluation")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/multiclass/"

test = spark.read.parquet(base + "test_processed")

output_dir = "results/multiclass_evaluation"
os.makedirs(output_dir, exist_ok=True)

categories = [
    "Normal", "Exploits", "Generic", "Fuzzers",
    "Reconnaissance", "DoS", "Analysis", "Backdoor",
    "Shellcode", "Worms"
]

models = {
    "Logistic Regression": LogisticRegressionModel.load(
        "models/multiclass_logistic_regression"
    ),
    "Random Forest": RandomForestClassificationModel.load(
        "models/multiclass_random_forest"
    )
}

summary = []

for name, model in models.items():

    print(f"\n========== {name.upper()} ==========")

    predictions = model.transform(test)

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction"
    )

    accuracy = evaluator.setMetricName("accuracy").evaluate(predictions)
    weighted_f1 = evaluator.setMetricName("f1").evaluate(predictions)

    per_class = []

    for i, category in enumerate(categories):

        precision = evaluator.setMetricName(
            "precisionByLabel"
        ).setMetricLabel(float(i)).evaluate(predictions)

        recall = evaluator.setMetricName(
            "recallByLabel"
        ).setMetricLabel(float(i)).evaluate(predictions)

        f1 = evaluator.setMetricName(
            "fMeasureByLabel"
        ).setMetricLabel(float(i)).evaluate(predictions)

        per_class.append([category, precision, recall, f1])

    macro_f1 = sum(row[3] for row in per_class) / len(per_class)

    print("Accuracy:", round(accuracy, 4))
    print("Weighted F1:", round(weighted_f1, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nPer-class performance:")

    for category, precision, recall, f1 in per_class:
        print(
            f"{category:18} "
            f"Precision={precision:.4f} "
            f"Recall={recall:.4f} "
            f"F1={f1:.4f}"
        )

    summary.append([
        name, accuracy, weighted_f1, macro_f1
    ])

    # Save classification report
    with open(
        f"{output_dir}/{name.replace(' ', '_').lower()}_report.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["Attack Category", "Precision", "Recall", "F1"])
        writer.writerows(per_class)

    # Save confusion matrix
    matrix = (
        predictions.groupBy("label", "prediction")
        .count()
        .collect()
    )

    matrix_dict = {
        (int(row["label"]), int(row["prediction"])): row["count"]
        for row in matrix
    }

    with open(
        f"{output_dir}/{name.replace(' ', '_').lower()}_confusion_matrix.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["Actual/Predicted"] + categories)

        for i, category in enumerate(categories):
            writer.writerow(
                [category] + [
                    matrix_dict.get((i, j), 0)
                    for j in range(len(categories))
                ]
            )

    predictions.unpersist()

# Save model comparison
with open(
    f"{output_dir}/model_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow(["Model", "Accuracy", "Weighted F1", "Macro F1"])
    writer.writerows(summary)

print("\n========== MODEL COMPARISON ==========")

for row in summary:
    print(
        f"{row[0]}: Accuracy={row[1]:.4f}, "
        f"Weighted F1={row[2]:.4f}, Macro F1={row[3]:.4f}"
    )

print("\nEvaluation files saved in:", output_dir)

spark.stop()
