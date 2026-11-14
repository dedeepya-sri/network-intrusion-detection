from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, round

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Binary_Imbalance_EDA")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

path = "data/deduplicated/UNSW-NB15_*_deduplicated.csv.gz"

df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(path)
)

total = df.count()

print("\n========== BINARY CLASS IMBALANCE ==========")

distribution = (
    df.groupBy("Label")
    .agg(count("*").alias("Records"))
    .withColumn(
        "Percentage",
        round(col("Records") / total * 100, 2)
    )
    .orderBy("Label")
)

distribution.show()

normal_count = df.filter(col("Label") == 0).count()
attack_count = df.filter(col("Label") == 1).count()

print("Total records:", total)
print("Normal records:", normal_count)
print("Attack records:", attack_count)

print(
    "Class imbalance ratio (Normal:Attack):",
    f"{normal_count / attack_count:.2f}:1"
)
print(
    "Attack percentage:",
    f"{attack_count / total * 100:.2f}",
    "%"
)

spark.stop()
