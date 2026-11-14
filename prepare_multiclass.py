from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("Prepare_Multiclass_Dataset")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

input_path = "hdfs://localhost:9000/network_intrusion_detection/raw/*.csv.gz"
output_path = "hdfs://localhost:9000/network_intrusion_detection/multiclass/prepared"

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(input_path)
)

excluded_columns = [
    "srcip", "dstip", "Stime", "Ltime", "Label"
]

feature_columns = [
    c for c in df.columns
    if c not in excluded_columns + ["attack_cat"]
]

prepared = (
    df.select(
        *[col(c) for c in feature_columns],
        col("attack_cat").cast("string").alias("attack_cat")
    )
    .filter(
        col("attack_cat").isNotNull() &
        (col("attack_cat") != "")
    )
)

print("\n========== MULTICLASS DATASET ==========")
print("Total records:", prepared.count())
print("Input features:", len(feature_columns))
print("Target column: attack_cat")

print("\n========== DATASET SCHEMA ==========")
prepared.printSchema()

prepared.write.mode("overwrite").parquet(output_path)

print("\nSaved prepared dataset to:", output_path)

spark.stop()
