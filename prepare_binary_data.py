from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Binary_Data_Preparation")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

path = "hdfs://localhost:9000/network_intrusion_detection/raw/*.csv.gz"

df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(path)
)

excluded_columns = [
    "srcip", "dstip", "Stime", "Ltime",
    "Label", "attack_cat"
]

feature_columns = [
    c for c in df.columns if c not in excluded_columns
]

df = df.withColumn(
    "binary_label",
    when(col("Label") == 0, 0.0).otherwise(1.0)
)

binary_df = df.select(
    *feature_columns,
    "binary_label"
)

print("\n========== BINARY DATASET ==========")
print("Total records:", binary_df.count())
print("Input features:", len(feature_columns))

print("\nClass distribution:")
binary_df.groupBy("binary_label").count().orderBy("binary_label").show()

print("\nSample records:")
binary_df.select("binary_label", "proto", "state", "service").show(5)

print("\nValidation:")
print("Missing labels:", binary_df.filter(col("binary_label").isNull()).count())

spark.stop()
