from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, desc

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Multiclass_Inspection")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

path = "hdfs://localhost:9000/network_intrusion_detection/raw/*.csv.gz"

df = spark.read.option(
    "header", True
).option(
    "inferSchema", True
).csv(path)

print("\n========== DATASET INFORMATION ==========")
print("Total records:", df.count())
print("Total columns:", len(df.columns))

print("\n========== ATTACK CATEGORY DISTRIBUTION ==========")

distribution = (
    df.groupBy("attack_cat")
    .agg(count("*").alias("records"))
    .orderBy(desc("records"))
)

distribution.show(20, truncate=False)

print("\n========== MISSING ATTACK CATEGORIES ==========")

missing = df.filter(
    col("attack_cat").isNull() |
    (col("attack_cat") == "")
).count()

print("Missing attack categories:", missing)

spark.stop()
