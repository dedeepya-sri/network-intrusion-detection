from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, desc

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Attack_Analysis")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

path = "hdfs://localhost:9000/network_intrusion_detection/raw/*.csv.gz"

df = spark.read.option("header", True).option(
    "inferSchema", True
).csv(path)

print("\n========== ATTACK CATEGORY DISTRIBUTION ==========")

df.groupBy("attack_cat").count().orderBy(
    desc("count")
).show(20, truncate=False)

print("\n========== PROTOCOL-WISE ATTACK DISTRIBUTION ==========")

df.filter(col("Label") == 1).groupBy(
    "proto"
).agg(
    count("*").alias("attack_records")
).orderBy(
    desc("attack_records")
).show(15, truncate=False)

print("\n========== ATTACK DISTRIBUTION BY SERVICE ==========")

df.filter(col("Label") == 1).groupBy(
    "service"
).count().orderBy(
    desc("count")
).show(15, truncate=False)

spark.stop()
