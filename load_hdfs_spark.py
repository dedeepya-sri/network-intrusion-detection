from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_HDFS_Data_Load")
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

print("\n========== HDFS DATA LOAD ==========")
print("Total records:", df.count())
print("Total columns:", len(df.columns))

print("\n========== SCHEMA ==========")
df.printSchema()

print("\n========== BINARY CLASS DISTRIBUTION ==========")
df.groupBy("Label").count().orderBy("Label").show()

print("\n========== SAMPLE RECORDS ==========")
df.select("Label", "attack_cat", "proto", "service").show(5, truncate=False)

spark.stop()
