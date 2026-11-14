from pyspark.sql import SparkSession
from pyspark.sql.functions import col, rand, row_number, count, floor
from pyspark.sql.window import Window

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Binary_Stratified_Split")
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

excluded = ["srcip", "dstip", "Stime", "Ltime", "Label", "attack_cat"]

df = df.withColumn(
    "binary_label", col("Label").cast("double")
).select(
    *[c for c in df.columns if c not in excluded],
    "binary_label"
)

class_window = Window.partitionBy("binary_label")
order_window = class_window.orderBy(rand(42))

df = (
    df.withColumn("_row_num", row_number().over(order_window))
      .withColumn("_class_count", count("*").over(class_window))
)

train_df = df.filter(
    col("_row_num") <= floor(col("_class_count") * 0.8)
).drop("_row_num", "_class_count")

test_df = df.filter(
    col("_row_num") > floor(col("_class_count") * 0.8)
).drop("_row_num", "_class_count")

base = "hdfs://localhost:9000/network_intrusion_detection/binary_split"

train_df.write.mode("errorifexists").parquet(base + "/train")
test_df.write.mode("errorifexists").parquet(base + "/test")

print("\n========== STRATIFIED SPLIT ==========")
print("Training records:", train_df.count())
print("Testing records:", test_df.count())

print("\nTRAINING CLASS DISTRIBUTION")
train_df.groupBy("binary_label").count().orderBy("binary_label").show()

print("\nTESTING CLASS DISTRIBUTION")
test_df.groupBy("binary_label").count().orderBy("binary_label").show()

spark.stop()
