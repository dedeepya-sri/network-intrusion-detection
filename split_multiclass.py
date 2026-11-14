from pyspark.sql import SparkSession
from pyspark.sql.functions import rand, row_number, count, col
from pyspark.sql.window import Window

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Multiclass_Split")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

input_path = "hdfs://localhost:9000/network_intrusion_detection/multiclass/prepared"

train_path = "hdfs://localhost:9000/network_intrusion_detection/multiclass/train"
test_path = "hdfs://localhost:9000/network_intrusion_detection/multiclass/test"

df = spark.read.parquet(input_path)

window = Window.partitionBy("attack_cat").orderBy(rand(seed=42))

df = (
    df.withColumn("row_num", row_number().over(window))
      .withColumn("class_count", count("*").over(
          Window.partitionBy("attack_cat")
      ))
)

train = df.filter(col("row_num") <= col("class_count") * 0.8)
test = df.filter(col("row_num") > col("class_count") * 0.8)

train = train.drop("row_num", "class_count")
test = test.drop("row_num", "class_count")

train.write.mode("overwrite").parquet(train_path)
test.write.mode("overwrite").parquet(test_path)

print("\n========== MULTICLASS DATA SPLIT ==========")
print("Training records:", train.count())
print("Testing records:", test.count())

print("\n========== TRAINING CLASS DISTRIBUTION ==========")
train.groupBy("attack_cat").count().orderBy("attack_cat").show(20)

print("\n========== TESTING CLASS DISTRIBUTION ==========")
test.groupBy("attack_cat").count().orderBy("attack_cat").show(20)

spark.stop()
