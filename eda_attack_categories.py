from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, round

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Attack_Category_EDA")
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

print("\n========== ATTACK CATEGORY DISTRIBUTION ==========")

distribution = (
    df.groupBy("attack_cat")
    .agg(count("*").alias("Records"))
    .withColumn(
        "Percentage",
        round(col("Records") / total * 100, 2)
    )
    .orderBy(col("Records").desc())
)

distribution.show(20, truncate=False)

print("Total records:", total)
print("Number of attack categories:", distribution.count())

spark.stop()
