from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import StringIndexer

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Target_Preparation")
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

# Prepare binary classification target.
df = df.withColumn(
    "binary_label",
    col("Label").cast("double")
)

# Prepare multiclass classification target.
indexer = StringIndexer(
    inputCol="attack_cat",
    outputCol="multiclass_label",
    handleInvalid="keep"
)

indexer_model = indexer.fit(df)
df = indexer_model.transform(df)

print("\n========== TARGET PREPARATION ==========")

print("\nBINARY CLASSIFICATION")
print("0 = Normal")
print("1 = Attack")

df.groupBy("binary_label").count().orderBy("binary_label").show()

print("\nMULTICLASS CATEGORY MAPPING")

for index, category in enumerate(indexer_model.labels):
    print(f"{index} = {category}")

print("\nMULTICLASS CLASS DISTRIBUTION")

df.groupBy("attack_cat", "multiclass_label") \
    .count() \
    .orderBy("multiclass_label") \
    .show(20, truncate=False)

print("\n========== VALIDATION ==========")

print("Total records:", df.count())

print(
    "Missing binary targets:",
    df.filter(col("binary_label").isNull()).count()
)

print(
    "Missing multiclass targets:",
    df.filter(col("multiclass_label").isNull()).count()
)

print(
    "Invalid binary labels:",
    df.filter(~col("binary_label").isin(0.0, 1.0)).count()
)

spark.stop()
