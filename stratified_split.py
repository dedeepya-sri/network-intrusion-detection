from pyspark.sql import SparkSession
from pyspark.sql.functions import monotonically_increasing_id

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Stratified_Split")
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

# Generate a temporary unique row identifier.
df = df.withColumn("_row_id", monotonically_increasing_id())

# Define an 80:20 stratified split.
categories = [
    row["attack_cat"]
    for row in df.select("attack_cat").distinct().collect()
]

fractions = {category: 0.8 for category in categories}

train_df = df.sampleBy(
    "attack_cat",
    fractions=fractions,
    seed=42
)

# Identify training records and select the remaining records for testing.
train_ids = train_df.select("_row_id")

test_df = df.join(
    train_ids,
    on="_row_id",
    how="left_anti"
)

print("\n========== STRATIFIED SPLIT ==========")

print("Total records:", df.count())
print("Training records:", train_df.count())
print("Testing records:", test_df.count())

print("\nTRAINING CLASS DISTRIBUTION")

train_df.groupBy("attack_cat").count().orderBy("attack_cat").show(
    20, truncate=False
)

print("\nTESTING CLASS DISTRIBUTION")

test_df.groupBy("attack_cat").count().orderBy("attack_cat").show(
    20, truncate=False
)

print("\n========== VALIDATION ==========")

print("Training + testing:", train_df.count() + test_df.count())

spark.stop()
