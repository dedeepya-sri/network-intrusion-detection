from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Missing_Value_Handling")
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

# Calculate median values
columns = ["sport", "dsport"]

medians = df.approxQuantile(columns, [0.5], 0.01)

print("\n========== MEDIAN IMPUTATION ==========")

for column, values in zip(columns, medians):
    median_value = round(values[0])

    print(f"{column} median: {median_value}")

    df = df.fillna({column: median_value})

# Verify missing values
print("\n========== MISSING VALUES AFTER IMPUTATION ==========")

for column in columns:
    missing = df.filter(col(column).isNull()).count()
    print(f"{column}: {missing}")

spark.stop()
