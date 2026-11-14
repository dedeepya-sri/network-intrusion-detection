from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Missing_Indicators")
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

# Columns requiring missing-value indicators
columns = {
    "ct_flw_http_mthd": "http_method_missing",
    "is_ftp_login": "ftp_login_missing",
    "ct_ftp_cmd": "ftp_cmd_missing"
}

print("\n========== MISSING INDICATORS ==========")

for original, indicator in columns.items():

    # Record missingness before imputation
    df = df.withColumn(
        indicator,
        when(col(original).isNull(), 1).otherwise(0)
    )

    # Calculate median using non-null values
    median = df.approxQuantile(original, [0.5], 0.01)[0]

    print(f"{original} median: {median}")

    # Replace missing values
    df = df.fillna({original: median})

print("\n========== VERIFICATION ==========")

for original, indicator in columns.items():

    missing = df.filter(col(original).isNull()).count()

    print(f"{original} remaining missing: {missing}")

    print(f"{indicator} distribution:")
    df.groupBy(indicator).count().show()

print("Total records:", df.count())

spark.stop()
