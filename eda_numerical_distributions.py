from pyspark.sql import SparkSession
from pyspark.sql.types import (
    IntegerType,
    LongType,
    FloatType,
    DoubleType,
    DecimalType
)

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Numerical_Distribution_EDA")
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

excluded_columns = [
    "Label",
    "attack_cat"
]

numeric_types = (
    IntegerType,
    LongType,
    FloatType,
    DoubleType,
    DecimalType
)

numeric_columns = [
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, numeric_types)
    and field.name not in excluded_columns
]

print("\n========== NUMERICAL FEATURE STATISTICS ==========")

print("Numerical features identified:", len(numeric_columns))
print("Features:", numeric_columns)

df.select(*numeric_columns).describe().show(
    truncate=False
)

print("\n========== ANALYSIS COMPLETE ==========")

spark.stop()
