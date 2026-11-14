from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Feature_Selection")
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

# Columns excluded from model inputs
excluded_columns = [
    "srcip",
    "dstip",
    "Stime",
    "Ltime",
    "Label",
    "attack_cat"
]

# Select input features
feature_columns = [
    c for c in df.columns
    if c not in excluded_columns
]

# Identify categorical features
categorical_columns = [
    "proto",
    "state",
    "service"
]

# Identify numerical features
numerical_columns = [
    c for c in feature_columns
    if c not in categorical_columns
]

print("\n========== FEATURE SELECTION ==========")

print("Total original columns:", len(df.columns))
print("Excluded columns:", excluded_columns)

print("\nTotal selected features:", len(feature_columns))
print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))

print("\nNumerical feature names:")
print(numerical_columns)

print("\nCategorical feature names:")
print(categorical_columns)

print("\nTarget columns:")
print("Binary target: Label")
print("Multiclass target: attack_cat")

print("\nSelected feature schema:")
df.select(feature_columns).printSchema()

spark.stop()
