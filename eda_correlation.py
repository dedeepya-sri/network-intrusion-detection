from pyspark.sql import SparkSession
from pyspark.sql.types import (
    IntegerType,
    LongType,
    FloatType,
    DoubleType,
    DecimalType
)
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
import pandas as pd

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Correlation_EDA")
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

excluded = ["Label", "attack_cat", "Stime", "Ltime"]

numeric_types = (
    IntegerType,
    LongType,
    FloatType,
    DoubleType,
    DecimalType
)

features = [
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, numeric_types)
    and field.name not in excluded
]

print("\n========== CORRELATION ANALYSIS ==========")
print("Numerical features:", len(features))

# Match the zero-imputation used for missing numerical values
clean_df = df.fillna(0, subset=features)

assembler = VectorAssembler(
    inputCols=features,
    outputCol="features",
    handleInvalid="skip"
)

vector_df = assembler.transform(clean_df).select("features")

# Sample for a more manageable local correlation calculation
sample_df = vector_df.sample(
    withReplacement=False,
    fraction=0.10,
    seed=42
)

print("Calculating correlation matrix...")

correlation = Correlation.corr(
    sample_df,
    "features",
    method="pearson"
).first()[0]

matrix = correlation.toArray()

correlation_df = pd.DataFrame(
    matrix,
    index=features,
    columns=features
)

print("\n========== TOP CORRELATED FEATURE PAIRS ==========")

pairs = []

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        pairs.append((
            features[i],
            features[j],
            matrix[i][j],
            abs(matrix[i][j])
        ))

pairs.sort(key=lambda x: x[3], reverse=True)

for first, second, value, _ in pairs[:15]:
    print(f"{first:20} | {second:20} | {value:.4f}")

print("\nSample records used:", sample_df.count())

spark.stop()
