from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.sql.types import NumericType
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Feature_Scaling")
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

# Select numerical input columns.
excluded = {"Stime", "Ltime", "Label"}

numerical_columns = [
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, NumericType)
    and field.name not in excluded
]

# Create missing-value indicators and impute missing values.
missing_columns = {
    "ct_flw_http_mthd": "http_method_missing",
    "is_ftp_login": "ftp_login_missing",
    "ct_ftp_cmd": "ftp_cmd_missing"
}

for original, indicator in missing_columns.items():
    df = df.withColumn(
        indicator,
        when(col(original).isNull(), 1).otherwise(0)
    )

    median = df.approxQuantile(original, [0.5], 0.01)[0]
    df = df.fillna({original: median})

# Impute sport and dsport.
for column in ["sport", "dsport"]:
    median = df.approxQuantile(column, [0.5], 0.01)[0]
    df = df.fillna({column: median})

indicator_columns = list(missing_columns.values())

# Assemble numerical features and indicators separately.
numeric_assembler = VectorAssembler(
    inputCols=numerical_columns + indicator_columns,
    outputCol="numeric_features",
    handleInvalid="keep"
)

df = numeric_assembler.transform(df)

# Scale numerical features without centering.
scaler = StandardScaler(
    inputCol="numeric_features",
    outputCol="scaled_numeric_features",
    withStd=True,
    withMean=False
)

scaler_model = scaler.fit(df)
df = scaler_model.transform(df)

# Encode categorical features.
categorical_columns = ["proto", "state", "service"]

indexers = [
    StringIndexer(
        inputCol=column,
        outputCol=column + "_index",
        handleInvalid="keep"
    )
    for column in categorical_columns
]

encoder = OneHotEncoder(
    inputCols=[column + "_index" for column in categorical_columns],
    outputCols=[column + "_encoded" for column in categorical_columns],
    handleInvalid="keep"
)

encoding_pipeline = Pipeline(stages=indexers + [encoder])
encoding_model = encoding_pipeline.fit(df)
df = encoding_model.transform(df)

# Combine scaled numerical and unscaled categorical features.
final_assembler = VectorAssembler(
    inputCols=[
        "scaled_numeric_features",
        "proto_encoded",
        "state_encoded",
        "service_encoded"
    ],
    outputCol="features",
    handleInvalid="keep"
)

final_df = final_assembler.transform(df)

print("\n========== FEATURE SCALING ==========")

print("Numerical features:", len(numerical_columns))
print("Missing indicators:", len(indicator_columns))
print("Categorical columns:", len(categorical_columns))

print("\nScaled numerical feature vector:")
final_df.select("scaled_numeric_features").show(
    3, truncate=False
)

print("\nFinal assembled feature vector:")
final_df.select("features").show(3, truncate=False)

vector = final_df.select("features").first()["features"]

print("\nTotal feature dimensions:", vector.size)
print("Total records:", final_df.count())

spark.stop()
