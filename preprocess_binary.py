from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Leakage_Safe_Preprocessing")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/binary_split"

train_df = spark.read.parquet(base + "/train")
test_df = spark.read.parquet(base + "/test")

categorical = ["proto", "state", "service"]

missing_columns = [
    "ct_flw_http_mthd",
    "is_ftp_login",
    "ct_ftp_cmd"
]

numerical = [
    c for c, dtype in train_df.dtypes
    if dtype in ("int", "bigint", "double", "float")
    and c not in ["binary_label"]
]

# Create missing-value indicators before imputation.
for c in missing_columns:
    train_df = train_df.withColumn(
        c + "_missing",
        when(col(c).isNull(), 1.0).otherwise(0.0)
    )
    test_df = test_df.withColumn(
        c + "_missing",
        when(col(c).isNull(), 1.0).otherwise(0.0)
    )

# Impute numerical columns using training data only.
imputed_columns = [c + "_imputed" for c in numerical]

imputer = Imputer(
    inputCols=numerical,
    outputCols=imputed_columns
).setStrategy("median")

# Encode categorical columns.
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=c + "_index",
        handleInvalid="keep"
    )
    for c in categorical
]

encoder = OneHotEncoder(
    inputCols=[c + "_index" for c in categorical],
    outputCols=[c + "_encoded" for c in categorical],
    handleInvalid="keep"
)

feature_columns = (
    imputed_columns
    + [c + "_missing" for c in missing_columns]
    + [c + "_encoded" for c in categorical]
)

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features",
    handleInvalid="keep"
)

pipeline = Pipeline(
    stages=[imputer] + indexers + [encoder, assembler]
)

# IMPORTANT: Fit only on training data.
model = pipeline.fit(train_df)

train_processed = model.transform(train_df).select(
    "features", "binary_label"
)

test_processed = model.transform(test_df).select(
    "features", "binary_label"
)

print("\n========== PREPROCESSING RESULTS ==========")
print("Numerical features:", len(numerical))
print("Categorical features:", len(categorical))
print("Missing indicators:", len(missing_columns))

print("\nTraining records:", train_processed.count())
print("Testing records:", test_processed.count())

print("\nSample feature vector:")
train_processed.select("features").show(1, truncate=False)

print("\nFeature vector dimensions:")
print(train_processed.select("features").first()["features"].size)

# Save preprocessing model for reuse.
model.write().overwrite().save(
    "models/binary_preprocessing"
)

# Save transformed datasets to HDFS.
train_processed.write.mode("overwrite").parquet(
    base + "/train_processed"
)

test_processed.write.mode("overwrite").parquet(
    base + "/test_processed"
)

print("\nPreprocessing model and transformed datasets saved.")

spark.stop()
