from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    Imputer
)
from pyspark.sql.functions import col

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Multiclass_Preprocessing")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

base = "hdfs://localhost:9000/network_intrusion_detection/multiclass/"

train = spark.read.parquet(base + "train")
test = spark.read.parquet(base + "test")

# Separate feature types
categorical_cols = ["proto", "state", "service"]

excluded_cols = ["attack_cat"]

numeric_cols = [
    c for c in train.columns
    if c not in categorical_cols + excluded_cols
]

# Handle missing numeric values
imputed_cols = [c + "_imputed" for c in numeric_cols]

imputer = Imputer(
    inputCols=numeric_cols,
    outputCols=imputed_cols
).setStrategy("median")

# Convert categorical columns into numerical indexes
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=c + "_index",
        handleInvalid="keep"
    )
    for c in categorical_cols
]

# One-hot encode categorical features
encoder = OneHotEncoder(
    inputCols=[c + "_index" for c in categorical_cols],
    outputCols=[c + "_encoded" for c in categorical_cols],
    handleInvalid="keep"
)

# Assemble all features
assembler = VectorAssembler(
    inputCols=imputed_cols + [
        c + "_encoded" for c in categorical_cols
    ],
    outputCol="features",
    handleInvalid="keep"
)

# Encode target labels
label_indexer = StringIndexer(
    inputCol="attack_cat",
    outputCol="label",
    handleInvalid="keep"
)

pipeline = Pipeline(stages=[
    imputer,
    *indexers,
    encoder,
    assembler,
    label_indexer
])

# Fit ONLY on training data
model = pipeline.fit(train)

# Transform training and testing data
train_processed = model.transform(train).select(
    "features", "label", "attack_cat"
)

test_processed = model.transform(test).select(
    "features", "label", "attack_cat"
)

# Save preprocessing model
model.write().overwrite().save("models/multiclass_preprocessing")

# Save processed datasets to HDFS
train_processed.write.mode("overwrite").parquet(
    base + "train_processed"
)

test_processed.write.mode("overwrite").parquet(
    base + "test_processed"
)

print("\n========== PREPROCESSING RESULTS ==========")
print("Training records:", train_processed.count())
print("Testing records:", test_processed.count())
print("Feature dimensions:", train_processed.first()["features"].size)

print("\n========== TARGET LABEL MAPPING ==========")

for category, index in zip(
    model.stages[-1].labels,
    range(len(model.stages[-1].labels))
):
    print(category, "=", index)

print("\nPreprocessing completed successfully.")

spark.stop()
