from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_Categorical_Encoding")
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

pipeline = Pipeline(stages=indexers + [encoder])

model = pipeline.fit(df)
encoded_df = model.transform(df)

print("\n========== CATEGORICAL ENCODING ==========")

for column in categorical_columns:
    print(f"\n{column}:")
    encoded_df.select(
        column,
        column + "_index",
        column + "_encoded"
    ).show(5, truncate=False)

print("\nTotal records:", encoded_df.count())

spark.stop()
