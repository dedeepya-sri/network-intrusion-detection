from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count
import matplotlib.pyplot as plt
import os

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("UNSW_EDA_Visualizations")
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

output_dir = "results/eda"
os.makedirs(output_dir, exist_ok=True)

def save_bar_chart(labels, values, title, xlabel, ylabel, filename, rotate=0):
    plt.figure(figsize=(11, 6))
    bars = plt.bar(labels, values)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotate, ha="right")
    plt.tight_layout()

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=8
        )

    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close()

# 1. Binary class distribution
binary = (
    df.groupBy("Label")
    .agg(count("*").alias("Records"))
    .orderBy("Label")
    .collect()
)

binary_labels = ["Normal" if r["Label"] == 0 else "Attack" for r in binary]
binary_values = [r["Records"] for r in binary]

save_bar_chart(
    binary_labels,
    binary_values,
    "Normal vs Attack Traffic Distribution",
    "Traffic Class",
    "Number of Records",
    "01_binary_class_distribution.png"
)

# 2. Attack category distribution
categories = (
    df.groupBy("attack_cat")
    .agg(count("*").alias("Records"))
    .orderBy(col("Records").desc())
    .collect()
)

save_bar_chart(
    [r["attack_cat"] for r in categories],
    [r["Records"] for r in categories],
    "Attack Category Distribution",
    "Attack Category",
    "Number of Records",
    "02_attack_category_distribution.png",
    rotate=35
)

# 3. Protocol distribution (top 10)
protocols = (
    df.groupBy("proto")
    .agg(count("*").alias("Records"))
    .orderBy(col("Records").desc())
    .limit(10)
    .collect()
)

save_bar_chart(
    [r["proto"] for r in protocols],
    [r["Records"] for r in protocols],
    "Top 10 Network Protocols",
    "Protocol",
    "Number of Records",
    "03_protocol_distribution.png"
)

# 4. Service distribution
services = (
    df.groupBy("service")
    .agg(count("*").alias("Records"))
    .orderBy(col("Records").desc())
    .collect()
)

save_bar_chart(
    [r["service"] for r in services],
    [r["Records"] for r in services],
    "Network Service Distribution",
    "Service",
    "Number of Records",
    "04_service_distribution.png",
    rotate=35
)

# 5. Connection state distribution
states = (
    df.groupBy("state")
    .agg(count("*").alias("Records"))
    .orderBy(col("Records").desc())
    .collect()
)

save_bar_chart(
    [r["state"] for r in states],
    [r["Records"] for r in states],
    "Connection State Distribution",
    "Connection State",
    "Number of Records",
    "05_connection_state_distribution.png"
)

print("\n========== VISUALIZATION COMPLETE ==========")

for filename in sorted(os.listdir(output_dir)):
    print(filename)

spark.stop()
