import os

os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"
os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ.get("PATH", "")

import streamlit as st
import pandas as pd
import tempfile
import csv

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, expr
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassificationModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

HDFS_BASE = "hdfs://localhost:9000/user/anits-csm/models"

BINARY_PREPROCESSING = HDFS_BASE + "/binary_preprocessing"
BINARY_MODEL = HDFS_BASE + "/binary_random_forest"

MULTI_PREPROCESSING = HDFS_BASE + "/multiclass_preprocessing"
MULTI_MODEL = HDFS_BASE + "/multiclass_random_forest"

FEATURE_METADATA = "config/NUSW-NB15_features.csv"

DROP_COLUMNS = [
    "srcip",
    "dstip",
    "Stime",
    "Ltime",
    "Label",
    "attack_cat"
]

MISSING_INDICATOR_COLUMNS = [
    "ct_flw_http_mthd",
    "is_ftp_login",
    "ct_ftp_cmd"
]


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Distributed Network Intrusion Detection System")

st.markdown(
    """
    **Big Data Analytics using Apache Hadoop,
    Apache Spark and Random Forest Classification**
    """
)

st.divider()


# ============================================================
# 3. SPARK SESSION
# ============================================================

@st.cache_resource
def get_spark():

    return (
        SparkSession.builder
        .master("local[2]")
        .appName("NetworkIntrusionDashboard")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


# ============================================================
# 4. LOAD TRAINED MODELS FROM HDFS
# ============================================================

@st.cache_resource
def load_models():

    binary_pre = PipelineModel.load(
        BINARY_PREPROCESSING
    )

    binary_rf = RandomForestClassificationModel.load(
        BINARY_MODEL
    )

    multi_pre = PipelineModel.load(
        MULTI_PREPROCESSING
    )

    multi_rf = RandomForestClassificationModel.load(
        MULTI_MODEL
    )

    # Exclude the final attack-category label indexing stage.
    # The category is unknown when making predictions.

    multi_feature_pipeline = PipelineModel(
        stages=multi_pre.stages[:-1]
    )

    attack_labels = multi_pre.stages[-1].labels

    return (
        binary_pre,
        binary_rf,
        multi_feature_pipeline,
        multi_rf,
        attack_labels
    )


# ============================================================
# 5. LOAD NUMERIC FEATURE INFORMATION
# ============================================================

@st.cache_data
def get_numeric_columns():

    numeric_columns = []

    with open(
        FEATURE_METADATA,
        newline="",
        encoding="cp1252"
    ) as f:

        metadata = csv.DictReader(f)

        for row in metadata:

            name = (
                row["Name"]
                .strip()
                .replace(" ", "")
            )

            column_type = (
                row.get("Type ", row.get("Type", ""))
                .strip()
                .lower()
            )

            if column_type in ["integer", "float"]:

                numeric_columns.append(name)

    return numeric_columns


# ============================================================
# 6. FILE UPLOAD
# ============================================================

st.subheader("Upload Network Traffic Dataset")

uploaded_file = st.file_uploader(
    "Upload a UNSW-NB15 CSV file",
    type=["csv"]
)


# ============================================================
# 7. MAIN ANALYSIS
# ============================================================

if uploaded_file is not None:

    st.success(
        f"Uploaded file: {uploaded_file.name}"
    )

    if st.button(
        "Analyze Network Traffic",
        type="primary"
    ):

        temp_path = None

        try:

            # ------------------------------------------------
            # STEP 1: INITIALIZE SPARK AND LOAD MODELS
            # ------------------------------------------------

            with st.spinner(
                "Loading Spark and trained models from HDFS..."
            ):

                spark = get_spark()

                (
                    binary_pre,
                    binary_rf,
                    multi_feature_pipeline,
                    multi_rf,
                    attack_labels
                ) = load_models()

                numeric_columns = get_numeric_columns()


            # ------------------------------------------------
            # STEP 2: SAVE AND READ UPLOADED CSV
            # ------------------------------------------------

            with st.spinner(
                "Reading uploaded network traffic..."
            ):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".csv"
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getvalue()
                    )

                    temp_path = temp_file.name

                # Explicit local filesystem path.
                # Prevents Spark from searching for the file in HDFS.

                df = (
                    spark.read
                    .option("header", "true")
                    .option("inferSchema", "true")
                    .csv("file://" + temp_path)
                )


            # ------------------------------------------------
            # STEP 3: NORMALIZE COLUMN NAMES
            # ------------------------------------------------

            # Example:
            # ct_src_ ltm becomes ct_src_ltm.

            for old_name in df.columns:

                new_name = (
                    old_name.strip()
                    .replace(" ", "")
                )

                if old_name != new_name:

                    df = df.withColumnRenamed(
                        old_name,
                        new_name
                    )


            # ------------------------------------------------
            # STEP 4: SAFELY CONVERT NUMERIC COLUMNS
            # ------------------------------------------------

            # try_cast converts valid numeric values normally.
            # Invalid values such as 0xc0a8 become NULL.

            for column in numeric_columns:

                if column in df.columns:

                    df = df.withColumn(
                        column,
                        expr(
                            f"try_cast(`{column}` AS DOUBLE)"
                        )
                    )


            # ------------------------------------------------
            # STEP 5: CREATE MISSING-VALUE INDICATORS
            # ------------------------------------------------

            # These three indicators were used during training.
            # The saved preprocessing pipelines expect them.

            for column in MISSING_INDICATOR_COLUMNS:

                if column not in df.columns:

                    raise ValueError(
                        f"Required feature column missing: {column}"
                    )

                df = df.withColumn(
                    column + "_missing",
                    when(
                        col(column).isNull(),
                        1
                    ).otherwise(0)
                )


            # ------------------------------------------------
            # STEP 6: REMOVE TARGET AND UNUSED COLUMNS
            # ------------------------------------------------

            for column in DROP_COLUMNS:

                if column in df.columns:

                    df = df.drop(column)


            # ------------------------------------------------
            # STEP 7: VALIDATE INPUT
            # ------------------------------------------------

            total = df.count()

            if total == 0:

                raise ValueError(
                    "The uploaded CSV contains no records."
                )

            st.info(
                f"Records received for analysis: {total:,}"
            )


            # ------------------------------------------------
            # STEP 8: BINARY CLASSIFICATION
            # ------------------------------------------------

            with st.spinner(
                "Detecting normal and malicious traffic..."
            ):

                binary_features = binary_pre.transform(df)

                binary_predictions = binary_rf.transform(
                    binary_features
                )

                binary_values = (
                    binary_predictions
                    .select("prediction")
                    .toPandas()["prediction"]
                    .astype(int)
                )


            # ------------------------------------------------
            # STEP 9: MULTICLASS CLASSIFICATION
            # ------------------------------------------------

            with st.spinner(
                "Identifying attack categories..."
            ):

                multi_features = (
                    multi_feature_pipeline.transform(df)
                )

                multi_predictions = multi_rf.transform(
                    multi_features
                )

                multi_values = (
                    multi_predictions
                    .select("prediction")
                    .toPandas()["prediction"]
                    .astype(int)
                )


            # ------------------------------------------------
            # STEP 10: COMBINE PREDICTIONS
            # ------------------------------------------------

            results = pd.DataFrame()

            results["Record"] = range(1, total + 1)

            results["Binary Prediction"] = (
                binary_values.map({
                    0: "Normal",
                    1: "Attack"
                })
            )

            predicted_categories = [
                attack_labels[index]
                for index in multi_values
            ]

            results["Attack Category"] = [
                predicted_categories[i]
                if binary_values.iloc[i] == 1
                else "Normal"
                for i in range(total)
            ]


            # ------------------------------------------------
            # STEP 11: ANALYSIS COMPLETED
            # ------------------------------------------------

            st.success(
                "Network traffic analysis completed successfully!"
            )


            # =================================================
            # DASHBOARD RESULTS
            # =================================================

            st.divider()

            st.subheader("Analysis Results")


            # ------------------------------------------------
            # KPI CALCULATIONS
            # ------------------------------------------------

            normal_count = (
                results["Binary Prediction"] == "Normal"
            ).sum()

            attack_count = (
                results["Binary Prediction"] == "Attack"
            ).sum()

            attack_percentage = (
                attack_count / total * 100
            )


            # ------------------------------------------------
            # KPI CARDS
            # ------------------------------------------------

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                f"{total:,}"
            )

            col2.metric(
                "Normal Records",
                f"{normal_count:,}"
            )

            col3.metric(
                "Detected Attacks",
                f"{attack_count:,}"
            )


            # ------------------------------------------------
            # TRAFFIC CLASSIFICATION
            # ------------------------------------------------

            st.divider()

            st.subheader("Traffic Classification")

            col1, col2 = st.columns(2)

            col1.metric(
                "Attack Traffic",
                f"{attack_percentage:.2f}%"
            )

            col2.metric(
                "Normal Traffic",
                f"{100 - attack_percentage:.2f}%"
            )

            st.progress(
                attack_percentage / 100
            )


            # ------------------------------------------------
            # ATTACK CATEGORY DISTRIBUTION
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "Attack Category Distribution"
            )

            attack_data = results[
                results["Binary Prediction"] == "Attack"
            ]

            if not attack_data.empty:

                category_counts = (
                    attack_data["Attack Category"]
                    .value_counts()
                )

                st.bar_chart(category_counts)

            else:

                st.info(
                    "No attacks detected in this dataset."
                )


            # ------------------------------------------------
            # PREDICTION DETAILS
            # ------------------------------------------------

            st.divider()

            st.subheader("Prediction Details")

            st.dataframe(
                results,
                use_container_width=True
            )


            # ------------------------------------------------
            # DOWNLOAD RESULTS
            # ------------------------------------------------

            st.download_button(
                label="Download Prediction Results",
                data=results.to_csv(index=False),
                file_name="intrusion_detection_results.csv",
                mime="text/csv"
            )


        # ====================================================
        # ERROR HANDLING
        # ====================================================

        except Exception as e:

            st.error(
                f"Analysis failed: {str(e)}"
            )

            st.exception(e)


        # ====================================================
        # CLEANUP
        # ====================================================

        finally:

            if (
                temp_path is not None
                and os.path.exists(temp_path)
            ):

                os.remove(temp_path)


else:

    st.info(
        "Upload a UNSW-NB15 CSV file to begin analysis."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Network Intrusion Detection System | "
    "Apache Hadoop | Apache Spark | "
    "PySpark MLlib | Streamlit"
)
