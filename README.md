# Distributed Network Intrusion Detection and Attack Pattern Classification Using Big Data Analytics

A distributed network intrusion detection system built using Apache Hadoop, Apache Spark, and Machine Learning. It analyzes network traffic, identifies normal and malicious activity, classifies attack categories, and presents results through an interactive Streamlit dashboard.

## Features

- Distributed data processing using Apache Spark.
- Hadoop HDFS integration for storing datasets and trained models.
- Binary classification: Normal or Attack.
- Multiclass classification of attack categories.
- Random Forest machine learning models.
- Interactive Streamlit dashboard.
- Attack distribution visualizations and downloadable prediction results.

## Technology Stack

- Python
- Apache Hadoop 3.3.6
- Apache Spark 4.3.0
- PySpark
- Streamlit
- Pandas
- PyArrow
- Random Forest Classification

## Dataset

This project uses the UNSW-NB15 network intrusion detection dataset, containing approximately 2.05 million records and 49 features.

Dataset files are excluded from this repository because of their size. Obtain the dataset separately and place the required files in the project's data directory.

## Project Structure

```text
network_intrusion_detection/
├── app.py
├── config/
│   └── NUSW-NB15_features.csv
├── docs/
├── results/
├── src/
├── requirements.txt
├── README.md
└── .gitignore
