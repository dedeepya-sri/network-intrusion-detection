import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

columns = [
    "srcip", "sport", "dstip", "dsport", "proto", "state",
    "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss",
    "dloss", "service", "Sload", "Dload", "Spkts", "Dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "trans_depth", "res_bdy_len", "Sjit", "Djit", "Stime",
    "Ltime", "Sintpkt", "Dintpkt", "tcprtt", "synack",
    "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "attack_cat", "Label"
]

missing_counts = pd.Series(0, index=columns, dtype="int64")
total_records = 0

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("Processing:", file.name)

    for chunk in pd.read_csv(
        file,
        header=None,
        names=columns,
        chunksize=50000,
        encoding="utf-8-sig",
        dtype="string"
    ):
        missing_counts += chunk.isna().sum()
        total_records += len(chunk)

print("\n========== DATASET MISSING VALUE REPORT ==========")
print("Total records:", f"{total_records:,}")

print("\nColumns containing missing values:")

for column, count in missing_counts.items():
    if count > 0:
        percentage = (count / total_records) * 100
        print(f"{column}: {count:,} ({percentage:.2f}%)")

print("\nTotal missing values:", f"{missing_counts.sum():,}")
print("Columns with missing values:", (missing_counts > 0).sum())
