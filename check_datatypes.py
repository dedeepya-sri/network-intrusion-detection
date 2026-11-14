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

# Columns expected to contain numeric values
numeric_columns = [
    "sport", "dsport", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "Sload", "Dload",
    "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb",
    "smeansz", "dmeansz", "trans_depth", "res_bdy_len",
    "Sjit", "Djit", "Stime", "Ltime", "Sintpkt",
    "Dintpkt", "tcprtt", "synack", "ackdat",
    "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
    "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "Label"
]

invalid_counts = {col: 0 for col in numeric_columns}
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

        total_records += len(chunk)

        for col in numeric_columns:
            values = chunk[col].str.strip()

            # Convert to numeric; unexpected values become NaN.
            converted = pd.to_numeric(values, errors="coerce")

            # Count invalid values, excluding genuinely missing values.
            invalid = values.notna() & converted.isna()

            invalid_counts[col] += int(invalid.sum())

print("\n========== DATA TYPE VALIDATION REPORT ==========")
print("Total records:", f"{total_records:,}")

print("\nColumns containing invalid numeric values:")

found = False

for col, count in invalid_counts.items():
    if count > 0:
        found = True
        print(f"{col}: {count:,}")

if not found:
    print("No invalid numeric values found.")

print("\n========== VALIDATION COMPLETE ==========")
