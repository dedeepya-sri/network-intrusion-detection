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

seen = set()
total_records = 0
duplicate_records = 0

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("Processing:", file.name)

    for chunk in pd.read_csv(
        file,
        header=None,
        names=columns,
        chunksize=10000,
        encoding="utf-8-sig",
        dtype="string"
    ):
        total_records += len(chunk)

        # Generate a hash for every complete row.
        hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        )

        # Count duplicates within this chunk and across previous chunks.
        for row_hash in hashes:
            value = int(row_hash)

            if value in seen:
                duplicate_records += 1
            else:
                seen.add(value)

print("\n========== DUPLICATE RECORD REPORT ==========")
print("Total records:", f"{total_records:,}")
print("Duplicate records:", f"{duplicate_records:,}")
print("Unique records:", f"{total_records - duplicate_records:,}")

percentage = (duplicate_records / total_records) * 100

print(f"Duplicate percentage: {percentage:.2f}%")
