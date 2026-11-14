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

category_counts = {}

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("Processing:", file.name)

    for chunk in pd.read_csv(
        file,
        header=None,
        names=columns,
        usecols=["attack_cat"],
        chunksize=50000,
        encoding="utf-8-sig",
        dtype={"attack_cat": "string"}
    ):
        categories = chunk["attack_cat"].dropna().str.strip()

        for category, count in categories.value_counts().items():
            category_counts[category] = (
                category_counts.get(category, 0) + int(count)
            )

print("\n========== RAW ATTACK CATEGORY LABELS ==========")

for category, count in sorted(category_counts.items()):
    print(f"{repr(category)} : {count:,}")

print("\nTotal attack-category records:", sum(category_counts.values()))
