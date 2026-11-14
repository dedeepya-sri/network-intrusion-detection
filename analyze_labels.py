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

label_counts = {0: 0, 1: 0}
category_counts = {}

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("Processing:", file.name)

    for chunk in pd.read_csv(
        file,
        header=None,
        names=columns,
        usecols=["Label", "attack_cat"],
        dtype={"attack_cat": "string"},
        chunksize=50000,
        encoding="utf-8-sig"
    ):
        counts = chunk["Label"].value_counts()

        for label, count in counts.items():
            label_counts[int(label)] += int(count)

        categories = chunk["attack_cat"].dropna().str.strip()
        counts = categories.value_counts()

        for category, count in counts.items():
            category_counts[category] = (
                category_counts.get(category, 0) + int(count)
            )

print("\n========== BINARY CLASS DISTRIBUTION ==========")

for label, count in label_counts.items():
    name = "Normal" if label == 0 else "Attack"
    print(f"{name}: {count:,}")

print("\n========== ATTACK CATEGORY DISTRIBUTION ==========")

for category, count in sorted(category_counts.items()):
    print(f"{category}: {count:,}")

print("\nTotal records:", sum(label_counts.values()))
