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

targets = ["sport", "dsport", "ct_ftp_cmd"]
invalid_values = {col: {} for col in targets}

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("Processing:", file.name)

    for chunk in pd.read_csv(
        file,
        header=None,
        names=columns,
        usecols=targets,
        chunksize=50000,
        encoding="utf-8-sig",
        dtype="string"
    ):
        for col in targets:
            values = chunk[col].str.strip()
            converted = pd.to_numeric(values, errors="coerce")

            invalid = values.notna() & converted.isna()

            for value, count in values[invalid].value_counts().items():
                invalid_values[col][value] = (
                    invalid_values[col].get(value, 0) + int(count)
                )

print("\n========== INVALID VALUE DETAILS ==========")

for col, values in invalid_values.items():
    print(f"\n{col}:")
    if values:
        for value, count in values.items():
            print(f"  {repr(value)} : {count}")
    else:
        print("  No invalid values")
