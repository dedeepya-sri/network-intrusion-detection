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

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("\n" + "=" * 60)
    print("FILE:", file.name)

    df = pd.read_csv(
        file,
        header=None,
        names=columns,
        nrows=1000,
        encoding="utf-8-sig",
        low_memory=False
    )

    print("\nShape:", df.shape)
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nLabel distribution:")
    print(df["Label"].value_counts(dropna=False))

    print("\nAttack categories:")
    print(df["attack_cat"].value_counts(dropna=False))
