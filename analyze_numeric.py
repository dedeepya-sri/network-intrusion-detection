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
    "ct_dst_src_ltm"
]

stats = {
    col: {"min": float("inf"), "max": float("-inf"),
          "negative": 0, "zero": 0, "valid": 0}
    for col in numeric_columns
}

for file in sorted(DATA_DIR.glob("UNSW-NB15_*.csv")):
    print("Processing:", file.name)

    for chunk in pd.read_csv(
        file,
        header=None,
        names=columns,
        usecols=numeric_columns,
        chunksize=50000,
        encoding="utf-8-sig",
        dtype="string"
    ):

        for col in numeric_columns:
            values = chunk[col].str.strip()

            # Convert hexadecimal port values if present.
            if col in ["sport", "dsport"]:
                values = values.map(
                    lambda x: (
                        str(int(x, 16))
                        if isinstance(x, str) and x.lower().startswith("0x")
                        else x
                    )
                )

            numeric = pd.to_numeric(values, errors="coerce").dropna()

            if numeric.empty:
                continue

            stats[col]["min"] = min(
                stats[col]["min"], float(numeric.min())
            )
            stats[col]["max"] = max(
                stats[col]["max"], float(numeric.max())
            )
            stats[col]["negative"] += int((numeric < 0).sum())
            stats[col]["zero"] += int((numeric == 0).sum())
            stats[col]["valid"] += len(numeric)

print("\n========== NUMERICAL FEATURE ANALYSIS ==========")

for col, result in stats.items():
    if result["valid"] > 0:
        print(f"\n{col}")
        print("  Minimum:", result["min"])
        print("  Maximum:", result["max"])
        print("  Negative values:", f'{result["negative"]:,}')
        print("  Zero values:", f'{result["zero"]:,}')
        print("  Valid values:", f'{result["valid"]:,}')

print("\n========== ANALYSIS COMPLETE ==========")
