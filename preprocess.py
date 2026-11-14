import pandas as pd
from pathlib import Path

# Project paths
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 49-column UNSW-NB15 schema
COLUMNS = [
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

# Port conversion and validation
def clean_port(value):
    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if value == "-" or value == "":
        return pd.NA

    try:
        if value.lower().startswith("0x"):
            value = int(value, 16)
        else:
            value = int(float(value))

        if 0 <= value <= 65535:
            return value

        return pd.NA

    except (ValueError, TypeError):
        return pd.NA


# Process one file at a time
for file_number in range(1, 5):

    input_file = RAW_DIR / f"UNSW-NB15_{file_number}.csv"
    output_file = OUTPUT_DIR / f"UNSW-NB15_{file_number}_cleaned.csv.gz"

    print(f"\nProcessing: {input_file}")

    total_rows = 0
    total_attacks = 0

    # Read input in chunks to control memory
    reader = pd.read_csv(
        input_file,
        header=None,
        names=COLUMNS,
        chunksize=50000,
        encoding="utf-8-sig",
        low_memory=False
    )

    first_chunk = True

    for chunk in reader:

        # Standardize attack categories
        chunk["attack_cat"] = chunk["attack_cat"].astype("string").str.strip()

        # Normalize inconsistent category spelling
        chunk["attack_cat"] = chunk["attack_cat"].replace({
            "Backdoors": "Backdoor"
        })

        # Assign Normal category to normal traffic
        chunk.loc[chunk["Label"] == 0, "attack_cat"] = "Normal"

        # Clean source and destination ports
        chunk["sport"] = chunk["sport"].apply(clean_port).astype("Int64")
        chunk["dsport"] = chunk["dsport"].apply(clean_port).astype("Int64")

        # Convert empty strings to missing values
        for col in ["ct_ftp_cmd"]:
            chunk[col] = chunk[col].replace(r"^\s*$", pd.NA, regex=True)

        # Write compressed output incrementally
        chunk.to_csv(
            output_file,
            index=False,
            mode="wt" if first_chunk else "at",
            header=first_chunk,
            compression="gzip"
        )

        first_chunk = False

        total_rows += len(chunk)
        total_attacks += int((chunk["Label"] == 1).sum())

        print(f"Processed {total_rows:,} rows", end="\r")

    print(f"\nCompleted file {file_number}")
    print(f"Rows processed: {total_rows:,}")
    print(f"Attack records: {total_attacks:,}")
    print(f"Output: {output_file}")

print("\nAll four files processed successfully.")
