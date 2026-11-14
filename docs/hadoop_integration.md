# Phase 5: Hadoop/HDFS Integration

## Environment
- Hadoop version: 3.3.6
- Java version: OpenJDK 11.0.33 (isolated HDFS execution)
- HDFS mode: Single-node pseudo-distributed
- NameNode: localhost:9000
- DataNode: localhost:9866
- Replication factor: 1

## HDFS Configuration
Project-specific configuration was created under:
config/hadoop-hdfs/

Existing Hadoop and Hive configurations were preserved.

## Dataset Upload
HDFS destination:
 /network_intrusion_detection/raw/

Uploaded files:
1. UNSW-NB15_1_deduplicated.csv.gz
2. UNSW-NB15_2_deduplicated.csv.gz
3. UNSW-NB15_3_deduplicated.csv.gz
4. UNSW-NB15_4_deduplicated.csv.gz

Total stored size: 135,464,338 bytes.

## Integrity Verification
All four files passed gzip integrity verification directly from HDFS.

HDFS report:
- Live DataNodes: 1
- Missing blocks: 0
- Corrupt blocks: 0
- Replication factor: 1

## MapReduce Test
Hadoop WordCount was executed using a sample text file stored in HDFS.

Input:
network attack detection
network traffic analysis
Hadoop processes big data

The WordCount job completed successfully.
Output was stored in:
 /network_intrusion_detection/wordcount-output/

The output was retrieved and verified from HDFS.

## Conclusion
The project successfully established a single-node HDFS environment,
uploaded the deduplicated UNSW-NB15 dataset, verified file integrity,
and demonstrated Hadoop MapReduce processing.

Note: This is a single-node setup, not a multi-machine distributed cluster.
