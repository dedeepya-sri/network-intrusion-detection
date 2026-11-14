import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("results/phase8_charts", exist_ok=True)

# 1. Attack category distribution
attack_data = {
    "Attack": [
        "Normal", "Exploits", "Generic", "Fuzzers",
        "Reconnaissance", "DoS", "Analysis",
        "Backdoor", "Shellcode", "Worms"
    ],
    "Records": [
        1959771, 27599, 25378, 21795, 13357,
        5665, 2184, 1983, 1511, 171
    ]
}

df = pd.DataFrame(attack_data)

plt.figure(figsize=(11, 6))
plt.bar(df["Attack"], df["Records"])
plt.xticks(rotation=40, ha="right")
plt.title("UNSW-NB15 Attack Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("results/phase8_charts/attack_distribution.png")
plt.close()

# 2. Protocol-wise attack distribution
protocol_data = {
    "Protocol": ["TCP", "UDP", "UNAS", "OSPF", "SCTP"],
    "Attacks": [54197, 33114, 4765, 993, 444]
}

df = pd.DataFrame(protocol_data)

plt.figure(figsize=(8, 5))
plt.bar(df["Protocol"], df["Attacks"])
plt.title("Protocol-wise Network Attacks")
plt.xlabel("Protocol")
plt.ylabel("Attack Records")
plt.tight_layout()
plt.savefig("results/phase8_charts/protocol_attacks.png")
plt.close()

# 3. Feature importance
features = pd.read_csv(
    "results/feature_analysis/feature_importance.csv"
).head(15)

plt.figure(figsize=(10, 7))
plt.barh(features["Feature"], features["Importance"])
plt.gca().invert_yaxis()
plt.title("Top 15 Network Attack Features")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("results/phase8_charts/feature_importance.png")
plt.close()

print("\n========== PHASE 8 VISUALIZATIONS ==========")
print("1. Attack distribution chart generated.")
print("2. Protocol attack chart generated.")
print("3. Feature importance chart generated.")
print("\nCharts saved in results/phase8_charts/")
