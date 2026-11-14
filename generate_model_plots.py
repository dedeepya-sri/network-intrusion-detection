import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("results/model_evaluation", exist_ok=True)

df = pd.read_csv(
    "results/model_evaluation/model_comparison.csv"
)

# 1. Performance comparison
metrics = [
    "Accuracy",
    "Precision",
    "Attack_Recall",
    "F1_Score",
    "ROC_AUC"
]

plot_df = df.set_index("Model")[metrics]

ax = plot_df.plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1.05),
    width=0.8
)

ax.set_title("UNSW-NB15 Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Classification Model")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "results/model_evaluation/model_performance.png",
    dpi=300
)
plt.close()

# 2. Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (_, row) in zip(axes, df.iterrows()):

    matrix = [
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]]
    ]

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_title(row["Model"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticklabels(["Normal", "Attack"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{int(matrix[i][j]):,}",
                ha="center",
                va="center",
                color="black"
            )

fig.colorbar(image, ax=axes, shrink=0.8)
fig.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    "results/model_evaluation/confusion_matrices.png",
    dpi=300
)
plt.close()

print("Model visualizations generated successfully.")
print("Saved in results/model_evaluation/")
