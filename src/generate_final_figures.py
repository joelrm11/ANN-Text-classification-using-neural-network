from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

# Figure 8: Overall model performance

models = ["CNN", "BiLSTM + Attention", "DistilBERT"]

metrics = {
    "Accuracy": [86.65, 86.18, 90.96],
    "Precision": [87.99, 86.06, 90.00],
    "Recall": [84.90, 86.36, 92.16],
    "F1-score": [86.41, 86.21, 91.07]
}

x = np.arange(len(models))
width = 0.19

fig, ax = plt.subplots(figsize=(11, 6))

for i, (metric, values) in enumerate(metrics.items()):

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=metric
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

ax.set_xlabel("Model")
ax.set_ylabel("Performance (%)")
ax.set_title("Sentiment Classification Performance Comparison")

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=4,
    frameon=False
)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_performance_comparison.png")
plt.close()

print("Model performance comparison saved!")

# Figure 9: Random seed stability

seeds = ["42", "123", "2026"]

cnn_accuracy = np.array([
    86.65, 86.19, 85.51
])

bilstm_accuracy = np.array([
    86.18, 86.27, 85.83
])

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    seeds,
    cnn_accuracy,
    marker="o",
    linewidth=2,
    label="CNN"
)

ax.plot(
    seeds,
    bilstm_accuracy,
    marker="s",
    linewidth=2,
    label="BiLSTM + Attention"
)

for i, value in enumerate(cnn_accuracy):

    offset = 12 if value >= bilstm_accuracy[i] else -20

    ax.annotate(
        f"{value:.2f}%",
        (i, value),
        xytext=(0, offset),
        textcoords="offset points",
        ha="center",
        color="tab:blue",
        fontsize=10
    )

for i, value in enumerate(bilstm_accuracy):

    offset = 12 if value > cnn_accuracy[i] else -20

    ax.annotate(
        f"{value:.2f}%",
        (i, value),
        xytext=(0, offset),
        textcoords="offset points",
        ha="center",
        color="tab:orange",
        fontsize=10
    )
    
ax.set_xlabel("Random seed")
ax.set_ylabel("Test accuracy (%)")
ax.set_title("Model Stability Across Random Seeds")
ax.set_ylim(85.0, 87.2)

ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "random_seed_stability.png")
plt.close()

print("Random seed stability figure saved!")

# Figure 10: Dropout sensitivity

dropout_rates = ["0.3", "0.5", "0.7"]

validation_accuracy = [
    87.30, 86.88, 85.64
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    dropout_rates,
    validation_accuracy,
    color=["seagreen", "steelblue", "steelblue"],
    width=0.5
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.set_xlabel("Dropout rate")
ax.set_ylabel("Best validation accuracy (%)")
ax.set_title("Effect of Dropout Rate on CNN Performance")
ax.set_ylim(0, 100)

ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cnn_dropout_comparison.png")
plt.close()

print("Dropout comparison figure saved!")

# Figure 11: Error rates by common review length groups

models = ["CNN", "BiLSTM + Attention", "DistilBERT"]

short_error_rates = [
    11.54, 11.95, 6.99
]

long_error_rates = [
    17.67, 18.28, 13.94
]

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    short_error_rates,
    width,
    label="256 or fewer regex tokens",
    color="steelblue"
)

bars2 = ax.bar(
    x + width / 2,
    long_error_rates,
    width,
    label="More than 256 regex tokens",
    color="darkorange"
)

ax.bar_label(bars1, fmt="%.2f%%", padding=3)
ax.bar_label(bars2, fmt="%.2f%%", padding=3)

ax.set_xlabel("Model")
ax.set_ylabel("Classification error rate (%)")
ax.set_title("Classification Error Rates by Review Length")

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 22)

ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "review_length_error_comparison.png")
plt.close()

print("Review length error comparison saved!")

# Figure 12: Shared classification errors

from matplotlib.patches import Circle

fig, ax = plt.subplots(figsize=(9, 8))

circles = [
    (0.38, 0.64, "steelblue"),
    (0.62, 0.64, "seagreen"),
    (0.50, 0.41, "darkorange")
]

for x, y, color in circles:

    circle = Circle(
        (x, y),
        0.25,
        facecolor=color,
        edgecolor=color,
        alpha=0.25,
        linewidth=2
    )

    ax.add_patch(circle)

# Model names
ax.text(0.24, 0.92, "CNN",
        ha="center", fontsize=13, fontweight="bold")

ax.text(0.76, 0.92, "BiLSTM + Attention",
        ha="center", fontsize=13, fontweight="bold")

ax.text(0.50, 0.11, "DistilBERT",
        ha="center", fontsize=13, fontweight="bold")

# Mutually exclusive error categories
regions = [
    (0.23, 0.68, 1122),
    (0.77, 0.68, 1210),
    (0.50, 0.27, 762),
    (0.50, 0.76, 1050),
    (0.34, 0.46, 304),
    (0.66, 0.46, 333),
    (0.50, 0.56, 861)
]

for x, y, count in regions:

    ax.text(
        x, y, f"{count:,}",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold"
    )

ax.text(
    0.50, 0.045,
    "All three models correct: 19,358 / 25,000",
    ha="center",
    fontsize=11
)

ax.set_title(
    "Shared and Unique Classification Errors",
    fontsize=15,
    pad=20
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.axis("off")

fig.text(
    0.5, 0.02,
    "Circle areas are illustrative, not proportional to error counts.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(OUTPUT_DIR / "shared_classification_errors.png")
plt.close()

print("Shared classification error diagram saved!")

print("\nAll five additional figures generated successfully!")
print("Saved in:", OUTPUT_DIR.resolve())

