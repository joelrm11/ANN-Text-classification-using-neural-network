
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Save figures in the project root /figures folder
OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Actual training and validation accuracy from the latest runs
histories = {
    "CNN": {
        "train": [0.6348, 0.7637, 0.8072, 0.8485, 0.8709,
                  0.8938, 0.9167, 0.9358, 0.9501, 0.9608],
        "val":   [0.7764, 0.8058, 0.8362, 0.8436, 0.8598,
                  0.8620, 0.8688, 0.8586, 0.8628, 0.8630]
    },
    "BiLSTM with Attention": {
        "train": [0.7589, 0.8820, 0.9257, 0.9544,
                  0.9786, 0.9913, 0.9972, 0.9971],
        "val":   [0.8332, 0.8576, 0.8630, 0.8738,
                  0.8746, 0.8648, 0.8686, 0.8716]
    },
    "DistilBERT": {
        "train": [0.8740, 0.9358, 0.9656],
        "val":   [0.9034, 0.9072, 0.9042]
    }
}

# 1–3. Accuracy graphs
for name, values in histories.items():
    epochs = range(1, len(values["train"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, values["train"], marker="o",
             label="Training accuracy")
    plt.plot(epochs, values["val"], marker="s",
             label="Validation accuracy")

    plt.title(f"{name}: Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.5, 1.02)
    plt.xticks(list(epochs))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    filename = name.lower().replace(" ", "_") + "_accuracy.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()

# 4–6. Correct confusion matrices
confusion_matrices = {
    "CNN": np.array([[11051, 1449],
                     [1888, 10612]]),

    "BiLSTM with Attention": np.array([[10751, 1749],
                                       [1705, 10795]]),

    "DistilBERT": np.array([[11220, 1280],
                            [980, 11520]])
}

for name, matrix in confusion_matrices.items():
    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(
    matrix,
    cmap="Blues",
    vmin=0,
    vmax=12500
    )
    fig.colorbar(image, ax=ax)

    ax.set_title(f"{name}: Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticklabels(["Negative", "Positive"])

    # Add the values inside the cells
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > 6250 else "black",
                fontsize=12,
                fontweight="bold"
            )

    plt.tight_layout()

    filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()

print("All six figures generated successfully!")
print("Saved in:", OUTPUT_DIR.resolve())
