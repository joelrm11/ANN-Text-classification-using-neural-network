import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from load_imdb import load_reviews
from preprocess_imdb import tokenize

SEED = 42
MAX_LENGTH = 256

print("Loading official IMDB dataset...")

train_texts, train_labels = load_reviews("train")
test_texts, test_labels = load_reviews("test")

print("Reproducing original training-validation split...")

X_train_texts, X_val_texts, y_train, y_val = train_test_split(
    train_texts,
    train_labels,
    test_size=0.2,
    random_state=SEED,
    stratify=train_labels
)

print("Training reviews:", len(X_train_texts))
print("Validation reviews:", len(X_val_texts))
print("Test reviews:", len(test_texts))

print("\nCalculating review lengths before truncation...")

train_lengths = np.array([
    len(tokenize(review)) for review in X_train_texts
])

val_lengths = np.array([
    len(tokenize(review)) for review in X_val_texts
])

test_lengths = np.array([
    len(tokenize(review)) for review in test_texts
])

all_lengths = np.concatenate([
    train_lengths,
    val_lengths,
    test_lengths
])

def print_statistics(name, lengths):
    print(f"\n========== {name} ==========")

    print("Number of reviews:", len(lengths))
    print("Minimum length:", np.min(lengths))
    print("Maximum length:", np.max(lengths))
    print(f"Mean length: {np.mean(lengths):.2f}")
    print(f"Median length: {np.median(lengths):.2f}")
    print(f"Standard deviation: {np.std(lengths):.2f}")

    print(f"25th percentile: {np.percentile(lengths, 25):.2f}")
    print(f"75th percentile: {np.percentile(lengths, 75):.2f}")
    print(f"95th percentile: {np.percentile(lengths, 95):.2f}")

    truncated = np.sum(lengths > MAX_LENGTH)
    percentage = truncated / len(lengths) * 100

    print("Reviews exceeding 256 tokens:", truncated)
    print(f"Percentage exceeding 256 tokens: {percentage:.2f}%")

    retained = np.minimum(lengths, MAX_LENGTH)
    removed = np.maximum(lengths - MAX_LENGTH, 0)

    print("Total original tokens:", np.sum(lengths))
    print("Total retained tokens:", np.sum(retained))
    print("Total removed tokens:", np.sum(removed))

    print(f"Percentage of tokens retained: "
          f"{np.sum(retained) / np.sum(lengths) * 100:.2f}%")
    
print_statistics("TRAINING SET", train_lengths)
print_statistics("VALIDATION SET", val_lengths)
print_statistics("TEST SET", test_lengths)
print_statistics("ALL LABELLED REVIEWS", all_lengths)

print("\n========== CLASS DISTRIBUTION ==========")

for name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", test_labels)
]:
    labels = np.array(labels)

    print(f"\n{name} set:")
    print("Positive reviews:", np.sum(labels == 1))
    print("Negative reviews:", np.sum(labels == 0))

print("\nGenerating review length histogram...")

from pathlib import Path

FIGURE_DIR = Path("results/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 6))

plt.hist(
    all_lengths,
    bins=80,
    color="steelblue",
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    MAX_LENGTH,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Maximum sequence length (256 tokens)"
)

plt.xlabel("Review length (tokens)")
plt.ylabel("Number of reviews")
plt.title("IMDB Review Length Distribution")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "imdb_review_length_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Histogram saved successfully!")
print("Dataset statistics completed!")