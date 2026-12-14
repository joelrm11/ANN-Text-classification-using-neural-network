
import numpy as np
import torch
import torch.nn as nn
import time

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from pathlib import Path


# Configuration
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 32

DATA_DIR = Path("data/fair_experiment")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# BiLSTM with Attention architecture
class BiLSTMAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Linear(HIDDEN_DIM * 2, 1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(HIDDEN_DIM * 2, 1)

    def forward(self, x):

        embedded = self.embedding(x)

        lstm_output, _ = self.lstm(embedded)

        attention_scores = self.attention(
            lstm_output
        ).squeeze(-1)

        attention_scores = attention_scores.masked_fill(
            x == 0, -1e9
        )

        attention_weights = torch.softmax(
            attention_scores, dim=1
        )

        context = torch.sum(
            lstm_output * attention_weights.unsqueeze(-1),
            dim=1
        )

        context = self.dropout(context)

        return self.fc(context).squeeze(1)


# Load official test data
print("\nLoading official test dataset...")

data = np.load(DATA_DIR / "fair_imdb.npz")

X_test = torch.tensor(data["X_test"], dtype=torch.long)
y_test = np.array(data["y_test"])

test_dataset = TensorDataset(
    X_test,
    torch.tensor(y_test, dtype=torch.float32)
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Load best model
model = BiLSTMAttention().to(device)

model.load_state_dict(
    torch.load(
        DATA_DIR / "bilstm_best.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("\nEvaluating BiLSTM on official test set...")

all_predictions = []
all_probabilities = []

# Synchronise GPU before starting timer
if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.perf_counter()

# Model prediction loop
with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).int()

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )
        
# Synchronise GPU before stopping timer
if torch.cuda.is_available():
    torch.cuda.synchronize()

evaluation_time = time.perf_counter() - start_time

print("\n======= BiLSTM EVALUATION TIME =======")
print(f"Test evaluation time: {evaluation_time:.2f} seconds")
print(f"Test evaluation time: {evaluation_time / 60:.2f} minutes")


# Calculate evaluation metrics
accuracy = accuracy_score(y_test, all_predictions)
precision = precision_score(y_test, all_predictions)
recall = recall_score(y_test, all_predictions)
f1 = f1_score(y_test, all_predictions)

print("\n======= BiLSTM TEST RESULTS =======")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, all_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    all_predictions,
    target_names=["Negative", "Positive"]
))

# Qualitative error analysis
import json
from load_imdb import load_reviews
from preprocess_imdb import encode_review

print("\n========== BiLSTM ERROR ANALYSIS ==========")

print("Loading original test reviews...")

raw_reviews, raw_labels = load_reviews("test")

raw_labels = np.array(raw_labels)
all_predictions = np.array(all_predictions)
all_probabilities = np.array(all_probabilities)

print("Original reviews:", len(raw_reviews))
print("Encoded test labels:", len(y_test))
print("Model predictions:", len(all_predictions))
print("Model probabilities:", len(all_probabilities))

assert len(raw_reviews) == len(y_test)
assert len(all_predictions) == len(y_test)
assert len(all_probabilities) == len(y_test)
assert np.array_equal(raw_labels, y_test)

print("Review counts and labels match successfully!")

with open(DATA_DIR / "vocabulary.json", "r", encoding="utf-8") as f:
    vocabulary = json.load(f)

encoded_test = data["X_test"]
MAX_LENGTH = encoded_test.shape[1]

review_lengths = []

print("Verifying encoded review alignment...")

for i, review in enumerate(raw_reviews):

    token_ids = encode_review(review, vocabulary)

    review_lengths.append(len(token_ids))

    truncated_ids = token_ids[:MAX_LENGTH]

    expected = np.zeros(MAX_LENGTH, dtype=np.int64)
    expected[:len(truncated_ids)] = truncated_ids

    if not np.array_equal(expected, encoded_test[i]):
        raise ValueError(f"Review alignment mismatch at index {i}")

review_lengths = np.array(review_lengths)

print("All original and encoded test reviews match!")

# Identify classification errors
misclassified = all_predictions != y_test

false_positives = np.where(
    (y_test == 0) & (all_predictions == 1)
)[0]

false_negatives = np.where(
    (y_test == 1) & (all_predictions == 0)
)[0]

print("\n========== MISCLASSIFICATION SUMMARY ==========")

print("Total test reviews:", len(y_test))
print("Correct predictions:", np.sum(~misclassified))
print("Incorrect predictions:", np.sum(misclassified))

print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))

print(f"Overall error rate: "
      f"{np.mean(misclassified) * 100:.2f}%")

# Compare truncated and untruncated reviews
truncated = review_lengths > MAX_LENGTH
untruncated = review_lengths <= MAX_LENGTH

print("\n========== TRUNCATION ERROR ANALYSIS ==========")

for name, mask in [
    ("Untruncated reviews", untruncated),
    ("Truncated reviews", truncated)
]:
    total = np.sum(mask)
    errors = np.sum(misclassified & mask)

    error_rate = errors / total * 100
    accuracy = 100 - error_rate

    print(f"\n{name}:")
    print("Total reviews:", total)
    print("Incorrect predictions:", errors)
    print(f"Error rate: {error_rate:.2f}%")
    print(f"Accuracy: {accuracy:.2f}%")

print("\n========== REVIEW LENGTH COMPARISON ==========")

print(f"Mean length of correctly classified reviews: "
      f"{np.mean(review_lengths[~misclassified]):.2f}")

print(f"Mean length of incorrectly classified reviews: "
      f"{np.mean(review_lengths[misclassified]):.2f}")

# Export misclassified reviews
import csv

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

misclassified_indices = np.where(misclassified)[0]

confidence = np.where(
    all_predictions == 1,
    all_probabilities,
    1 - all_probabilities
)

csv_path = RESULTS_DIR / "bilstm_misclassified_reviews.csv"

with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Review_Index",
        "Actual_Label",
        "Predicted_Label",
        "Error_Type",
        "Positive_Probability",
        "Prediction_Confidence",
        "Review_Length",
        "Truncated",
        "Review_Text"
    ])

    for i in misclassified_indices:

        writer.writerow([
            i,
            "Positive" if y_test[i] == 1 else "Negative",
            "Positive" if all_predictions[i] == 1 else "Negative",
            "False Positive" if y_test[i] == 0 else "False Negative",
            round(float(all_probabilities[i]), 6),
            round(float(confidence[i]), 6),
            int(review_lengths[i]),
            bool(truncated[i]),
            raw_reviews[i]
        ])

print("\nMisclassified reviews exported to:", csv_path)

# Select reproducible error examples
rng = np.random.default_rng(42)

random_fp = rng.choice(
    false_positives,
    size=min(5, len(false_positives)),
    replace=False
)

random_fn = rng.choice(
    false_negatives,
    size=min(5, len(false_negatives)),
    replace=False
)

confident_fp = false_positives[
    np.argsort(confidence[false_positives])[::-1][:3]
]

confident_fn = false_negatives[
    np.argsort(confidence[false_negatives])[::-1][:3]
]

# Save selected examples for manual analysis
example_path = RESULTS_DIR / "bilstm_error_examples.txt"

groups = [
    ("RANDOM FALSE POSITIVES", random_fp),
    ("RANDOM FALSE NEGATIVES", random_fn),
    ("HIGH-CONFIDENCE FALSE POSITIVES", confident_fp),
    ("HIGH-CONFIDENCE FALSE NEGATIVES", confident_fn)
]

with open(example_path, "w", encoding="utf-8") as f:

    for group_name, indices in groups:

        f.write(f"\n{'=' * 70}\n")
        f.write(f"{group_name}\n")
        f.write(f"{'=' * 70}\n")

        for i in indices:

            f.write(f"\nReview index: {i}\n")

            actual = "Positive" if y_test[i] == 1 else "Negative"
            predicted = "Positive" if all_predictions[i] == 1 else "Negative"

            f.write(f"Actual sentiment: {actual}\n")
            f.write(f"Predicted sentiment: {predicted}\n")
            f.write(f"Confidence: {confidence[i] * 100:.2f}%\n")
            f.write(f"Review length: {review_lengths[i]} tokens\n")
            f.write(f"Truncated: {bool(truncated[i])}\n")

            f.write("\nOriginal review:\n")
            f.write(raw_reviews[i])
            f.write("\n" + "-" * 70 + "\n")

print("\nSelected error examples saved to:", example_path)
print("\nBiLSTM error analysis completed successfully!")



