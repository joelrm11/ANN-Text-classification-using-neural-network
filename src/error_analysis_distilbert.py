import time
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from tqdm import tqdm

# Configuration
MODEL_NAME = "distilbert-base-uncased"
BATCH_SIZE = 4

DATA_PATH = "data/processed/distilbert_processed.npz"
MODEL_PATH = "data/fair_experiment/distilbert_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

print("Using device:", device)

# Load official test dataset
print("\nLoading official IMDB test data...")

data = np.load(DATA_PATH)

X_test = torch.tensor(
    data["test_input_ids"], dtype=torch.long
)

M_test = torch.tensor(
    data["test_attention_mask"], dtype=torch.long
)

y_test = torch.tensor(
    data["y_test"], dtype=torch.long
)

test_dataset = TensorDataset(X_test, M_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=use_amp
)

print("Test reviews:", len(test_dataset))
print("Sequence length:", X_test.shape[1])
print("Test batches:", len(test_loader))

# Verify original review alignment
from load_imdb import load_reviews
from transformers import AutoTokenizer

print("\nLoading original test reviews...")

raw_reviews, raw_labels = load_reviews("test")
raw_labels = np.array(raw_labels)

assert len(raw_reviews) == len(y_test)
assert np.array_equal(raw_labels, y_test.numpy())

print("Original review counts and labels match!")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

MAX_LENGTH = X_test.shape[1]

print("Maximum sequence length:", MAX_LENGTH)
print("Special tokens:", tokenizer.num_special_tokens_to_add(pair=False))

print("\nVerifying DistilBERT tokenization...")

review_lengths = []
TOKENIZER_BATCH_SIZE = 256

for start in range(0, len(raw_reviews), TOKENIZER_BATCH_SIZE):

    end = min(start + TOKENIZER_BATCH_SIZE, len(raw_reviews))
    batch_reviews = raw_reviews[start:end]

    # Calculate lengths before truncation
    original = tokenizer(
        batch_reviews,
        padding=False,
        truncation=False,
        add_special_tokens=True,
        return_length=True,
        verbose=False
    )

    review_lengths.extend(original["length"])

    # Reproduce the original preprocessing
    encoded = tokenizer(
        batch_reviews,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np"
    )

    if not np.array_equal(
        encoded["input_ids"],
        X_test[start:end].numpy()
    ):
        raise ValueError(f"Token alignment mismatch at batch {start}")

    if not np.array_equal(
        encoded["attention_mask"],
        M_test[start:end].numpy()
    ):
        raise ValueError(f"Attention mask mismatch at batch {start}")

review_lengths = np.array(review_lengths)

print("All DistilBERT test reviews match!")
print("Original review lengths calculated successfully!")

# Load best DistilBERT checkpoint
print("\nLoading best DistilBERT checkpoint...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(device)
model.eval()

print("Best checkpoint loaded successfully!")

# Evaluate model
print("\nStarting final DistilBERT evaluation...\n")

all_predictions = []
all_labels = []
all_probabilities = []

start_time = time.time()

with torch.no_grad():

    for input_ids, attention_mask, labels in tqdm(
        test_loader,
        desc="Testing"
    ):

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        predictions = torch.argmax(outputs.logits, dim=1)

        probabilities = torch.softmax(
            outputs.logits.float(), dim=1
        )[:, 1]

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probabilities.extend(probabilities.cpu().numpy())

evaluation_time = (time.time() - start_time) / 60
# Save inference results for reusable error analysis
from pathlib import Path

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    RESULTS_DIR / "distilbert_predictions.npz",
    predictions=np.array(all_predictions),
    labels=np.array(all_labels),
    positive_probabilities=np.array(all_probabilities)
)

print("\nDistilBERT predictions saved successfully!")

# Calculate metrics
accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels, all_predictions, zero_division=0
)

recall = recall_score(
    all_labels, all_predictions, zero_division=0
)

f1 = f1_score(
    all_labels, all_predictions, zero_division=0
)

cm = confusion_matrix(all_labels, all_predictions)

# Display results
print("\n========== FINAL DISTILBERT TEST RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall * 100:.2f}%)")
print(f"F1-score:  {f1:.4f} ({f1 * 100:.2f}%)")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Negative", "Positive"],
        digits=4
    )
)

print(f"\nEvaluation time: {evaluation_time:.2f} minutes")
print("\nFinal DistilBERT evaluation completed!")

# Prepare arrays for error analysis
y_test = y_test.cpu().numpy()
all_predictions = np.array(all_predictions)
all_probabilities = np.array(all_probabilities)
all_labels = np.array(all_labels)

assert len(raw_reviews) == len(y_test)
assert len(all_predictions) == len(y_test)
assert len(all_probabilities) == len(y_test)
assert len(review_lengths) == len(y_test)
assert np.array_equal(all_labels, y_test)

print("\n========== DistilBERT ERROR ANALYSIS ==========")
print("All review labels and predictions are aligned!")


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

csv_path = RESULTS_DIR / "distilbert_misclassified_reviews.csv"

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
example_path = RESULTS_DIR / "distilbert_error_examples.txt"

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
print("\nDistilBERT error analysis completed successfully!")

# Common review length comparison across all models
from preprocess_imdb import tokenize

regex_lengths = np.array([
    len(tokenize(review)) for review in raw_reviews
])

print("\n========== COMMON REVIEW LENGTH ANALYSIS ==========")

for name, mask in [
    ("Reviews with 256 or fewer regex tokens", regex_lengths <= 256),
    ("Reviews exceeding 256 regex tokens", regex_lengths > 256)
]:
    total = np.sum(mask)
    errors = np.sum(misclassified & mask)

    print(f"\n{name}:")
    print("Total reviews:", total)
    print("Incorrect predictions:", errors)
    print(f"Error rate: {errors / total * 100:.2f}%")
    print(f"Accuracy: {(1 - errors / total) * 100:.2f}%")

print("\nAll DistilBERT analyses completed successfully!")
