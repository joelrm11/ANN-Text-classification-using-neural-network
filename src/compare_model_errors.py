import csv
from pathlib import Path

RESULTS_DIR = Path("results")
TOTAL_REVIEWS = 25000


def load_error_indices(filename):

    path = RESULTS_DIR / filename

    with open(path, "r", encoding="utf-8-sig", newline="") as f:

        reader = csv.DictReader(f)

        indices = {
            int(row["Review_Index"])
            for row in reader
        }

    return indices


cnn_errors = load_error_indices(
    "cnn_misclassified_reviews.csv"
)

bilstm_errors = load_error_indices(
    "bilstm_misclassified_reviews.csv"
)

distilbert_errors = load_error_indices(
    "distilbert_misclassified_reviews.csv"
)

print("CNN errors:", len(cnn_errors))
print("BiLSTM errors:", len(bilstm_errors))
print("DistilBERT errors:", len(distilbert_errors))

# Verify expected error counts
assert len(cnn_errors) == 3337
assert len(bilstm_errors) == 3454
assert len(distilbert_errors) == 2260

print("All error counts verified successfully!")

# Calculate shared and unique errors

all_three = cnn_errors & bilstm_errors & distilbert_errors

cnn_only = cnn_errors - bilstm_errors - distilbert_errors

bilstm_only = bilstm_errors - cnn_errors - distilbert_errors

distilbert_only = distilbert_errors - cnn_errors - bilstm_errors

cnn_bilstm_only = (
    cnn_errors & bilstm_errors
) - distilbert_errors

cnn_distilbert_only = (
    cnn_errors & distilbert_errors
) - bilstm_errors

bilstm_distilbert_only = (
    bilstm_errors & distilbert_errors
) - cnn_errors

any_error = cnn_errors | bilstm_errors | distilbert_errors

all_correct = TOTAL_REVIEWS - len(any_error)

print("\n========== SHARED ERROR ANALYSIS ==========")

print("Only CNN incorrect:", len(cnn_only))
print("Only BiLSTM incorrect:", len(bilstm_only))
print("Only DistilBERT incorrect:", len(distilbert_only))

print("Only CNN and BiLSTM incorrect:", len(cnn_bilstm_only))
print("Only CNN and DistilBERT incorrect:", len(cnn_distilbert_only))
print("Only BiLSTM and DistilBERT incorrect:", len(bilstm_distilbert_only))

print("All three models incorrect:", len(all_three))
print("All three models correct:", all_correct)
print("At least one model incorrect:", len(any_error))

print("\n========== DISTILBERT ERROR RECOVERY ==========")

cnn_recovered = cnn_errors - distilbert_errors
bilstm_recovered = bilstm_errors - distilbert_errors

both_recovered = (
    cnn_errors & bilstm_errors
) - distilbert_errors

print("CNN errors correctly classified by DistilBERT:",
      len(cnn_recovered))

print(f"CNN error recovery rate: "
      f"{len(cnn_recovered) / len(cnn_errors) * 100:.2f}%")

print("BiLSTM errors correctly classified by DistilBERT:",
      len(bilstm_recovered))

print(f"BiLSTM error recovery rate: "
      f"{len(bilstm_recovered) / len(bilstm_errors) * 100:.2f}%")

print("Errors shared by CNN and BiLSTM:",
      len(cnn_errors & bilstm_errors))

print("Shared CNN and BiLSTM errors corrected by DistilBERT:",
      len(both_recovered))

# Verify that all categories account for the test dataset

total = (
    len(cnn_only)
    + len(bilstm_only)
    + len(distilbert_only)
    + len(cnn_bilstm_only)
    + len(cnn_distilbert_only)
    + len(bilstm_distilbert_only)
    + len(all_three)
    + all_correct
)

assert total == TOTAL_REVIEWS

assert all(
    0 <= i < TOTAL_REVIEWS
    for i in any_error
)

print("\n========== VERIFICATION ==========")
print("Total accounted reviews:", total)
print("All error categories verified successfully!")
print("Comparative error analysis completed!")