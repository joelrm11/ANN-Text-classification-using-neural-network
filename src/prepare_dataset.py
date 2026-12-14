import json
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split

from load_imdb import load_reviews
from preprocess_imdb import (
    build_vocabulary,
    encode_review,
    pad_or_truncate
)

# Project settings
MAX_LENGTH = 300
RANDOM_SEED = 42

DATA_DIR = Path("data/processed")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def encode_dataset(reviews, vocabulary):
    """Convert reviews into padded integer sequences."""

    encoded_reviews = []

    for review in reviews:
        ids = encode_review(review, vocabulary)
        padded_ids = pad_or_truncate(ids)
        encoded_reviews.append(padded_ids)

    return np.array(encoded_reviews, dtype=np.int32)


if __name__ == "__main__":

    print("STEP 1: Loading official training reviews...")

    reviews, labels = load_reviews("train")

    print("Total training reviews:", len(reviews))

    # Split official training data into train and validation
    print("\nSTEP 2: Creating train/validation split...")

    X_train, X_val, y_train, y_val = train_test_split(
        reviews,
        labels,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    print("Training reviews:", len(X_train))
    print("Validation reviews:", len(X_val))

    print("\nSTEP 3: Building vocabulary from training data only...")

    vocabulary = build_vocabulary(X_train)

    print("Vocabulary size:", len(vocabulary))

    # Save vocabulary
    with open(DATA_DIR / "vocabulary.json", "w", encoding="utf-8") as f:
        json.dump(vocabulary, f)

    print("\nSTEP 4: Loading official test reviews...")

    X_test, y_test = load_reviews("test")

    print("Test reviews:", len(X_test))

    # Convert reviews to integer sequences
    print("\nSTEP 5: Encoding and padding datasets...")

    train_encoded = encode_dataset(X_train, vocabulary)
    val_encoded = encode_dataset(X_val, vocabulary)
    test_encoded = encode_dataset(X_test, vocabulary)

    # Convert labels to NumPy arrays
    y_train = np.array(y_train, dtype=np.int64)
    y_val = np.array(y_val, dtype=np.int64)
    y_test = np.array(y_test, dtype=np.int64)

    # Save processed datasets
    print("\nSTEP 6: Saving processed datasets...")

    np.savez_compressed(
        DATA_DIR / "imdb_processed.npz",
        X_train=train_encoded,
        y_train=y_train,
        X_val=val_encoded,
        y_val=y_val,
        X_test=test_encoded,
        y_test=y_test
    )

    print("\nDATASET PREPARATION COMPLETE")

    print("Training shape:", train_encoded.shape)
    print("Validation shape:", val_encoded.shape)
    print("Testing shape:", test_encoded.shape)

    print("\nTraining label distribution:")
    print("Positive:", np.sum(y_train == 1))
    print("Negative:", np.sum(y_train == 0))

    print("\nValidation label distribution:")
    print("Positive:", np.sum(y_val == 1))
    print("Negative:", np.sum(y_val == 0))

    print("\nTesting label distribution:")
    print("Positive:", np.sum(y_test == 1))
    print("Negative:", np.sum(y_test == 0))

    print("\nSaved files in:", DATA_DIR)
