import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from load_imdb import load_reviews
from preprocess_imdb import (
    build_vocabulary,
    encode_review,
    MAX_VOCAB_SIZE
)

# Reproducibility
SEED = 42
MAX_LENGTH = 256

OUTPUT_DIR = Path("data/fair_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading the official IMDB training reviews...")
train_texts, train_labels = load_reviews("train")

print("Splitting into training and validation sets...")
X_train_texts, X_val_texts, y_train, y_val = train_test_split(
    train_texts,
    train_labels,
    test_size=0.2,
    random_state=SEED,
    stratify=train_labels
)

print("Building vocabulary using training reviews only...")
vocabulary = build_vocabulary(X_train_texts)

def encode_reviews(texts, vocabulary):
    encoded = np.zeros((len(texts), MAX_LENGTH), dtype=np.int64)

    for i, review in enumerate(texts):
        token_ids = encode_review(review, vocabulary)[:MAX_LENGTH]
        encoded[i, :len(token_ids)] = token_ids

    return encoded

print("Encoding training reviews...")
X_train = encode_reviews(X_train_texts, vocabulary)

print("Encoding validation reviews...")
X_val = encode_reviews(X_val_texts, vocabulary)

print("Loading official test reviews...")
test_texts, test_labels = load_reviews("test")

print("Encoding test reviews...")
X_test = encode_reviews(test_texts, vocabulary)

print("Saving vocabulary...")
with open(OUTPUT_DIR / "vocabulary.json", "w", encoding="utf-8") as f:
    json.dump(vocabulary, f)

print("Saving processed datasets...")
np.savez_compressed(
    OUTPUT_DIR / "fair_imdb.npz",
    X_train=X_train,
    y_train=np.array(y_train),
    X_val=X_val,
    y_val=np.array(y_val),
    X_test=X_test,
    y_test=np.array(test_labels)
)

print("\nDataset preparation complete!")
print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Test data:", X_test.shape)
print("Vocabulary size:", len(vocabulary))
print("Saved to:", OUTPUT_DIR)
