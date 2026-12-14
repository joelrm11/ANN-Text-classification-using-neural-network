from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from load_imdb import load_reviews

# Configuration
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading original IMDB reviews...")

# Load original training reviews
reviews, labels = load_reviews("train")

print("Total reviews:", len(reviews))

# Create the same 80/20 stratified split
X_train, X_val, y_train, y_val = train_test_split(
    reviews,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Load official test reviews
X_test, y_test = load_reviews("test")

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))
print("Test reviews:", len(X_test))

# Load DistilBERT tokenizer
print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Tokenize reviews
def tokenize_reviews(reviews, name):

    print(f"\nTokenizing {name}...")

    encoded = tokenizer(
        reviews,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np"
    )

    return encoded


train_encoded = tokenize_reviews(X_train, "training data")
val_encoded = tokenize_reviews(X_val, "validation data")
test_encoded = tokenize_reviews(X_test, "test data")


# Save all tokenized data
print("\nSaving tokenized datasets...")

np.savez_compressed(
    OUTPUT_DIR / "distilbert_processed.npz",

    train_input_ids=train_encoded["input_ids"],
    train_attention_mask=train_encoded["attention_mask"],
    y_train=np.array(y_train),

    val_input_ids=val_encoded["input_ids"],
    val_attention_mask=val_encoded["attention_mask"],
    y_val=np.array(y_val),

    test_input_ids=test_encoded["input_ids"],
    test_attention_mask=test_encoded["attention_mask"],
    y_test=np.array(y_test)
)

print("\nDISTILBERT DATA PREPARATION COMPLETE!")

print("Training shape:", train_encoded["input_ids"].shape)
print("Validation shape:", val_encoded["input_ids"].shape)
print("Test shape:", test_encoded["input_ids"].shape)

print("\nSaved to:", OUTPUT_DIR / "distilbert_processed.npz")
