import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Configuration
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
NUM_LABELS = 2

# Select GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Load pretrained tokenizer
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load pretrained DistilBERT for binary classification
print("\nLoading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

model = model.to(device)

print("\nDistilBERT loaded successfully!")
print("Model:", MODEL_NAME)
print("Maximum sequence length:", MAX_LENGTH)
print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)

# Test tokenization
sample_review = "This movie was absolutely brilliant and entertaining."

encoded = tokenizer(
    sample_review,
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

print("\nTokenization test successful!")
print("Input shape:", encoded["input_ids"].shape)
