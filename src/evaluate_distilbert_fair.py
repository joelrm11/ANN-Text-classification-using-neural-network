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

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

evaluation_time = (time.time() - start_time) / 60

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
