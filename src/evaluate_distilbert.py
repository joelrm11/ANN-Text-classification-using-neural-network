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

MODEL_NAME = "distilbert-base-uncased"
BATCH_SIZE = 4
MAX_LENGTH = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

print("Using device:", device)

# Load official test data
data = np.load("data/processed/distilbert_processed.npz")

# Match the sequence length used during training
X_test = torch.tensor(
    data["test_input_ids"][:, :MAX_LENGTH],
    dtype=torch.long
)

M_test = torch.tensor(
    data["test_attention_mask"][:, :MAX_LENGTH],
    dtype=torch.long
)

y_test = data["y_test"]

test_dataset = TensorDataset(
    X_test,
    M_test,
    torch.tensor(y_test, dtype=torch.long)
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Load trained model
print("\nLoading trained DistilBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

model.load_state_dict(
    torch.load(
        "data/processed/distilbert_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Model loaded successfully!")

# Generate predictions
all_predictions = []

with torch.no_grad():
    for input_ids, attention_mask, labels in tqdm(
        test_loader, desc="Testing"
    ):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        predictions = torch.argmax(outputs.logits, dim=1)

        all_predictions.extend(predictions.cpu().numpy())

# Calculate metrics
y_pred = np.array(all_predictions)

print("\n========== DISTILBERT TEST RESULTS ==========")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
