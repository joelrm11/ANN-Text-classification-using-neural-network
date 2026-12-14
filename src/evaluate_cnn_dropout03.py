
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
NUM_FILTERS = 128
KERNEL_SIZES = [3, 4, 5]
BATCH_SIZE = 64

DATA_DIR = Path("data/fair_experiment")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# CNN architecture (must match training architecture)
class TextCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE, EMBEDDING_DIM, padding_idx=0
        )

        self.convolutions = nn.ModuleList([
            nn.Conv1d(EMBEDDING_DIM, NUM_FILTERS, kernel_size=k)
            for k in KERNEL_SIZES
        ])

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(
            NUM_FILTERS * len(KERNEL_SIZES), 1
        )

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)

        features = []

        for conv in self.convolutions:
            result = self.relu(conv(x))
            pooled = torch.max(result, dim=2).values
            features.append(pooled)

        x = torch.cat(features, dim=1)
        x = self.dropout(x)

        return self.fc(x).squeeze(1)


# Load official test data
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


# Load best trained model
model = TextCNN().to(device)

model.load_state_dict(
    torch.load(
        DATA_DIR / "cnn_dropout03_best.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("\nEvaluating CNN on official test set...")

all_predictions = []

# Synchronise GPU before starting the timer
if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.perf_counter()

# Model prediction loop
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)

        outputs = model(inputs)
        predictions = (torch.sigmoid(outputs) >= 0.5).int()

        all_predictions.extend(
            predictions.cpu().numpy()
        )

# Synchronise GPU before stopping the timer
if torch.cuda.is_available():
    torch.cuda.synchronize()

evaluation_time = time.perf_counter() - start_time

print("\n========== CNN EVALUATION TIME ==========")
print(f"Test evaluation time: {evaluation_time:.2f} seconds")
print(f"Test evaluation time: {evaluation_time / 60:.2f} minutes")


# Calculate metrics
accuracy = accuracy_score(y_test, all_predictions)
precision = precision_score(y_test, all_predictions)
recall = recall_score(y_test, all_predictions)
f1 = f1_score(y_test, all_predictions)

print("\n========== CNN TEST RESULTS ==========")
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
