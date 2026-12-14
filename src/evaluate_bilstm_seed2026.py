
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
        DATA_DIR / "bilstm_seed2026_best.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("\nEvaluating BiLSTM on official test set...")

all_predictions = []

# Synchronise GPU before starting timer
if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.perf_counter()

# Model prediction loop
with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        predictions = (
            torch.sigmoid(outputs) >= 0.5
        ).int()

        all_predictions.extend(
            predictions.cpu().numpy()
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
