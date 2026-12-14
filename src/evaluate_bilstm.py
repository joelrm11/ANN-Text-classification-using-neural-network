import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


class BiLSTMAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE, EMBEDDING_DIM, padding_idx=0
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
data = np.load("data/processed/imdb_processed.npz")

X_test = torch.tensor(data["X_test"], dtype=torch.long)
y_test = data["y_test"]

test_dataset = TensorDataset(
    X_test,
    torch.tensor(y_test, dtype=torch.float32)
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)


# Load saved model
model = BiLSTMAttention().to(device)

model.load_state_dict(
    torch.load(
        "data/processed/bilstm_attention.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("\nBiLSTM model loaded successfully!")


# Generate predictions
all_predictions = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)

        outputs = model(inputs)
        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).long()

        all_predictions.extend(predictions.cpu().numpy())


# Calculate metrics
y_pred = np.array(all_predictions)

print("\n========== BiLSTM TEST RESULTS ==========")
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
