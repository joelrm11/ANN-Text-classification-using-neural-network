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

# Model configuration (must match cnn_model.py)
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
NUM_FILTERS = 128
KERNEL_SIZES = [3, 4, 5]
BATCH_SIZE = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# Define the same CNN architecture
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
        self.dropout = nn.Dropout(0.5)

        self.fc = nn.Linear(NUM_FILTERS * len(KERNEL_SIZES), 1)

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


# Load the official test dataset
data = np.load("data/processed/imdb_processed.npz")

X_test = torch.tensor(data["X_test"], dtype=torch.long)
y_test = data["y_test"]

test_dataset = TensorDataset(
    X_test,
    torch.tensor(y_test, dtype=torch.float32)
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Load the trained model
model = TextCNN().to(device)

model.load_state_dict(
    torch.load(
        "data/processed/cnn_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("\nTrained CNN model loaded successfully!")


# Generate predictions
all_predictions = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)

        outputs = model(inputs)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).long()

        all_predictions.extend(predictions.cpu().numpy())


# Calculate evaluation metrics
y_pred = np.array(all_predictions)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========== CNN TEST RESULTS ==========")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
