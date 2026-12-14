import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Reproducibility
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# 2. Configuration
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
MAX_LENGTH = 256

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
PATIENCE = 3

OUTPUT_DIR = Path("data/fair_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 3. Define BiLSTM with Attention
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


# 4. Load fair dataset
print("\nLoading fair experiment dataset...")

data = np.load(OUTPUT_DIR / "fair_imdb.npz")

X_train = torch.tensor(data["X_train"], dtype=torch.long)
y_train = torch.tensor(data["y_train"], dtype=torch.float32)

X_val = torch.tensor(data["X_val"], dtype=torch.long)
y_val = torch.tensor(data["y_val"], dtype=torch.float32)

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))
print("Sequence length:", X_train.shape[1])

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# 5. Create model and optimizer
model = BiLSTMAttention().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nBiLSTM with Attention created successfully!")
print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)


# 6. Training function
def train_one_epoch():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predictions = (
            torch.sigmoid(outputs) >= 0.5
        ).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# 7. Validation function
def evaluate():

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)

            predictions = (
                torch.sigmoid(outputs) >= 0.5
            ).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# 8. Training with best checkpoint and early stopping
print("\nStarting fair BiLSTM training...\n")

best_val_accuracy = 0
best_val_loss = float("inf")
epochs_without_improvement = 0

start_time = time.perf_counter()

for epoch in range(EPOCHS):

    epoch_start = time.time()

    train_loss, train_accuracy = train_one_epoch()
    val_loss, val_accuracy = evaluate()

    epoch_time = time.time() - epoch_start

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.4f} "
        f"Validation Loss: {val_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f} "
        f"Time: {epoch_time / 60:.2f} min"
    )

    improved = (
        val_accuracy > best_val_accuracy
        or (
            val_accuracy == best_val_accuracy
            and val_loss < best_val_loss
        )
    )

    if improved:

        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            OUTPUT_DIR / "bilstm_seed2026_best.pth"
        )

        print("  Best model saved!")

    else:

        epochs_without_improvement += 1

        print(
            f"  No improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

total_time = time.perf_counter() - start_time

print("\nBiLSTM training completed!")
print(f"Best validation accuracy: {best_val_accuracy:.4f}")
print(f"Total training time: {total_time / 60:.2f} minutes")
print("Best model saved to:", OUTPUT_DIR / "bilstm_seed2026_best.pth")
