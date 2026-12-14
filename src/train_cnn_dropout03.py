import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

# 1. Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# 2. Configuration
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
NUM_FILTERS = 128
KERNEL_SIZES = [3, 4, 5]
MAX_LENGTH = 256

BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
PATIENCE = 3

OUTPUT_DIR = Path("data/fair_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 3. Define the CNN architecture
class TextCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE, EMBEDDING_DIM, padding_idx=0
        )

        self.convolutions = nn.ModuleList([
            nn.Conv1d(
                EMBEDDING_DIM,
                NUM_FILTERS,
                kernel_size=k
            )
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


# 4. Load the fair dataset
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
model = TextCNN().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nCNN model created successfully!")
print("Total parameters:", sum(
    p.numel() for p in model.parameters()
))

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
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predictions = (torch.sigmoid(outputs) >= 0.5).float()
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

            predictions = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# 8. Train with best-checkpoint saving and early stopping
print("\nStarting fair CNN training...\n")

start_time = time.perf_counter()

best_val_accuracy = 0
best_val_loss = float("inf")
epochs_without_improvement = 0

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()
    val_loss, val_accuracy = evaluate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.4f} "
        f"Validation Loss: {val_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    # Save the model with the best validation accuracy.
    # Use validation loss to break accuracy ties.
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
            OUTPUT_DIR / "cnn_dropout03_best.pth"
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

end_time = time.perf_counter()
total_time = end_time - start_time

print("\nCNN training completed!")
print(f"Best validation accuracy: {best_val_accuracy:.4f}")
print("Best model saved to:", OUTPUT_DIR / "cnn_dropout03_best.pth")
print(f"Total training time: {total_time / 60:.2f} minutes")
print(f"Total training time: {total_time / 3600:.2f} hours")