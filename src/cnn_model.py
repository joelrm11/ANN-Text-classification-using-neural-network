import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Configuration
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
NUM_FILTERS = 128
KERNEL_SIZES = [3, 4, 5]
MAX_LENGTH = 300
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

# 2. Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 3. Define the CNN architecture
class TextCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Convert word IDs into dense vectors
        self.embedding = nn.Embedding(
            VOCAB_SIZE, EMBEDDING_DIM, padding_idx=0
        )

        # Convolution layers detect local word patterns
        self.convolutions = nn.ModuleList([
            nn.Conv1d(
                EMBEDDING_DIM,
                NUM_FILTERS,
                kernel_size=k
            )
            for k in KERNEL_SIZES
        ])

        self.relu = nn.ReLU()

        # Dropout helps reduce overfitting
        self.dropout = nn.Dropout(0.5)

        # Final layer produces one classification score
        self.fc = nn.Linear(NUM_FILTERS * len(KERNEL_SIZES), 1)

    def forward(self, x):

        # Shape: (batch, sequence_length, embedding_dim)
        x = self.embedding(x)

        # Conv1d expects channels before sequence length
        x = x.permute(0, 2, 1)

        # Apply convolution, ReLU and max pooling
        features = []
        for conv in self.convolutions:
            result = self.relu(conv(x))
            pooled = torch.max(result, dim=2).values
            features.append(pooled)

        # Combine features from all kernel sizes
        x = torch.cat(features, dim=1)

        x = self.dropout(x)

        return self.fc(x).squeeze(1)


# 4. Load the prepared dataset
data = np.load("data/processed/imdb_processed.npz")

X_train = torch.tensor(data["X_train"], dtype=torch.long)
y_train = torch.tensor(data["y_train"], dtype=torch.float32)

X_val = torch.tensor(data["X_val"], dtype=torch.long)
y_val = torch.tensor(data["y_val"], dtype=torch.float32)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE
)


# 5. Create the model and optimizer
model = TextCNN().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE
)

print("\nCNN model created successfully!")
print("Total parameters:", sum(p.numel() for p in model.parameters()))



# 6. Training and validation functions

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for inputs, labels in loader:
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

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)

            predictions = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# 7. Start training

print("\nStarting CNN training...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch(
        model, train_loader, criterion, optimizer
    )

    val_loss, val_accuracy = evaluate(
        model, val_loader, criterion
    )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.4f} "
        f"Validation Loss: {val_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

# 8. Save the trained model

torch.save(model.state_dict(), "data/processed/cnn_model.pth")

print("\nTraining completed!")
print("Model saved to data/processed/cnn_model.pth")
