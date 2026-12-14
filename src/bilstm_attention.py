import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Configuration
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

# 2. Select GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 3. Define BiLSTM with Attention
class BiLSTMAttention(nn.Module):

    def __init__(self):
        super().__init__()

        # Convert word IDs into vectors
        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            padding_idx=0
        )

        # Process text in both directions
        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
            bidirectional=True
        )

        # Calculate attention scores
        self.attention = nn.Linear(HIDDEN_DIM * 2, 1)

        # Dropout
        self.dropout = nn.Dropout(0.5)

        # Final classification layer
        self.fc = nn.Linear(HIDDEN_DIM * 2, 1)

    def forward(self, x):

        # Embedding
        embedded = self.embedding(x)

        # BiLSTM
        lstm_output, _ = self.lstm(embedded)

        # Attention scores
        attention_scores = self.attention(
            lstm_output
        ).squeeze(-1)

        # Ignore padding positions
        attention_scores = attention_scores.masked_fill(
            x == 0, -1e9
        )

        # Attention weights
        attention_weights = torch.softmax(
            attention_scores, dim=1
        )

        # Weighted combination of word representations
        context = torch.sum(
            lstm_output * attention_weights.unsqueeze(-1),
            dim=1
        )

        # Classification
        context = self.dropout(context)

        return self.fc(context).squeeze(1)


# 4. Load prepared dataset
data = np.load("data/processed/imdb_processed.npz")

X_train = torch.tensor(data["X_train"], dtype=torch.long)
y_train = torch.tensor(data["y_train"], dtype=torch.float32)

X_val = torch.tensor(data["X_val"], dtype=torch.long)
y_val = torch.tensor(data["y_val"], dtype=torch.float32)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)


# 5. Create model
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

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predictions = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# 7. Validation function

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

    return total_loss / total, correct / total


# 8. Train the BiLSTM model

print("\nStarting BiLSTM with Attention training...\n")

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

# 9. Save the trained model

torch.save(
    model.state_dict(),
    "data/processed/bilstm_attention.pth"
)

print("\nBiLSTM training completed!")
print("Model saved successfully!")
