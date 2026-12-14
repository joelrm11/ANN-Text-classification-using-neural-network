import time
import random
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModelForSequenceClassification
from tqdm import tqdm
from pathlib import Path

# ---------------- CONFIGURATION ----------------

MODEL_NAME = "distilbert-base-uncased"

BATCH_SIZE = 4
ACCUMULATION_STEPS = 4
EPOCHS = 3
LEARNING_RATE = 2e-5
PATIENCE = 1

DATA_PATH = Path("data/processed/distilbert_processed.npz")
SAVE_PATH = Path("data/fair_experiment/distilbert_best.pth")

SEED = 42

# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

print("Using device:", device)
print("Mixed precision:", use_amp)

# ---------------- LOAD DATA ----------------

print("\nLoading tokenized data...")

data = np.load(DATA_PATH)

X_train = torch.tensor(data["train_input_ids"], dtype=torch.long)
M_train = torch.tensor(data["train_attention_mask"], dtype=torch.long)
y_train = torch.tensor(data["y_train"], dtype=torch.long)

X_val = torch.tensor(data["val_input_ids"], dtype=torch.long)
M_val = torch.tensor(data["val_attention_mask"], dtype=torch.long)
y_val = torch.tensor(data["y_val"], dtype=torch.long)

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))
print("Sequence length:", X_train.shape[1])

train_dataset = TensorDataset(X_train, M_train, y_train)
val_dataset = TensorDataset(X_val, M_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=use_amp
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=use_amp
)

# ---------------- LOAD MODEL ----------------

print("\nLoading pretrained DistilBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

criterion = torch.nn.CrossEntropyLoss()

scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------- TRAINING ----------------

def train_one_epoch():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(train_loader, desc="Training")

    for step, (input_ids, attention_mask, labels) in enumerate(progress):

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(outputs.logits, labels)
            scaled_loss = loss / ACCUMULATION_STEPS

        scaler.scale(scaled_loss).backward()

        if (
            (step + 1) % ACCUMULATION_STEPS == 0
            or (step + 1) == len(train_loader)
        ):

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * labels.size(0)

        predictions = torch.argmax(outputs.logits, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{total_loss / total:.4f}",
            accuracy=f"{correct / total:.4f}"
        )

    return total_loss / total, correct / total


# ---------------- VALIDATION ----------------

def evaluate():

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for input_ids, attention_mask, labels in tqdm(
            val_loader,
            desc="Validation"
        ):

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                loss = criterion(outputs.logits, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs.logits, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ---------------- RUN EXPERIMENT ----------------

print("\nStarting full fair DistilBERT experiment...\n")

best_val_accuracy = 0.0
epochs_without_improvement = 0

history = []

start_time = time.time()

for epoch in range(EPOCHS):

    epoch_start = time.time()

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = evaluate()

    epoch_time = (time.time() - epoch_start) / 60

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    print(f"\nEpoch {epoch + 1} results:")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Epoch time: {epoch_time:.2f} minutes")

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        epochs_without_improvement = 0

        torch.save(model.state_dict(), SAVE_PATH)

        print("Best model checkpoint saved!")

    else:

        epochs_without_improvement += 1

        print("Validation accuracy did not improve.")

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


total_time = (time.time() - start_time) / 60

print("\n========== FINAL DISTILBERT RESULTS ==========")

print(f"Best validation accuracy: {best_val_accuracy:.4f}")
print(f"Total training time: {total_time:.2f} minutes")
print(f"Best model saved at: {SAVE_PATH}")

print("\nExperiment complete!")
