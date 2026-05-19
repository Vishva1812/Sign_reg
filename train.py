import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from model import STGCN_LSTM

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH      = "data"
SEQUENCE_LENGTH = 30
NUM_JOINTS     = 75
BATCH_SIZE     = 8
EPOCHS         = 100
LEARNING_RATE  = 0.001
VAL_SPLIT      = 0.15   # 15 % held out for validation
SAVE_PATH      = "sign_model.pth"

# ── ⬇️  ALL CLASSES — original + 4 new words ─────────────────────────────────
ACTIONS = np.array([
    "NULL", "HELLO", "THANKYOU", "WHAT", "PERFECT",
    "YES",  "ARE",  "NO",       "YOU",  "PLEASE", "GOODBYE",
    # ---- NEW WORDS ----
    "HOW", "DRINK", "EAT", "WHERE"
])

label_map = {label: num for num, label in enumerate(ACTIONS)}

# ── Dataset ───────────────────────────────────────────────────────────────────
class SignDataset(Dataset):
    def __init__(self):
        self.data   = []
        self.labels = []

        for action in ACTIONS:
            action_path = os.path.join(DATA_PATH, action)
            if not os.path.isdir(action_path):
                print(f"  [WARNING] Folder not found, skipping: {action_path}")
                continue
            seqs = os.listdir(action_path)
            if not seqs:
                print(f"  [WARNING] No sequences found for: {action}")
                continue
            for seq in seqs:
                seq_path = os.path.join(action_path, seq)
                window = []
                valid  = True
                for frame_num in range(SEQUENCE_LENGTH):
                    npy_path = os.path.join(seq_path, f"{frame_num}.npy")
                    if not os.path.exists(npy_path):
                        valid = False
                        break
                    res = np.load(npy_path)
                    window.append(res.reshape(NUM_JOINTS, 3))
                if valid:
                    self.data.append(window)
                    self.labels.append(label_map[action])

        self.data   = torch.tensor(np.array(self.data),   dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)
        print(f"  Loaded {len(self.data)} sequences across {len(ACTIONS)} classes.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx].permute(2, 0, 1)   # (3, T, J)
        y = self.labels[idx]
        return x, y


# ── Split & Loaders ───────────────────────────────────────────────────────────
print("Loading dataset...")
dataset  = SignDataset()
val_size = max(1, int(len(dataset) * VAL_SPLIT))
trn_size = len(dataset) - val_size
trn_ds, val_ds = random_split(dataset, [trn_size, val_size])

trn_loader = DataLoader(trn_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"  Train samples : {trn_size}")
print(f"  Val   samples : {val_size}")
print(f"  Classes       : {len(ACTIONS)}")

# ── Model ─────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device        : {device}")

model     = STGCN_LSTM(num_classes=len(ACTIONS), num_joints=NUM_JOINTS).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = torch.nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

best_val_acc = 0.0

# ── Training Loop ─────────────────────────────────────────────────────────────
print("\nStarting training...")
print("=" * 60)

for epoch in range(EPOCHS):
    # -- Train --
    model.train()
    trn_loss = 0.0
    trn_correct = 0
    trn_total   = 0
    for x, y in trn_loader:
        x, y = x.to(device), y.to(device)
        out  = model(x)
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trn_loss    += loss.item()
        preds        = out.argmax(dim=1)
        trn_correct += (preds == y).sum().item()
        trn_total   += y.size(0)

    scheduler.step()

    # -- Validate --
    model.eval()
    val_correct = 0
    val_total   = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y  = x.to(device), y.to(device)
            out   = model(x)
            preds = out.argmax(dim=1)
            val_correct += (preds == y).sum().item()
            val_total   += y.size(0)

    trn_acc = 100.0 * trn_correct / trn_total
    val_acc = 100.0 * val_correct / val_total
    avg_loss = trn_loss / len(trn_loader)

    print(f"Epoch {epoch+1:>3}/{EPOCHS} | "
          f"Loss: {avg_loss:.4f} | "
          f"Train Acc: {trn_acc:5.1f}% | "
          f"Val Acc: {val_acc:5.1f}%"
          + ("  << best" if val_acc > best_val_acc else ""))

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)

print("=" * 60)
print(f"Training complete! Best Val Accuracy: {best_val_acc:.1f}%")
print(f"Model saved to: {SAVE_PATH}")
