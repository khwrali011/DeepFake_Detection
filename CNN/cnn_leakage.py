import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# ─────────────────────────────────────────────
# 1. REPRODUCIBILITY
# ─────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ─────────────────────────────────────────────
# 2. LOAD PROTOCOL
# ─────────────────────────────────────────────
def load_protocol(protocol_path, base_audio_path):
    data = []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            file_id = parts[1]
            label   = 1 if parts[-1] == "spoof" else 0
            path    = os.path.join(base_audio_path, file_id + ".flac")
            data.append([path, label])
    return pd.DataFrame(data, columns=["path", "label"])


train_df = load_protocol(
    r"C:\Users\USER\Downloads\archive\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt",
    r"C:\Users\USER\Downloads\archive\LA\ASVspoof2019_LA_train\flac"
)

print("Original size:", len(train_df))

# 🔧 Reduce dataset size (important)
train_df = train_df.sample(2000, random_state=42).reset_index(drop=True)
print("Reduced size:", len(train_df))


# ─────────────────────────────────────────────
# 3. SHUFFLE LABELS (CORE TEST)
# ─────────────────────────────────────────────
train_df["label"] = np.random.permutation(train_df["label"].values)


# ─────────────────────────────────────────────
# 4. FEATURE EXTRACTION (ANTI-LEAK VERSION)
# ─────────────────────────────────────────────
def extract_mel(file_path, sr=16000, n_mels=128, max_len=400):
    audio, _ = librosa.load(file_path, sr=sr)

    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
    mel = librosa.power_to_db(mel)

    # per-frequency normalization
    mel = (mel - mel.mean(axis=1, keepdims=True)) / (mel.std(axis=1, keepdims=True) + 1e-9)

    # random crop / reflect pad
    if mel.shape[1] > max_len:
        start = np.random.randint(0, mel.shape[1] - max_len)
        mel = mel[:, start:start + max_len]
    else:
        pad_len = max_len - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_len)), mode='reflect')

    return mel


# ─────────────────────────────────────────────
# 5. DATASET
# ─────────────────────────────────────────────
class AudioDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mel = extract_mel(row["path"])
        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(row["label"], dtype=torch.long)
        return mel, label


dataset = AudioDataset(train_df)

loader = DataLoader(
    dataset,
    batch_size=16,   # 🔧 smaller batch
    shuffle=True,
    num_workers=0
)


# ─────────────────────────────────────────────
# 6. VERY SMALL MODEL (ANTI-MEMORIZATION)
# ─────────────────────────────────────────────
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(128 * 400, 2)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc(x)


model = TinyModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)


# ─────────────────────────────────────────────
# 7. LEAKAGE TEST (1 EPOCH)
# ─────────────────────────────────────────────
model.train()
all_labels = []
all_probs  = []
total_loss = 0

pbar = tqdm(loader, desc="Leakage Test")

for x, y in pbar:
    x, y = x.to(device), y.to(device)

    optimizer.zero_grad()
    out = model(x)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()

    probs = torch.softmax(out, dim=1)[:, 1]

    all_labels.extend(y.cpu().numpy())
    all_probs.extend(probs.detach().cpu().numpy())

    total_loss += loss.item()
    pbar.set_postfix(loss=f"{loss.item():.4f}")


avg_loss = total_loss / len(loader)
auc = roc_auc_score(all_labels, all_probs)

print("\n========================================")
print("LEAKAGE TEST RESULT")
print("========================================")
print(f"Loss: {avg_loss:.4f}")
print(f"AUC : {auc:.4f}")

print("\nExpected:")
print(" - Loss ≈ 0.69")
print(" - AUC  ≈ 0.50")

if auc > 0.6:
    print("\n🚨 LEAKAGE DETECTED (model separates classes)")
elif avg_loss < 0.6:
    print("\n⚠️ Overconfidence detected (optimization effect, not true leakage)")
else:
    print("\n✅ No leakage detected (pipeline is clean)")