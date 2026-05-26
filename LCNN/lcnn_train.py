import os
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchaudio

# ============================================================
# PATHS
# ============================================================

DATA_PATH = r"C:\Users\USER\Desktop\LA"

TRAIN_PROTOCOL = os.path.join(DATA_PATH, "ASVspoof2019_LA_cm_protocols",
                              "ASVspoof2019.LA.cm.train.trn.txt")

DEV_PROTOCOL = os.path.join(DATA_PATH, "ASVspoof2019_LA_cm_protocols",
                            "ASVspoof2019.LA.cm.dev.trl.txt")

EVAL_PROTOCOL = os.path.join(DATA_PATH, "ASVspoof2019_LA_cm_protocols",
                             "ASVspoof2019.LA.cm.eval.trl.txt")

TRAIN_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_train", "flac")
DEV_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_dev", "flac")
EVAL_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_eval", "flac")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# CONFIG
# ============================================================

BATCH_SIZE = 32
NUM_WORKERS = 0

SAMPLE_RATE = 16000
SECONDS = 4.0
NUM_SAMPLES = int(SAMPLE_RATE * SECONDS)

N_MELS = 80

EPOCHS = 5
LR = 1e-3

# ============================================================
# SEED
# ============================================================

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============================================================
# PROTOCOL
# ============================================================

def read_protocol(path):
    items = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            file_id = parts[1]
            label = 1 if parts[-1] == "bonafide" else 0
            items.append((file_id, label))
    return items

# ============================================================
# DATASET
# ============================================================

class ASVDataset(Dataset):
    def __init__(self, protocol, audio_dir):
        self.items = read_protocol(protocol)
        self.audio_dir = audio_dir

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_mels=N_MELS
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        file_id, label = self.items[idx]
        path = os.path.join(self.audio_dir, file_id + ".flac")

        wav, _ = torchaudio.load(path)
        wav = wav.mean(0)

        if len(wav) < NUM_SAMPLES:
            wav = F.pad(wav, (0, NUM_SAMPLES - len(wav)))
        else:
            wav = wav[:NUM_SAMPLES]

        mel = self.mel(wav)
        mel = torch.log(mel + 1e-6)

        mel = mel.unsqueeze(0)

        return mel, torch.tensor(label, dtype=torch.long)

# ============================================================
# LCNN (MFM)
# ============================================================

class MFM(nn.Module): # Max-Feature-Map
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 2, k, s, p)

    def forward(self, x):
        x = self.conv(x)
        a, b = torch.chunk(x, 2, dim=1)
        return torch.max(a, b)

class LCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            MFM(1, 16),
            nn.MaxPool2d(2),

            MFM(16, 32),
            nn.MaxPool2d(2),

            MFM(32, 64),
            nn.MaxPool2d(2),

            MFM(64, 64),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ============================================================
# EER + PER-CLASS METRICS
# ============================================================

def compute_eer_metrics(scores, labels):
    scores = np.array(scores)
    labels = np.array(labels)

    bona = scores[labels == 1]
    spoof = scores[labels == 0]

    thresholds = np.linspace(scores.min(), scores.max(), 2000)

    fars = []
    frrs = []

    for t in thresholds:
        far = np.mean(spoof >= t)   # spoof classified as bona
        frr = np.mean(bona < t)     # bona classified as spoof

        fars.append(far)
        frrs.append(frr)

    fars = np.array(fars)
    frrs = np.array(frrs)

    idx = np.argmin(np.abs(fars - frrs))

    eer = (fars[idx] + frrs[idx]) / 2
    far_eer = fars[idx]
    frr_eer = frrs[idx]

    return eer, far_eer, frr_eer

# ============================================================
# TRAIN
# ============================================================

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for x, y in tqdm(loader):
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

# ============================================================
# EVAL WITH FULL METRICS
# ============================================================

@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    scores = []
    labels = []

    for x, y in loader:
        x = x.to(DEVICE)

        logits = model(x)
        prob = torch.softmax(logits, dim=1)[:, 1]

        scores.extend(prob.cpu().numpy())
        labels.extend(y.numpy())

    eer, far, frr = compute_eer_metrics(scores, labels)

    return eer, far, frr

# ============================================================
# MAIN
# ============================================================

def main():
    seed_everything()

    train_ds = ASVDataset(TRAIN_PROTOCOL, TRAIN_AUDIO)
    dev_ds = ASVDataset(DEV_PROTOCOL, DEV_AUDIO)
    eval_ds = ASVDataset(EVAL_PROTOCOL, EVAL_AUDIO)

    train_loader = DataLoader(train_ds,
                              batch_size=BATCH_SIZE,
                              shuffle=True,
                              num_workers=NUM_WORKERS,
                              pin_memory=True)

    dev_loader = DataLoader(dev_ds,
                            batch_size=BATCH_SIZE,
                            num_workers=NUM_WORKERS)

    eval_loader = DataLoader(eval_ds,
                             batch_size=BATCH_SIZE,
                             num_workers=NUM_WORKERS)

    model = LCNN().to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_eer = 1.0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}")

        loss = train_epoch(model, train_loader, optimizer, criterion)

        train_eer, train_far, train_frr = evaluate(model, train_loader)
        dev_eer, dev_far, dev_frr = evaluate(model, dev_loader)

        print(f"\nLoss: {loss:.4f}")

        print("\nTRAIN METRICS:")
        print(f"EER: {train_eer*100:.2f}% | FAR(spoof): {train_far*100:.2f}% | FRR(bona): {train_frr*100:.2f}%")

        print("\nDEV METRICS:")
        print(f"EER: {dev_eer*100:.2f}% | FAR(spoof): {dev_far*100:.2f}% | FRR(bona): {dev_frr*100:.2f}%")

        if dev_eer < best_eer:
            best_eer = dev_eer
            torch.save(model.state_dict(), "best_lcnn.pt")
            print("✅ Saved best model")

    # ========================================================
    # FINAL TEST
    # ========================================================

    print("\n🔍 Evaluating on TEST set...")

    model.load_state_dict(torch.load("best_lcnn.pt"))

    test_eer, test_far, test_frr = evaluate(model, eval_loader)

    print("\nTEST METRICS:")
    print(f"EER: {test_eer*100:.2f}% | FAR(spoof): {test_far*100:.2f}% | FRR(bona): {test_frr*100:.2f}%")

if __name__ == "__main__":
    main()