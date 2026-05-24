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
# User paths  — edit these to match your setup
# ============================================================
DATA_PATH = r"C:\Users\USER\Desktop\LA"

TRAIN_PROTOCOL = os.path.join(
    DATA_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.train.trn.txt"
)

DEV_PROTOCOL = os.path.join(
    DATA_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.dev.trl.txt"
)

EVAL_PROTOCOL = os.path.join(
    DATA_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.eval.trl.txt"
)

TRAIN_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_train", "flac")
DEV_AUDIO   = os.path.join(DATA_PATH, "ASVspoof2019_LA_dev",   "flac")
EVAL_AUDIO  = os.path.join(DATA_PATH, "ASVspoof2019_LA_eval",  "flac")

# Path to the .pt checkpoint produced by cnn_train.py
CHECKPOINT_PATH = "best_asvspoof2019_la_cnn_by_eer.pt"


# ============================================================
# Config  (must match what was used during training)
# ============================================================
SEED        = 42
BATCH_SIZE  = 32
NUM_WORKERS = 0

SAMPLE_RATE = 16000
SECONDS     = 4.0
NUM_SAMPLES = int(SAMPLE_RATE * SECONDS)

N_MELS     = 80
N_FFT      = 1024
WIN_LENGTH = 400
HOP_LENGTH = 160
FMIN       = 20
FMAX       = 7600

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Reproducibility
# ============================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Protocol parser  (identical to cnn_train.py)
# ============================================================
def read_protocol(protocol_path):
    items = []

    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) < 5:
                raise ValueError(f"Bad protocol line: {line}")

            file_id = parts[1]
            key     = parts[-1].lower()

            if key == "spoof":
                label = 0
            elif key == "bonafide":
                label = 1
            else:
                raise ValueError(f"Unknown label '{key}' in line: {line}")

            items.append((file_id, label))

    return items


def summarize_items(items, name):
    labels = np.asarray([label for _, label in items])

    spoof_count = int((labels == 0).sum())
    bona_count  = int((labels == 1).sum())
    total       = len(labels)

    print(f"{name} total:    {total}")
    print(f"{name} spoof:    {spoof_count}")
    print(f"{name} bonafide: {bona_count}")

    if bona_count > 0:
        print(f"{name} spoof/bonafide ratio: {spoof_count / bona_count:.2f}")

    print("-" * 80)


# ============================================================
# Dataset  (identical to cnn_train.py, train=False always)
# ============================================================
class ASVspoofLADataset(Dataset):
    def __init__(self, protocol_path, audio_dir):
        self.items     = read_protocol(protocol_path)
        self.audio_dir = audio_dir

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate = SAMPLE_RATE,
            n_fft       = N_FFT,
            win_length  = WIN_LENGTH,
            hop_length  = HOP_LENGTH,
            f_min       = FMIN,
            f_max       = FMAX,
            n_mels      = N_MELS,
            power       = 2.0,
            normalized  = False
        )

        self.db_transform = torchaudio.transforms.AmplitudeToDB(
            stype  = "power",
            top_db = 80
        )

    def __len__(self):
        return len(self.items)

    def load_audio(self, file_id):
        audio_path = os.path.join(self.audio_dir, file_id + ".flac")

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Missing audio file: {audio_path}")

        wav, sr = torchaudio.load(audio_path)

        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)

        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)

        wav = wav.squeeze(0)

        wav = wav / (wav.abs().max() + 1e-8)

        if wav.numel() < NUM_SAMPLES:
            pad_len = NUM_SAMPLES - wav.numel()
            wav = F.pad(wav, (0, pad_len))
        else:
            # Centre-crop (no random offset — evaluation mode)
            start = max((wav.numel() - NUM_SAMPLES) // 2, 0)
            wav   = wav[start:start + NUM_SAMPLES]

        return wav

    def __getitem__(self, idx):
        file_id, label = self.items[idx]

        wav    = self.load_audio(file_id)
        mel    = self.mel_transform(wav)
        mel_db = self.db_transform(mel)

        # Per-utterance normalisation (identical to training)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        x = mel_db.unsqueeze(0)                        # (1, n_mels, T)
        y = torch.tensor(label, dtype=torch.long)

        return x, y, file_id


# ============================================================
# Model  (must be identical to cnn_train.py)
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, stride=stride, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return self.main(x) + self.shortcut(x)


class ASVspoofCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )

        self.encoder = nn.Sequential(
            ConvBlock(32,  64,  stride=2, dropout=0.05),
            ConvBlock(64,  128, stride=2, dropout=0.10),
            ConvBlock(128, 192, stride=2, dropout=0.20),
            ConvBlock(192, 256, stride=2, dropout=0.30),
            ConvBlock(256, 320, stride=2, dropout=0.35),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(320, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.50),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x      = self.stem(x)
        x      = self.encoder(x)
        x      = self.pool(x)
        logits = self.classifier(x)
        return logits


# ============================================================
# Metrics  (identical to cnn_train.py)
# ============================================================
def compute_eer(labels, scores):
    labels = np.asarray(labels).astype(np.int32)
    scores = np.asarray(scores).astype(np.float64)

    bona_scores  = scores[labels == 1]
    spoof_scores = scores[labels == 0]

    if len(bona_scores) == 0 or len(spoof_scores) == 0:
        return float("nan")

    thresholds = np.sort(np.unique(scores))

    fars, frrs = [], []

    for threshold in thresholds:
        far = np.mean(spoof_scores >= threshold)
        frr = np.mean(bona_scores  <  threshold)
        fars.append(far)
        frrs.append(frr)

    fars = np.asarray(fars)
    frrs = np.asarray(frrs)

    idx = np.argmin(np.abs(fars - frrs))
    eer = 0.5 * (fars[idx] + frrs[idx])

    return float(eer)


def find_best_threshold_for_balanced_error(labels, scores):
    labels = np.asarray(labels).astype(np.int32)
    scores = np.asarray(scores).astype(np.float64)

    thresholds = np.sort(np.unique(scores))

    best_threshold      = 0.5
    best_balanced_error = float("inf")
    best_total_error    = float("inf")
    best_spoof_error    = float("inf")
    best_bona_error     = float("inf")

    for threshold in thresholds:
        preds = (scores >= threshold).astype(np.int32)

        total_error = np.mean(preds != labels)
        spoof_mask  = labels == 0
        bona_mask   = labels == 1
        spoof_error = np.mean(preds[spoof_mask] != labels[spoof_mask])
        bona_error  = np.mean(preds[bona_mask]  != labels[bona_mask])
        balanced_error = 0.5 * (spoof_error + bona_error)

        if balanced_error < best_balanced_error:
            best_balanced_error = balanced_error
            best_threshold      = threshold
            best_total_error    = total_error
            best_spoof_error    = spoof_error
            best_bona_error     = bona_error

    return {
        "threshold":      float(best_threshold),
        "balanced_error": float(best_balanced_error),
        "total_error":    float(best_total_error),
        "spoof_error":    float(best_spoof_error),
        "bona_error":     float(best_bona_error)
    }


class MetricTracker:
    def __init__(self):
        self.total_correct = self.total_count  = 0
        self.spoof_correct = self.spoof_count  = 0
        self.bona_correct  = self.bona_count   = 0

    def update(self, preds, labels):
        preds  = preds.detach()
        labels = labels.detach()
        correct = preds == labels

        self.total_correct += correct.sum().item()
        self.total_count   += labels.numel()

        spoof_mask = labels == 0
        bona_mask  = labels == 1

        self.spoof_correct += correct[spoof_mask].sum().item()
        self.spoof_count   += spoof_mask.sum().item()

        self.bona_correct  += correct[bona_mask].sum().item()
        self.bona_count    += bona_mask.sum().item()

    def total_error(self):
        return 1.0 - self.total_correct / max(self.total_count, 1)

    def spoof_error(self):
        return 1.0 - self.spoof_correct / max(self.spoof_count, 1)

    def bona_error(self):
        return 1.0 - self.bona_correct / max(self.bona_count, 1)

    def balanced_error(self):
        return 0.5 * (self.spoof_error() + self.bona_error())

    def as_dict(self):
        return {
            "total_err":    self.total_error(),
            "spoof_err":    self.spoof_error(),
            "bona_err":     self.bona_error(),
            "balanced_err": self.balanced_error()
        }


# ============================================================
# Evaluation loop
# ============================================================
@torch.no_grad()
def evaluate(model, loader, split_name="Eval"):
    model.eval()

    tracker = MetricTracker()

    all_labels = []
    all_scores = []

    pbar = tqdm(loader, desc=f"Evaluating [{split_name}]", dynamic_ncols=True)

    for step, batch in enumerate(pbar, start=1):
        x, y, _ = batch

        x = x.to(DEVICE, non_blocking=False)
        y = y.to(DEVICE, non_blocking=False)

        logits = model(x)
        probs  = torch.softmax(logits, dim=1)

        bonafide_scores = probs[:, 1]
        preds           = torch.argmax(logits, dim=1)

        batch_err = 1.0 - (preds == y).sum().item() / y.numel()

        tracker.update(preds, y)

        all_labels.extend(y.detach().cpu().numpy().tolist())
        all_scores.extend(bonafide_scores.detach().cpu().numpy().tolist())

        metrics = tracker.as_dict()

        tqdm.write(
            f"[{split_name} | Step {step:04d}/{len(loader):04d}] "
            f"batch_err={batch_err * 100:.2f}% | "
            f"raw_total_err={metrics['total_err']    * 100:.2f}% | "
            f"raw_spoof_err={metrics['spoof_err']    * 100:.2f}% | "
            f"raw_bona_err={metrics['bona_err']      * 100:.2f}% | "
            f"raw_balanced_err={metrics['balanced_err'] * 100:.2f}%"
        )

        pbar.set_postfix(
            batch_err=f"{batch_err * 100:.2f}%",
            bal_err=f"{metrics['balanced_err'] * 100:.2f}%"
        )

    raw_metrics = tracker.as_dict()

    eer = compute_eer(labels=all_labels, scores=all_scores)

    threshold_metrics = find_best_threshold_for_balanced_error(
        labels=all_labels,
        scores=all_scores
    )

    return raw_metrics, eer, threshold_metrics


# ============================================================
# Main
# ============================================================
def make_loader(protocol_path, audio_dir):
    dataset = ASVspoofLADataset(protocol_path=protocol_path, audio_dir=audio_dir)
    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        drop_last=False
    )
    return dataset, loader


def print_split_results(split_name, raw_metrics, eer, threshold_metrics):
    print(f"\n{split_name} Results")
    print("-" * 80)
    print(
        f"Raw total err:         {raw_metrics['total_err']    * 100:.2f}%\n"
        f"Raw spoof err:         {raw_metrics['spoof_err']    * 100:.2f}%\n"
        f"Raw bonafide err:      {raw_metrics['bona_err']     * 100:.2f}%\n"
        f"Raw balanced err:      {raw_metrics['balanced_err'] * 100:.2f}%\n"
        f"EER:                   {eer                         * 100:.2f}%"
    )
    print()
    print(
        f"Tuned threshold:       {threshold_metrics['threshold']      :.6f}\n"
        f"Tuned total err:       {threshold_metrics['total_error']    * 100:.2f}%\n"
        f"Tuned spoof err:       {threshold_metrics['spoof_error']    * 100:.2f}%\n"
        f"Tuned bonafide err:    {threshold_metrics['bona_error']     * 100:.2f}%\n"
        f"Tuned balanced err:    {threshold_metrics['balanced_error'] * 100:.2f}%"
    )
    print("-" * 80)


def main():
    seed_everything(SEED)

    print("=" * 80)
    print("ASVspoof2019 LA CNN  —  Train / Dev / Eval Evaluation")
    print("=" * 80)
    print(f"Device:          {DEVICE}")
    print(f"Checkpoint:      {CHECKPOINT_PATH}")
    print(f"Train protocol:  {TRAIN_PROTOCOL}")
    print(f"Dev protocol:    {DEV_PROTOCOL}")
    print(f"Eval protocol:   {EVAL_PROTOCOL}")
    print(f"Train audio:     {TRAIN_AUDIO}")
    print(f"Dev audio:       {DEV_AUDIO}")
    print(f"Eval audio:      {EVAL_AUDIO}")
    print("=" * 80)

    # ----------------------------------------------------------
    # Load checkpoint
    # ----------------------------------------------------------
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint  = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    saved_epoch = checkpoint.get("epoch", "?")
    saved_eer   = checkpoint.get("dev_eer", float("nan"))
    saved_thr   = checkpoint.get("threshold_metrics", {})

    print(f"Checkpoint epoch:             {saved_epoch}")
    print(f"Checkpoint dev EER:           {saved_eer * 100:.2f}%")
    if saved_thr:
        print(
            f"Checkpoint dev balanced err:  "
            f"{saved_thr.get('balanced_error', float('nan')) * 100:.2f}%"
        )
        print(
            f"Checkpoint dev threshold:     "
            f"{saved_thr.get('threshold', float('nan')):.6f}"
        )
    print("-" * 80)

    # ----------------------------------------------------------
    # Build model and load weights
    # ----------------------------------------------------------
    model = ASVspoofCNN(num_classes=2).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print("-" * 80)

    # ----------------------------------------------------------
    # Datasets and loaders
    # ----------------------------------------------------------
    train_dataset, train_loader = make_loader(TRAIN_PROTOCOL, TRAIN_AUDIO)
    dev_dataset,   dev_loader   = make_loader(DEV_PROTOCOL,   DEV_AUDIO)
    eval_dataset,  eval_loader  = make_loader(EVAL_PROTOCOL,  EVAL_AUDIO)

    summarize_items(train_dataset.items, "Train")
    summarize_items(dev_dataset.items,   "Dev")
    summarize_items(eval_dataset.items,  "Eval")

    # ----------------------------------------------------------
    # Run evaluation on all three splits
    # ----------------------------------------------------------
    train_raw, train_eer, train_thr = evaluate(model, train_loader, split_name="Train")
    print_split_results("Train", train_raw, train_eer, train_thr)

    dev_raw, dev_eer, dev_thr = evaluate(model, dev_loader, split_name="Dev")
    print_split_results("Dev", dev_raw, dev_eer, dev_thr)

    eval_raw, eval_eer, eval_thr = evaluate(model, eval_loader, split_name="Eval")
    print_split_results("Eval", eval_raw, eval_eer, eval_thr)

    # ----------------------------------------------------------
    # Unified summary table
    # ----------------------------------------------------------
    print()
    print("=" * 80)
    print("Final Summary")
    print("=" * 80)
    print(f"{'Metric':<35} {'Train':>10} {'Dev':>10} {'Eval':>10}")
    print("-" * 80)
    print(f"{'EER (%)' :<35} {train_eer * 100:>10.2f} {dev_eer * 100:>10.2f} {eval_eer * 100:>10.2f}")
    print(f"{'Raw balanced err (%)':<35} {train_raw['balanced_err'] * 100:>10.2f} {dev_raw['balanced_err'] * 100:>10.2f} {eval_raw['balanced_err'] * 100:>10.2f}")
    print(f"{'Raw spoof err (%)':<35} {train_raw['spoof_err']    * 100:>10.2f} {dev_raw['spoof_err']    * 100:>10.2f} {eval_raw['spoof_err']    * 100:>10.2f}")
    print(f"{'Raw bonafide err (%)':<35} {train_raw['bona_err']     * 100:>10.2f} {dev_raw['bona_err']     * 100:>10.2f} {eval_raw['bona_err']     * 100:>10.2f}")
    print(f"{'Raw total err (%)':<35} {train_raw['total_err']    * 100:>10.2f} {dev_raw['total_err']    * 100:>10.2f} {eval_raw['total_err']    * 100:>10.2f}")
    print(f"{'Tuned balanced err (%)':<35} {train_thr['balanced_error'] * 100:>10.2f} {dev_thr['balanced_error'] * 100:>10.2f} {eval_thr['balanced_error'] * 100:>10.2f}")
    print(f"{'Tuned threshold':<35} {train_thr['threshold']:>10.6f} {dev_thr['threshold']:>10.6f} {eval_thr['threshold']:>10.6f}")
    print("-" * 80)

    train_dev_gap  = (dev_eer  - train_eer) * 100
    dev_eval_gap   = (eval_eer - dev_eer)   * 100
    train_eval_gap = (eval_eer - train_eer) * 100

    def signed(v):
        return f"+{v:.2f}" if v >= 0 else f"{v:.2f}"

    print(f"EER gap  train→dev:           {signed(train_dev_gap)}%")
    print(f"EER gap  dev→eval:            {signed(dev_eval_gap)}%")
    print(f"EER gap  train→eval:          {signed(train_eval_gap)}%")
    print("=" * 80)


if __name__ == "__main__":
    main()