import os
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchaudio


# ============================================================
# User paths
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

TRAIN_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_train", "flac")
DEV_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_dev", "flac")


# ============================================================
# Config
# ============================================================
BATCH_SIZE = 32
NUM_WORKERS = 0
SEED = 42

SAMPLE_RATE = 16000
SECONDS = 4.0
NUM_SAMPLES = int(SAMPLE_RATE * SECONDS)

N_MELS = 80
N_FFT = 1024
WIN_LENGTH = 400
HOP_LENGTH = 160
FMIN = 20
FMAX = 7600

EPOCHS = 5
LR = 1e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 3e-4

LABEL_SMOOTHING = 0.05
EARLY_STOP_PATIENCE = 12

BEST_MODEL_PATH = "best_asvspoof2019_la_cnn_by_eer.pt"
LAST_MODEL_PATH = "last_asvspoof2019_la_cnn.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Reproducibility
# ============================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ============================================================
# Protocol parser
#
# ASVspoof2019 LA protocol normally:
# speaker_id file_id system_id attack_id key
#
# Example:
# LA_0079 LA_T_1138215 - - bonafide
# LA_0079 LA_T_1271820 A01 T01 spoof
#
# Label mapping:
# spoof    -> 0
# bonafide -> 1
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
            key = parts[-1].lower()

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
    bona_count = int((labels == 1).sum())
    total = len(labels)

    print(f"{name} total:    {total}")
    print(f"{name} spoof:    {spoof_count}")
    print(f"{name} bonafide: {bona_count}")

    if bona_count > 0:
        print(f"{name} spoof/bonafide ratio: {spoof_count / bona_count:.2f}")

    print("-" * 80)


# ============================================================
# Dataset
# ============================================================
class ASVspoofLADataset(Dataset):
    def __init__(self, protocol_path, audio_dir, train=True):
        self.items = read_protocol(protocol_path)
        self.audio_dir = audio_dir
        self.train = train

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            f_min=FMIN,
            f_max=FMAX,
            n_mels=N_MELS,
            power=2.0,
            normalized=False
        )

        self.db_transform = torchaudio.transforms.AmplitudeToDB(
            stype="power",
            top_db=80
        )

    def __len__(self):
        return len(self.items)

    def load_audio(self, file_id):
        audio_path = os.path.join(self.audio_dir, file_id + ".flac")

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Missing audio file: {audio_path}")

        wav, sr = torchaudio.load(audio_path)

        # Convert multi-channel to mono
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)

        wav = wav.squeeze(0)

        # Peak normalization
        wav = wav / (wav.abs().max() + 1e-8)

        # Fixed length crop/pad
        if wav.numel() < NUM_SAMPLES:
            pad_len = NUM_SAMPLES - wav.numel()
            wav = F.pad(wav, (0, pad_len))
        else:
            if self.train:
                max_start = wav.numel() - NUM_SAMPLES
                start = random.randint(0, max_start) if max_start > 0 else 0
            else:
                start = max((wav.numel() - NUM_SAMPLES) // 2, 0)

            wav = wav[start:start + NUM_SAMPLES]

        return wav

    def spec_augment(self, x):
        """
        x shape: [1, n_mels, time]
        Conservative SpecAugment to reduce overfitting.
        """

        # Frequency masking
        if random.random() < 0.50:
            max_width = 10
            width = random.randint(0, max_width)

            if width > 0 and x.size(1) > width:
                start = random.randint(0, x.size(1) - width)
                x[:, start:start + width, :] = 0

        # Time masking
        if random.random() < 0.50:
            max_width = 25
            width = random.randint(0, max_width)

            if width > 0 and x.size(2) > width:
                start = random.randint(0, x.size(2) - width)
                x[:, :, start:start + width] = 0

        return x

    def __getitem__(self, idx):
        file_id, label = self.items[idx]

        wav = self.load_audio(file_id)

        mel = self.mel_transform(wav)
        mel_db = self.db_transform(mel)

        # Per-utterance normalization
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        x = mel_db.unsqueeze(0)

        if self.train:
            x = self.spec_augment(x)

        y = torch.tensor(label, dtype=torch.long)

        return x, y, file_id


# ============================================================
# CNN model
#
# class 0 = spoof
# class 1 = bonafide
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),

            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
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
            nn.Conv2d(
                1,
                32,
                kernel_size=5,
                stride=1,
                padding=2,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )

        self.encoder = nn.Sequential(
            ConvBlock(32, 64, stride=2, dropout=0.05),
            ConvBlock(64, 128, stride=2, dropout=0.10),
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
        x = self.stem(x)
        x = self.encoder(x)
        x = self.pool(x)
        logits = self.classifier(x)
        return logits


# ============================================================
# Metrics
# ============================================================
def compute_eer(labels, scores):
    """
    labels:
        1 = bonafide
        0 = spoof

    scores:
        higher score means more likely bonafide
    """

    labels = np.asarray(labels).astype(np.int32)
    scores = np.asarray(scores).astype(np.float64)

    bona_scores = scores[labels == 1]
    spoof_scores = scores[labels == 0]

    if len(bona_scores) == 0 or len(spoof_scores) == 0:
        return float("nan")

    thresholds = np.sort(np.unique(scores))

    fars = []
    frrs = []

    for threshold in thresholds:
        # False acceptance rate:
        # spoof samples accepted as bonafide
        far = np.mean(spoof_scores >= threshold)

        # False rejection rate:
        # bonafide samples rejected as spoof
        frr = np.mean(bona_scores < threshold)

        fars.append(far)
        frrs.append(frr)

    fars = np.asarray(fars)
    frrs = np.asarray(frrs)

    idx = np.argmin(np.abs(fars - frrs))
    eer = 0.5 * (fars[idx] + frrs[idx])

    return float(eer)


def find_best_threshold_for_balanced_error(labels, scores):
    """
    Finds threshold that minimizes balanced error.

    labels:
        1 = bonafide
        0 = spoof

    scores:
        higher means more bonafide
    """

    labels = np.asarray(labels).astype(np.int32)
    scores = np.asarray(scores).astype(np.float64)

    thresholds = np.sort(np.unique(scores))

    best_threshold = 0.5
    best_balanced_error = float("inf")
    best_total_error = float("inf")
    best_spoof_error = float("inf")
    best_bona_error = float("inf")

    for threshold in thresholds:
        preds = (scores >= threshold).astype(np.int32)

        total_error = np.mean(preds != labels)

        spoof_mask = labels == 0
        bona_mask = labels == 1

        spoof_error = np.mean(preds[spoof_mask] != labels[spoof_mask])
        bona_error = np.mean(preds[bona_mask] != labels[bona_mask])

        balanced_error = 0.5 * (spoof_error + bona_error)

        if balanced_error < best_balanced_error:
            best_balanced_error = balanced_error
            best_threshold = threshold
            best_total_error = total_error
            best_spoof_error = spoof_error
            best_bona_error = bona_error

    return {
        "threshold": float(best_threshold),
        "balanced_error": float(best_balanced_error),
        "total_error": float(best_total_error),
        "spoof_error": float(best_spoof_error),
        "bona_error": float(best_bona_error)
    }


class MetricTracker:
    def __init__(self):
        self.total_correct = 0
        self.total_count = 0

        self.spoof_correct = 0
        self.spoof_count = 0

        self.bona_correct = 0
        self.bona_count = 0

    def update(self, preds, labels):
        preds = preds.detach()
        labels = labels.detach()

        correct = preds == labels

        self.total_correct += correct.sum().item()
        self.total_count += labels.numel()

        spoof_mask = labels == 0
        bona_mask = labels == 1

        self.spoof_correct += correct[spoof_mask].sum().item()
        self.spoof_count += spoof_mask.sum().item()

        self.bona_correct += correct[bona_mask].sum().item()
        self.bona_count += bona_mask.sum().item()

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
            "total_err": self.total_error(),
            "spoof_err": self.spoof_error(),
            "bona_err": self.bona_error(),
            "balanced_err": self.balanced_error()
        }


# ============================================================
# Training
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, scaler, epoch):
    model.train()

    tracker = MetricTracker()

    running_loss = 0.0
    running_count = 0

    pbar = tqdm(
        loader,
        desc=f"Train Epoch {epoch}",
        dynamic_ncols=True
    )

    for step, batch in enumerate(pbar, start=1):
        x, y, _ = batch

        x = x.to(DEVICE, non_blocking=False)
        y = y.to(DEVICE, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)

        if DEVICE == "cuda":
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            scaler.step(optimizer)
            scaler.update()

        else:
            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

        preds = torch.argmax(logits, dim=1)

        tracker.update(preds, y)

        running_loss += loss.item() * y.size(0)
        running_count += y.size(0)

        avg_loss = running_loss / max(running_count, 1)
        metrics = tracker.as_dict()

        pbar.set_postfix(
            loss=f"{avg_loss:.4f}",
            err=f"{metrics['total_err'] * 100:.2f}%",
            bal_err=f"{metrics['balanced_err'] * 100:.2f}%"
        )

    avg_loss = running_loss / max(running_count, 1)
    metrics = tracker.as_dict()

    return avg_loss, metrics


# ============================================================
# Evaluation
#
# Prints error on every evaluation step.
# Also returns threshold-tuned metrics.
# ============================================================
@torch.no_grad()
def evaluate(model, loader, criterion, epoch):
    model.eval()

    tracker = MetricTracker()

    running_loss = 0.0
    running_count = 0

    all_labels = []
    all_scores = []

    pbar = tqdm(
        loader,
        desc=f"Eval Epoch {epoch}",
        dynamic_ncols=True
    )

    for step, batch in enumerate(pbar, start=1):
        x, y, file_ids = batch

        x = x.to(DEVICE, non_blocking=False)
        y = y.to(DEVICE, non_blocking=False)

        logits = model(x)
        loss = criterion(logits, y)

        probs = torch.softmax(logits, dim=1)
        bonafide_scores = probs[:, 1]

        preds = torch.argmax(logits, dim=1)

        batch_err = 1.0 - (preds == y).sum().item() / y.numel()

        tracker.update(preds, y)

        running_loss += loss.item() * y.size(0)
        running_count += y.size(0)

        all_labels.extend(y.detach().cpu().numpy().tolist())
        all_scores.extend(bonafide_scores.detach().cpu().numpy().tolist())

        avg_loss = running_loss / max(running_count, 1)
        metrics = tracker.as_dict()

        tqdm.write(
            f"[Eval Epoch {epoch:03d} | Step {step:04d}/{len(loader):04d}] "
            f"batch_err={batch_err * 100:.2f}% | "
            f"raw_total_err={metrics['total_err'] * 100:.2f}% | "
            f"raw_spoof_err={metrics['spoof_err'] * 100:.2f}% | "
            f"raw_bona_err={metrics['bona_err'] * 100:.2f}% | "
            f"raw_balanced_err={metrics['balanced_err'] * 100:.2f}% | "
            f"loss={loss.item():.4f}"
        )

        pbar.set_postfix(
            batch_err=f"{batch_err * 100:.2f}%",
            total_err=f"{metrics['total_err'] * 100:.2f}%",
            bal_err=f"{metrics['balanced_err'] * 100:.2f}%"
        )

    avg_loss = running_loss / max(running_count, 1)
    raw_metrics = tracker.as_dict()

    eer = compute_eer(
        labels=all_labels,
        scores=all_scores
    )

    threshold_metrics = find_best_threshold_for_balanced_error(
        labels=all_labels,
        scores=all_scores
    )

    print()
    print("Threshold-tuned dev metrics:")
    print(
        f"Best threshold:        {threshold_metrics['threshold']:.6f}\n"
        f"Tuned total err:       {threshold_metrics['total_error'] * 100:.2f}%\n"
        f"Tuned spoof err:       {threshold_metrics['spoof_error'] * 100:.2f}%\n"
        f"Tuned bonafide err:    {threshold_metrics['bona_error'] * 100:.2f}%\n"
        f"Tuned balanced err:    {threshold_metrics['balanced_error'] * 100:.2f}%"
    )
    print()

    return avg_loss, raw_metrics, eer, threshold_metrics


# ============================================================
# Checkpoint helpers
# ============================================================
def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    dev_loss,
    raw_dev_metrics,
    dev_eer,
    threshold_metrics
):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "dev_loss": dev_loss,
            "raw_dev_metrics": raw_dev_metrics,
            "dev_eer": dev_eer,
            "threshold_metrics": threshold_metrics,
            "config": {
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "sample_rate": SAMPLE_RATE,
                "seconds": SECONDS,
                "num_samples": NUM_SAMPLES,
                "n_mels": N_MELS,
                "n_fft": N_FFT,
                "win_length": WIN_LENGTH,
                "hop_length": HOP_LENGTH,
                "fmin": FMIN,
                "fmax": FMAX,
                "label_smoothing": LABEL_SMOOTHING,
                "lr": LR,
                "min_lr": MIN_LR,
                "weight_decay": WEIGHT_DECAY
            }
        },
        path
    )


# ============================================================
# Main
# ============================================================
def main():
    seed_everything(SEED)

    print("=" * 80)
    print("ASVspoof2019 LA CNN Training")
    print("=" * 80)
    print(f"Device:         {DEVICE}")
    print(f"Batch size:     {BATCH_SIZE}")
    print(f"num_workers:    {NUM_WORKERS}")
    print(f"LR:             {LR}")
    print(f"Weight decay:   {WEIGHT_DECAY}")
    print(f"Label smoothing:{LABEL_SMOOTHING}")
    print(f"Train protocol: {TRAIN_PROTOCOL}")
    print(f"Dev protocol:   {DEV_PROTOCOL}")
    print(f"Train audio:    {TRAIN_AUDIO}")
    print(f"Dev audio:      {DEV_AUDIO}")
    print("=" * 80)

    train_dataset = ASVspoofLADataset(
        protocol_path=TRAIN_PROTOCOL,
        audio_dir=TRAIN_AUDIO,
        train=True
    )

    dev_dataset = ASVspoofLADataset(
        protocol_path=DEV_PROTOCOL,
        audio_dir=DEV_AUDIO,
        train=False
    )

    summarize_items(train_dataset.items, "Train")
    summarize_items(dev_dataset.items, "Dev")

    # ========================================================
    # Sqrt-balanced sampler
    #
    # Full inverse-frequency balancing can make training prior
    # too artificial for ASVspoof. Sqrt balancing reduces
    # imbalance without forcing exact 50/50 batches.
    # ========================================================
    train_labels = np.asarray([label for _, label in train_dataset.items])

    class_counts = np.bincount(train_labels, minlength=2)

    print("Class counts:")
    print(f"spoof count:    {class_counts[0]}")
    print(f"bonafide count: {class_counts[1]}")
    print("-" * 80)

    class_sample_weights = 1.0 / np.sqrt(np.maximum(class_counts, 1))

    sample_weights = np.asarray(
        [class_sample_weights[label] for label in train_labels],
        dtype=np.float64
    )

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        drop_last=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        drop_last=False
    )

    model = ASVspoofCNN(num_classes=2).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MIN_LR
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(DEVICE == "cuda")
    )

    best_eer = float("inf")
    best_tuned_balanced_error = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            epoch=epoch
        )

        dev_loss, raw_dev_metrics, dev_eer, threshold_metrics = evaluate(
            model=model,
            loader=dev_loader,
            criterion=criterion,
            epoch=epoch
        )

        scheduler.step()

        train_dev_gap = (
            raw_dev_metrics["balanced_err"] -
            train_metrics["balanced_err"]
        )

        tuned_train_gap = (
            threshold_metrics["balanced_error"] -
            train_metrics["balanced_err"]
        )

        print("-" * 80)
        print(f"Epoch {epoch:03d} Summary")
        print("-" * 80)

        print(
            f"Train loss:              {train_loss:.4f}\n"
            f"Train total err:         {train_metrics['total_err'] * 100:.2f}%\n"
            f"Train spoof err:         {train_metrics['spoof_err'] * 100:.2f}%\n"
            f"Train bonafide err:      {train_metrics['bona_err'] * 100:.2f}%\n"
            f"Train balanced err:      {train_metrics['balanced_err'] * 100:.2f}%"
        )

        print()

        print(
            f"Dev loss:                {dev_loss:.4f}\n"
            f"Raw dev total err:       {raw_dev_metrics['total_err'] * 100:.2f}%\n"
            f"Raw dev spoof err:       {raw_dev_metrics['spoof_err'] * 100:.2f}%\n"
            f"Raw dev bonafide err:    {raw_dev_metrics['bona_err'] * 100:.2f}%\n"
            f"Raw dev balanced err:    {raw_dev_metrics['balanced_err'] * 100:.2f}%\n"
            f"Dev EER:                 {dev_eer * 100:.2f}%"
        )

        print()

        print(
            f"Tuned threshold:         {threshold_metrics['threshold']:.6f}\n"
            f"Tuned dev total err:     {threshold_metrics['total_error'] * 100:.2f}%\n"
            f"Tuned dev spoof err:     {threshold_metrics['spoof_error'] * 100:.2f}%\n"
            f"Tuned dev bonafide err:  {threshold_metrics['bona_error'] * 100:.2f}%\n"
            f"Tuned dev balanced err:  {threshold_metrics['balanced_error'] * 100:.2f}%"
        )

        print()

        print(f"Raw balanced train/dev gap:   {train_dev_gap * 100:.2f}%")
        print(f"Tuned balanced train/dev gap: {tuned_train_gap * 100:.2f}%")
        print(f"Current LR:                   {scheduler.get_last_lr()[0]:.8f}")
        print("-" * 80)

        # Save last checkpoint every epoch
        save_checkpoint(
            path=LAST_MODEL_PATH,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            dev_loss=dev_loss,
            raw_dev_metrics=raw_dev_metrics,
            dev_eer=dev_eer,
            threshold_metrics=threshold_metrics
        )

        # Select best by:
        # 1. EER
        # 2. tuned balanced error
        improved = False

        if dev_eer < best_eer:
            improved = True
        elif (
            np.isclose(dev_eer, best_eer)
            and threshold_metrics["balanced_error"] < best_tuned_balanced_error
        ):
            improved = True

        if improved:
            best_eer = dev_eer
            best_tuned_balanced_error = threshold_metrics["balanced_error"]
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                path=BEST_MODEL_PATH,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                dev_loss=dev_loss,
                raw_dev_metrics=raw_dev_metrics,
                dev_eer=dev_eer,
                threshold_metrics=threshold_metrics
            )

            print(
                f"Saved best model:        {BEST_MODEL_PATH}\n"
                f"Best epoch:              {best_epoch}\n"
                f"Best dev EER:            {best_eer * 100:.2f}%\n"
                f"Best tuned balanced err: {best_tuned_balanced_error * 100:.2f}%\n"
                f"Best tuned threshold:    {threshold_metrics['threshold']:.6f}"
            )

        else:
            epochs_without_improvement += 1

            print(
                f"No EER improvement for "
                f"{epochs_without_improvement}/{EARLY_STOP_PATIENCE} epochs."
            )

        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print("=" * 80)
            print("Early stopping triggered.")
            print(f"Best epoch:              {best_epoch}")
            print(f"Best dev EER:            {best_eer * 100:.2f}%")
            print(f"Best tuned balanced err: {best_tuned_balanced_error * 100:.2f}%")
            print(f"Best model path:         {BEST_MODEL_PATH}")
            print("=" * 80)
            break

    print("=" * 80)
    print("Training complete.")
    print(f"Best epoch:              {best_epoch}")
    print(f"Best dev EER:            {best_eer * 100:.2f}%")
    print(f"Best tuned balanced err: {best_tuned_balanced_error * 100:.2f}%")
    print(f"Best model path:         {BEST_MODEL_PATH}")
    print(f"Last model path:         {LAST_MODEL_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()