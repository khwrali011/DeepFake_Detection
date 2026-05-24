"""
aasist_eval.py  —  Train / Dev / Eval EER evaluation
=====================================================
Loads best_aasist_eer.pt produced by aasist_train.py and runs
all three splits through the same evaluate() pipeline.
No training code, no gradient computation.
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import math
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import torchaudio

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True


# ============================================================
# User paths  — edit these to match your setup
# ============================================================
DATA_PATH = r"C:\Users\USER\Desktop\LA"

TRAIN_PROTOCOL = os.path.join(DATA_PATH, "ASVspoof2019_LA_cm_protocols",
                               "ASVspoof2019.LA.cm.train.trn.txt")
DEV_PROTOCOL   = os.path.join(DATA_PATH, "ASVspoof2019_LA_cm_protocols",
                               "ASVspoof2019.LA.cm.dev.trl.txt")
EVAL_PROTOCOL  = os.path.join(DATA_PATH, "ASVspoof2019_LA_cm_protocols",
                               "ASVspoof2019.LA.cm.eval.trl.txt")

TRAIN_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_train", "flac")
DEV_AUDIO   = os.path.join(DATA_PATH, "ASVspoof2019_LA_dev",   "flac")
EVAL_AUDIO  = os.path.join(DATA_PATH, "ASVspoof2019_LA_eval",  "flac")

CHECKPOINT_PATH = "best_aasist_eer.pt"


# ============================================================
# Config  (must match aasist_train.py exactly)
# ============================================================
SEED        = 42
BATCH_SIZE  = 12      # physical batch × 2 (same as eval in training script)
NUM_WORKERS = 0

SAMPLE_RATE = 16_000
SECONDS     = 4.0
NUM_SAMPLES = int(SAMPLE_RATE * SECONDS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model config — must match whichever CFG was used during training
CFG_TINY = dict(
    sinc_out     = 24,
    enc_filts    = [[1, 16], [16, 16], [16, 32], [32, 32]],
    pool_h       = 8,
    pool_w       = 8,
    gat_dim1     = 16,
    gat_dim2     = 8,
    temperatures = [2.0, 2.0, 100.0, 100.0],
)

CFG_L = dict(
    sinc_out     = 24,
    enc_filts    = [[1, 32], [32, 32], [32, 32], [32, 32]],
    pool_h       = 10,
    pool_w       = 10,
    gat_dim1     = 32,
    gat_dim2     = 16,
    temperatures = [2.0, 2.0, 100.0, 100.0],
)

CFG_FULL = dict(
    sinc_out     = 70,
    enc_filts    = [[1, 32], [32, 32], [32, 64], [64, 64]],
    pool_h       = 23,
    pool_w       = 29,
    gat_dim1     = 64,
    gat_dim2     = 32,
    temperatures = [2.0, 2.0, 100.0, 100.0],
)

CFG = CFG_TINY   # ← must match what was used in aasist_train.py


# ============================================================
# Reproducibility
# ============================================================
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ============================================================
# Protocol reader  (identical to aasist_train.py)
# ============================================================
def read_protocol(path: str) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 5:
                raise ValueError(f"Bad protocol line: {line.rstrip()}")
            file_id = parts[1]
            key     = parts[-1].lower()
            if   key == "bonafide": label = 1
            elif key == "spoof":    label = 0
            else: raise ValueError(f"Unknown key '{key}' in: {line.rstrip()}")
            items.append((file_id, label))
    return items


def summarize_protocol(items: List[Tuple[str, int]], name: str) -> None:
    lbs     = np.array([lb for _, lb in items])
    n_bona  = int((lbs == 1).sum())
    n_spoof = int((lbs == 0).sum())
    print(f"[{name}] total={len(lbs):6d}  bona={n_bona:5d}  "
          f"spoof={n_spoof:6d}  ratio={n_spoof / max(n_bona, 1):.1f}")


# ============================================================
# Dataset  (identical to aasist_train.py, train=False always)
# ============================================================
class ASVspoofRawDataset(Dataset):
    def __init__(self, protocol_path: str, audio_dir: str) -> None:
        self.items     = read_protocol(protocol_path)
        self.audio_dir = audio_dir

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, file_id: str) -> torch.Tensor:
        path = os.path.join(self.audio_dir, file_id + ".flac")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing audio: {path}")
        wav, sr = torchaudio.load(path)
        if wav.size(0) > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        wav = wav.squeeze(0)
        mx  = wav.abs().max()
        if mx > 0:
            wav = wav / mx
        return wav

    def _fix_len(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.numel()
        if n < NUM_SAMPLES:
            reps = math.ceil(NUM_SAMPLES / n)
            wav  = wav.repeat(reps)[:NUM_SAMPLES]
        elif n > NUM_SAMPLES:
            # Centre-crop (no random offset — evaluation mode)
            start = (n - NUM_SAMPLES) // 2
            wav   = wav[start:start + NUM_SAMPLES]
        return wav

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        file_id, label = self.items[idx]
        wav = self._load(file_id)
        wav = self._fix_len(wav)
        # No augmentation for evaluation
        return wav.unsqueeze(0), torch.tensor(label, dtype=torch.long), file_id


# ============================================================
# Model  (identical to aasist_train.py)
# ============================================================
class SincConv(nn.Module):
    @staticmethod
    def _to_mel(hz):  return 2595 * math.log10(1 + hz / 700)
    @staticmethod
    def _to_hz(mel):  return 700  * (10 ** (mel / 2595) - 1)

    def __init__(self, out_channels: int, kernel_size: int = 128,
                 sample_rate: int = 16_000,
                 min_low_hz: float = 50.0,
                 min_band_hz: float = 50.0) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.kernel_size  = kernel_size
        self.sample_rate  = sample_rate
        self.min_low_hz   = min_low_hz
        self.min_band_hz  = min_band_hz

        low  = 30.0
        high = sample_rate / 2 - (min_low_hz + min_band_hz)
        mel  = np.linspace(self._to_mel(low), self._to_mel(high), out_channels + 1)
        hz   = self._to_hz(mel)

        self.low_hz_  = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1))
        self.band_hz_ = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1))

        n_lin = torch.linspace(0, (kernel_size - 1) / 2,
                               steps=int(kernel_size // 2))
        self.register_buffer("window_",
            0.54 - 0.46 * torch.cos(2 * math.pi * n_lin / kernel_size))

        n = (kernel_size - 1) / 2.0
        self.register_buffer("n_",
            2 * math.pi * torch.arange(-n, 0).view(1, -1) / sample_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low  = self.min_low_hz  + torch.abs(self.low_hz_)
        high = torch.clamp(
            low + self.min_band_hz + torch.abs(self.band_hz_),
            self.min_low_hz, self.sample_rate / 2)
        band = (high - low)[:, 0]

        f_low  = torch.matmul(low,  self.n_)
        f_high = torch.matmul(high, self.n_)

        bp_left   = (torch.sin(f_high) - torch.sin(f_low)) / (self.n_ / 2) * self.window_
        bp_center = 2 * band.view(-1, 1)
        bp_right  = torch.flip(bp_left, dims=[1])
        bp        = torch.cat([bp_left, bp_center, bp_right], dim=1)
        bp        = bp / (2 * band[:, None])

        filters = bp.view(self.out_channels, 1, self.kernel_size)
        return F.conv1d(x, filters, padding=self.kernel_size // 2)


class Res2DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.bn1   = nn.BatchNorm2d(in_ch)
        self.act   = nn.LeakyReLU(0.3, inplace=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.skip  = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                      if in_ch != out_ch else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(x))
        h = self.conv1(h)
        h = self.act(self.bn2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class Encoder(nn.Module):
    def __init__(self, sinc_out: int, enc_filts: List[List[int]]) -> None:
        super().__init__()
        self.sinc   = SincConv(sinc_out, kernel_size=128, sample_rate=SAMPLE_RATE)
        self.bn0    = nn.BatchNorm2d(1)
        self.act    = nn.LeakyReLU(0.3, inplace=True)
        blocks = []
        for (ic, oc) in enc_filts:
            blocks.append(Res2DBlock(ic, oc))
            blocks.append(nn.MaxPool2d(2))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sinc(x)
        x = x.unsqueeze(1)
        x = self.act(self.bn0(x))
        x = self.blocks(x)
        return x


class LightGAT(nn.Module):
    def __init__(self, in_dim: int, out_dim: int,
                 temperature: float = 1.0) -> None:
        super().__init__()
        self.temp  = temperature
        self.W     = nn.Linear(in_dim, out_dim, bias=False)
        self.score = nn.Linear(out_dim, 1,      bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h   = self.W(x)
        a   = torch.softmax(self.score(h) / self.temp, dim=1)
        ctx = (a * h).sum(dim=1, keepdim=True)
        return F.elu(h + ctx)


class HSGAL(nn.Module):
    def __init__(self, in_dim: int, out_dim: int,
                 temperature: float = 1.0) -> None:
        super().__init__()
        self.gat = LightGAT(in_dim, out_dim, temperature)

    def forward(self, gt: torch.Tensor, gs: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        stack    = torch.cat([gt, gs], dim=1).mean(1, keepdim=True)
        combined = torch.cat([gt, gs, stack], dim=1)
        out      = self.gat(combined)
        Nt, Ns   = gt.size(1), gs.size(1)
        return out[:, :Nt], out[:, Nt:Nt + Ns], out[:, -1:]


class AASIST(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        sinc_out  = cfg["sinc_out"]
        enc_filts = cfg["enc_filts"]
        pool_h    = cfg["pool_h"]
        pool_w    = cfg["pool_w"]
        gat_dim1  = cfg["gat_dim1"]
        gat_dim2  = cfg["gat_dim2"]
        temps     = cfg["temperatures"]
        C_enc     = enc_filts[-1][-1]

        self.encoder    = Encoder(sinc_out, enc_filts)
        self.adapt_pool = nn.AdaptiveAvgPool2d((pool_h, pool_w))
        self.proj_t     = nn.Linear(C_enc * pool_w, gat_dim1, bias=False)
        self.proj_s     = nn.Linear(C_enc * pool_h, gat_dim1, bias=False)
        self.gat_t      = LightGAT(gat_dim1, gat_dim1, temps[0])
        self.gat_s      = LightGAT(gat_dim1, gat_dim1, temps[1])
        self.hsgal1     = HSGAL(gat_dim1, gat_dim1, temps[2])
        self.hsgal2     = HSGAL(gat_dim1, gat_dim2, temps[3])

        readout_dim   = 4 * gat_dim2
        self.bn_out   = nn.BatchNorm1d(readout_dim)
        self.drop     = nn.Dropout(0.1)
        self.fc       = nn.Linear(readout_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.adapt_pool(x)
        B, C, H, W = x.shape

        gt = x.permute(0, 2, 1, 3).reshape(B, H, C * W)
        gs = x.permute(0, 3, 1, 2).reshape(B, W, C * H)
        gt = self.proj_t(gt)
        gs = self.proj_s(gs)
        gt = self.gat_t(gt)
        gs = self.gat_s(gs)
        gt, gs, _   = self.hsgal1(gt, gs)
        gt, gs, stk = self.hsgal2(gt, gs)

        gt_max  = gt.max(1).values
        gs_max  = gs.max(1).values
        mgo     = torch.max(gt_max, gs_max)
        stk_out = stk.squeeze(1)

        out = torch.cat([gt_max, gs_max, mgo, stk_out], dim=-1)
        out = self.drop(self.bn_out(out))
        return self.fc(out)


# ============================================================
# EER  (identical to aasist_train.py)
# ============================================================
def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    bona_sc  = scores[labels == 1]
    spoof_sc = scores[labels == 0]
    thresholds = np.linspace(scores.min(), scores.max(), 2000)
    frr = np.array([(bona_sc  < t).mean() for t in thresholds])
    far = np.array([(spoof_sc >= t).mean() for t in thresholds])
    idx = np.abs(frr - far).argmin()
    return float((frr[idx] + far[idx]) / 2)


# ============================================================
# Evaluation loop  (identical to aasist_train.py)
# ============================================================
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             split: str = "Split") -> Tuple[float, float, float]:
    model.eval()
    all_scores, all_labels = [], []

    for wav, labels, _ in tqdm(loader, desc=f"Evaluating [{split}]",
                                dynamic_ncols=True):
        wav    = wav.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            logits = model(wav)

        # LLR score: higher → more bonafide (same as training script)
        scores = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        all_scores.extend(scores)
        all_labels.extend(labels.cpu().numpy())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    eer = compute_eer(all_scores, all_labels)

    bona_sc  = all_scores[all_labels == 1]
    spoof_sc = all_scores[all_labels == 0]
    thresholds = np.linspace(all_scores.min(), all_scores.max(), 2000)
    frr_arr = np.array([(bona_sc  < t).mean() for t in thresholds])
    far_arr = np.array([(spoof_sc >= t).mean() for t in thresholds])
    idx     = np.abs(frr_arr - far_arr).argmin()
    far_at_eer = float(far_arr[idx])
    frr_at_eer = float(frr_arr[idx])

    return eer, far_at_eer, frr_at_eer


def make_loader(protocol: str, audio_dir: str) -> Tuple[ASVspoofRawDataset, DataLoader]:
    dataset = ASVspoofRawDataset(protocol, audio_dir)
    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        drop_last=False
    )
    return dataset, loader


def print_split_results(split_name: str, eer: float,
                        far: float, frr: float) -> None:
    print(f"\n{split_name} Results")
    print("-" * 80)
    print(
        f"EER:                   {eer * 100:.2f}%\n"
        f"FAR @ EER (spoof→bona):{far * 100:.2f}%\n"
        f"FRR @ EER (bona→spoof):{frr * 100:.2f}%"
    )
    print("-" * 80)


# ============================================================
# Main
# ============================================================
def main() -> None:
    seed_everything(SEED)

    print("=" * 80)
    print("ASVspoof2019 LA AASIST  —  Train / Dev / Eval Evaluation")
    print("=" * 80)
    print(f"Device:          {DEVICE}")
    print(f"Checkpoint:      {CHECKPOINT_PATH}")
    print(f"Train protocol:  {TRAIN_PROTOCOL}")
    print(f"Dev protocol:    {DEV_PROTOCOL}")
    print(f"Eval protocol:   {EVAL_PROTOCOL}")
    print("=" * 80)

    # ----------------------------------------------------------
    # Load checkpoint
    # ----------------------------------------------------------
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)

    saved_epoch = ckpt.get("epoch", "?")
    saved_eer   = ckpt.get("eer",   float("nan"))
    print(f"Checkpoint epoch:    {saved_epoch}")
    print(f"Checkpoint dev EER:  {saved_eer * 100:.2f}%")
    print("-" * 80)

    # ----------------------------------------------------------
    # Build model and load weights
    # ----------------------------------------------------------
    model = AASIST(CFG).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print("-" * 80)

    # ----------------------------------------------------------
    # Datasets and loaders
    # ----------------------------------------------------------
    train_ds, train_loader = make_loader(TRAIN_PROTOCOL, TRAIN_AUDIO)
    dev_ds,   dev_loader   = make_loader(DEV_PROTOCOL,   DEV_AUDIO)
    eval_ds,  eval_loader  = make_loader(EVAL_PROTOCOL,  EVAL_AUDIO)

    summarize_protocol(train_ds.items, "Train")
    summarize_protocol(dev_ds.items,   "Dev  ")
    summarize_protocol(eval_ds.items,  "Eval ")
    print("-" * 80)

    # ----------------------------------------------------------
    # Run evaluation on all three splits
    # ----------------------------------------------------------
    train_eer, train_far, train_frr = evaluate(model, train_loader, split="Train")
    print_split_results("Train", train_eer, train_far, train_frr)

    dev_eer, dev_far, dev_frr = evaluate(model, dev_loader, split="Dev")
    print_split_results("Dev", dev_eer, dev_far, dev_frr)

    eval_eer, eval_far, eval_frr = evaluate(model, eval_loader, split="Eval")
    print_split_results("Eval", eval_eer, eval_far, eval_frr)

    # ----------------------------------------------------------
    # Unified summary table
    # ----------------------------------------------------------
    print()
    print("=" * 80)
    print("Final Summary")
    print("=" * 80)
    print(f"{'Metric':<35} {'Train':>10} {'Dev':>10} {'Eval':>10}")
    print("-" * 80)
    print(f"{'EER (%)':<35} {train_eer * 100:>10.2f} {dev_eer * 100:>10.2f} {eval_eer * 100:>10.2f}")
    print(f"{'FAR @ EER (spoof→bona) (%)':<35} {train_far * 100:>10.2f} {dev_far * 100:>10.2f} {eval_far * 100:>10.2f}")
    print(f"{'FRR @ EER (bona→spoof) (%)':<35} {train_frr * 100:>10.2f} {dev_frr * 100:>10.2f} {eval_frr * 100:>10.2f}")
    print("-" * 80)

    def signed(v: float) -> str:
        return f"+{v:.2f}" if v >= 0 else f"{v:.2f}"

    train_dev_gap  = (dev_eer  - train_eer) * 100
    dev_eval_gap   = (eval_eer - dev_eer)   * 100
    train_eval_gap = (eval_eer - train_eer) * 100

    print(f"EER gap  train→dev:           {signed(train_dev_gap)}%")
    print(f"EER gap  dev→eval:            {signed(dev_eval_gap)}%")
    print(f"EER gap  train→eval:          {signed(train_eval_gap)}%")
    print("=" * 80)


if __name__ == "__main__":
    main()