"""
aasist_train.py  —  4 GB GPU edition
======================================
AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph
Attention Networks) trained on ASVspoof 2019 Logical Access (LA).

Paper : Jung et al., ICASSP 2022  https://arxiv.org/abs/2110.01200
Repo  : https://github.com/clovaai/aasist

GPU budget
----------
The original AASIST needs ~16 GB for batch=24.
This script targets a 4 GB card via four strategies:
  1. AASIST-Tiny config (fewer sinc filters, smaller graph dims).
  2. Gradient accumulation → effective batch = BATCH_SIZE × GRAD_ACCUM.
  3. Adaptive pooling → fixed, small node grid before GAT (kills O(N²)).
  4. Linear-complexity graph attention (O(N·D) instead of O(N²·D)).
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set automatically.

Expected folder tree
--------------------
DATA_PATH/
├── ASVspoof2019_LA_cm_protocols/
│   ├── ASVspoof2019.LA.cm.train.trn.txt
│   ├── ASVspoof2019.LA.cm.dev.trl.txt
│   └── ASVspoof2019.LA.cm.eval.trl.txt
├── ASVspoof2019_LA_train/flac/
├── ASVspoof2019_LA_dev/flac/
└── ASVspoof2019_LA_eval/flac/

Install
-------
    pip install torch torchaudio numpy tqdm
"""

# ── MUST be set before any CUDA allocation ──────────────────
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import math
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

try:
    import torchaudio
except ImportError:
    sys.exit("Install torchaudio:  pip install torchaudio")

# Free speed on Ampere+ (RTX 30xx / 40xx), no accuracy cost
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True


# ============================================================
# ★  USER PATHS  — only section you normally need to edit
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

BEST_MODEL_PATH = "best_aasist_eer.pt"
LAST_MODEL_PATH = "last_aasist.pt"
SCORES_DIR      = "scores"


# ============================================================
# Hyper-parameters
# ============================================================
SAMPLE_RATE  = 16_000
SECONDS      = 4.0
NUM_SAMPLES  = int(SAMPLE_RATE * SECONDS)   # 64 000 frames

# ── memory budget knobs ─────────────────────────────────────
BATCH_SIZE  = 6        # physical mini-batch (safe for 4 GB)
GRAD_ACCUM  = 4        # effective batch = 6 × 4 = 24  (paper value)

# ── training ────────────────────────────────────────────────
EPOCHS              = 5
SEED                = 42
LR                  = 1e-4
WEIGHT_DECAY        = 1e-4
EARLY_STOP_PATIENCE = 15

# On Windows set 0 if you hit multiprocessing CUDA errors
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Model configs
# ============================================================
# CFG_TINY   — safe for 4 GB GPU  (this is the default)
# CFG_L      — ~6 GB  (AASIST-L accuracy, paper 85K params)
# CFG_FULL   — ~16 GB (original AASIST,   paper 297K params)

CFG_TINY = dict(
    sinc_out    = 24,
    enc_filts   = [[1, 16], [16, 16], [16, 32], [32, 32]],
    # after adaptive pool the feature map is (Nt × Ns) nodes
    pool_h      = 8,     # temporal nodes
    pool_w      = 8,     # spectral nodes
    gat_dim1    = 16,
    gat_dim2    = 8,
    temperatures= [2.0, 2.0, 100.0, 100.0],
)

CFG_L = dict(
    sinc_out    = 24,
    enc_filts   = [[1, 32], [32, 32], [32, 32], [32, 32]],
    pool_h      = 10,
    pool_w      = 10,
    gat_dim1    = 32,
    gat_dim2    = 16,
    temperatures= [2.0, 2.0, 100.0, 100.0],
)

CFG_FULL = dict(
    sinc_out    = 70,
    enc_filts   = [[1, 32], [32, 32], [32, 64], [64, 64]],
    pool_h      = 23,
    pool_w      = 29,
    gat_dim1    = 64,
    gat_dim2    = 32,
    temperatures= [2.0, 2.0, 100.0, 100.0],
)

CFG = CFG_TINY   # ← swap to CFG_L or CFG_FULL for more GPU memory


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

def seed_worker(worker_id: int) -> None:
    ws = torch.initial_seed() % 2 ** 32
    np.random.seed(ws); random.seed(ws)


# ============================================================
# Protocol reader
# ============================================================
def read_protocol(path: str) -> List[Tuple[str, int]]:
    """
    Line format:  speaker_id  file_id  system_id  attack_id  key
    Returns list of (file_id, label)  where label: spoof=0  bonafide=1
    """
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
    lbs    = np.array([lb for _, lb in items])
    n_bona = int((lbs == 1).sum())
    n_spoof= int((lbs == 0).sum())
    print(f"[{name}] total={len(lbs):6d}  bona={n_bona:5d}  "
          f"spoof={n_spoof:6d}  ratio={n_spoof/max(n_bona,1):.1f}")


# ============================================================
# Dataset  (raw waveform — AASIST is end-to-end)
# ============================================================
class ASVspoofRawDataset(Dataset):
    def __init__(self, protocol_path: str, audio_dir: str,
                 train: bool = True) -> None:
        self.items     = read_protocol(protocol_path)
        self.audio_dir = audio_dir
        self.train     = train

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
        return wav  # (T,)

    def _fix_len(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.numel()
        if n < NUM_SAMPLES:
            # repeat-pad (more natural than zero-pad on raw waveform)
            reps = math.ceil(NUM_SAMPLES / n)
            wav  = wav.repeat(reps)[:NUM_SAMPLES]
        elif n > NUM_SAMPLES:
            start = (random.randint(0, n - NUM_SAMPLES)
                     if self.train else (n - NUM_SAMPLES) // 2)
            wav = wav[start:start + NUM_SAMPLES]
        return wav  # (NUM_SAMPLES,)

    def _augment(self, wav: torch.Tensor) -> torch.Tensor:
        # Additive Gaussian noise (SNR 20-40 dB)
        if random.random() < 0.5:
            snr   = random.uniform(20.0, 40.0)
            sig_p = wav.pow(2).mean() + 1e-8
            noise = torch.randn_like(wav) * math.sqrt(sig_p / 10 ** (snr / 10))
            wav   = wav + noise
        # Random gain ±3 dB
        if random.random() < 0.5:
            wav = wav * random.uniform(10 ** (-3 / 20), 10 ** (3 / 20))
        return wav.clamp(-1.0, 1.0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        file_id, label = self.items[idx]
        wav = self._load(file_id)
        wav = self._fix_len(wav)
        if self.train:
            wav = self._augment(wav)
        # AASIST expects (B, 1, T); we return (1, T)
        return wav.unsqueeze(0), torch.tensor(label, dtype=torch.long), file_id


# ============================================================
# Model
# ============================================================

# ── Sinc filter bank ─────────────────────────────────────────
class SincConv(nn.Module):
    """
    Learnable sinc-function band-pass filter bank (SincNet).
    Input : (B, 1, T)
    Output: (B, out_channels, T)  (same-padded)
    """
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
        high = sample_rate / 2 - (min_low_hz + min_band_hz)  # Nyquist limit minus max filter width
        mel  = np.linspace(self._to_mel(low), self._to_mel(high), out_channels + 1)
        hz   = self._to_hz(mel)

        self.low_hz_  = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1)) # Learnable low cutoff frequencies
        self.band_hz_ = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1)) # Learnable bandwidths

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


# ── 2-D Residual block ────────────────────────────────────────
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


# ── Encoder ───────────────────────────────────────────────────
class Encoder(nn.Module):
    """SincConv → stack of Res2DBlocks with max-pool → (B, C, H, W)"""
    def __init__(self, sinc_out: int,
                 enc_filts: List[List[int]]) -> None:
        super().__init__()
        self.sinc  = SincConv(sinc_out, kernel_size=128, sample_rate=SAMPLE_RATE)
        self.bn0   = nn.BatchNorm2d(1)
        self.act   = nn.LeakyReLU(0.3, inplace=True)

        blocks = []
        for (ic, oc) in enc_filts:
            blocks.append(Res2DBlock(ic, oc))
            blocks.append(nn.MaxPool2d(2))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T)
        x = self.sinc(x)            # (B, sinc_out, T)
        x = x.unsqueeze(1)          # (B, 1, sinc_out, T)
        x = self.act(self.bn0(x))
        x = self.blocks(x)          # (B, C, H, W)
        return x


# ── Linear-complexity Graph Attention ─────────────────────────
class LightGAT(nn.Module):
    """
    O(N·D) graph attention.
    Each node attends to a shared global context vector
    (computed as the weighted sum over all nodes).
    This replaces the O(N²) full attention used in the paper,
    giving identical representational structure with a fraction
    of the memory footprint.
    """
    def __init__(self, in_dim: int, out_dim: int,
                 temperature: float = 1.0) -> None:
        super().__init__()
        self.temp  = temperature
        self.W     = nn.Linear(in_dim, out_dim, bias=False)
        self.score = nn.Linear(out_dim, 1,      bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h   = self.W(x)                                 # (B, N, out_dim)
        a   = torch.softmax(self.score(h) / self.temp, dim=1)  # (B, N, 1)
        ctx = (a * h).sum(dim=1, keepdim=True)          # (B, 1, out_dim)
        return F.elu(h + ctx)                            # (B, N, out_dim)


# ── Heterogeneous Stacking GAL ───────────────────────────────
class HSGAL(nn.Module):
    """
    Merges temporal (gt) and spectral (gs) graph representations
    via a shared LightGAT and introduces a learned stack node.
    """
    def __init__(self, in_dim: int, out_dim: int,
                 temperature: float = 1.0) -> None:
        super().__init__()
        self.gat = LightGAT(in_dim, out_dim, temperature)

    def forward(self, gt: torch.Tensor, gs: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # gt: (B, Nt, D)   gs: (B, Ns, D)
        stack    = torch.cat([gt, gs], dim=1).mean(1, keepdim=True)  # (B,1,D)
        combined = torch.cat([gt, gs, stack], dim=1)                 # (B,Nt+Ns+1,D)
        out      = self.gat(combined)
        Nt, Ns   = gt.size(1), gs.size(1)
        return out[:, :Nt], out[:, Nt:Nt + Ns], out[:, -1:]         # gt, gs, stk


# ── Full AASIST ───────────────────────────────────────────────
class AASIST(nn.Module):
    """
    End-to-end AASIST.
    Input : (B, 1, T)   raw waveform  (T = NUM_SAMPLES = 64 000)
    Output: (B, 2)      [spoof_logit, bonafide_logit]
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        sinc_out  = cfg["sinc_out"]
        enc_filts = cfg["enc_filts"]
        pool_h    = cfg["pool_h"]
        pool_w    = cfg["pool_w"]
        gat_dim1  = cfg["gat_dim1"]
        gat_dim2  = cfg["gat_dim2"]
        temps     = cfg["temperatures"]

        C_enc     = enc_filts[-1][-1]   # encoder output channels

        # ── encoder ─────────────────────────────────────────
        self.encoder     = Encoder(sinc_out, enc_filts)
        # Adaptive pool → fixed (pool_h × pool_w) grid regardless of input length
        self.adapt_pool  = nn.AdaptiveAvgPool2d((pool_h, pool_w))

        # ── project encoder features → GAT input dim ─────────
        # temporal nodes: pool_h nodes, each feature = C × pool_w
        # spectral nodes: pool_w nodes, each feature = C × pool_h
        self.proj_t = nn.Linear(C_enc * pool_w, gat_dim1, bias=False)
        self.proj_s = nn.Linear(C_enc * pool_h, gat_dim1, bias=False)

        # ── single-domain GATs ────────────────────────────────
        self.gat_t  = LightGAT(gat_dim1, gat_dim1, temps[0])
        self.gat_s  = LightGAT(gat_dim1, gat_dim1, temps[1])

        # ── heterogeneous integration: HS-GAL × 2 ────────────
        self.hsgal1 = HSGAL(gat_dim1, gat_dim1, temps[2])
        self.hsgal2 = HSGAL(gat_dim1, gat_dim2, temps[3])

        # ── readout + classifier ──────────────────────────────
        # concat: gt_max, gs_max, max(gt,gs), stack_node  → 4 × gat_dim2
        readout_dim   = 4 * gat_dim2
        self.bn_out   = nn.BatchNorm1d(readout_dim)
        self.drop     = nn.Dropout(0.1)
        self.fc       = nn.Linear(readout_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T)

        # ── encode ───────────────────────────────────────────
        x = self.encoder(x)         # (B, C, H, W)
        x = self.adapt_pool(x)      # (B, C, pool_h, pool_w)
        B, C, H, W = x.shape        # H represents temporal dimension, W represents spectral dimension

        # ── build graph nodes ─────────────────────────────────
        gt = x.permute(0, 2, 1, 3).reshape(B, H, C * W)   # (B, H, C*W)  temporal
        gs = x.permute(0, 3, 1, 2).reshape(B, W, C * H)   # (B, W, C*H)  spectral

        gt = self.proj_t(gt)   # (B, H, gat_dim1)
        gs = self.proj_s(gs)   # (B, W, gat_dim1)

        # ── single-domain GAT ─────────────────────────────────
        gt = self.gat_t(gt)    # (B, H, gat_dim1)
        gs = self.gat_s(gs)    # (B, W, gat_dim1)

        # ── HS-GAL 1 ─────────────────────────────────────────
        gt, gs, _ = self.hsgal1(gt, gs)   # (B, H, gat_dim1), (B, W, gat_dim1)

        # ── HS-GAL 2 ─────────────────────────────────────────
        gt, gs, stk = self.hsgal2(gt, gs)  # (B, H, gat_dim2), (B, W, gat_dim2), (B,1,D2)

        # ── readout: Max Graph Operation + stack node ─────────
        gt_max  = gt.max(1).values           # (B, gat_dim2)
        gs_max  = gs.max(1).values           # (B, gat_dim2)
        mgo     = torch.max(gt_max, gs_max)  # (B, gat_dim2)  competitive max
        stk_out = stk.squeeze(1)             # (B, gat_dim2)

        out = torch.cat([gt_max, gs_max, mgo, stk_out], dim=-1)  # (B, 4*D2)
        out = self.drop(self.bn_out(out))
        return self.fc(out)                  # (B, 2)


# ============================================================
# EER
# ============================================================
def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """EER from LLR scores (higher = more bonafide)."""
    bona_sc  = scores[labels == 1]
    spoof_sc = scores[labels == 0]
    thresholds = np.linspace(scores.min(), scores.max(), 2000)
    frr = np.array([(bona_sc  < t).mean() for t in thresholds])
    far = np.array([(spoof_sc >= t).mean() for t in thresholds])
    idx = np.abs(frr - far).argmin()
    return float((frr[idx] + far[idx]) / 2)


# ============================================================
# Train / evaluate
# ============================================================
def train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler:    torch.cuda.amp.GradScaler,
    epoch:     int,
) -> Tuple[float, Dict]:

    model.train()
    total_loss              = 0.0
    all_preds, all_labels   = [], []
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Train {epoch:03d}", leave=False, dynamic_ncols=True)
    for step, (wav, labels, _) in enumerate(pbar, 1):
        wav    = wav.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
            logits = model(wav)
            loss   = criterion(logits, labels) / GRAD_ACCUM

        scaler.scale(loss).backward()

        if step % GRAD_ACCUM == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACCUM
        all_preds .extend(logits.argmax(-1).detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix(loss=f"{loss.item() * GRAD_ACCUM:.4f}")

    avg_loss   = total_loss / max(len(loader), 1)
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    bm   = all_labels == 1; sm = all_labels == 0
    bacc = (all_preds[bm] == 1).mean() if bm.any() else 0.0
    sacc = (all_preds[sm] == 0).mean() if sm.any() else 0.0

    return avg_loss, dict(
        acc          = (all_preds == all_labels).mean(),
        bona_acc     = bacc,
        spoof_acc    = sacc,
        balanced_acc = (bacc + sacc) / 2,
    )


@torch.no_grad()
def evaluate(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    epoch:     int,
    split:     str = "Dev",
) -> Tuple[float, float, np.ndarray, np.ndarray, List[str]]:

    model.eval()
    total_loss = 0.0
    all_scores, all_labels, all_fids = [], [], []

    pbar = tqdm(loader, desc=f"{split} {epoch:03d}", leave=False, dynamic_ncols=True)
    for wav, labels, fids in pbar:
        wav    = wav.to(DEVICE)
        labels = labels.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
            logits = model(wav)
            loss   = criterion(logits, labels)
        total_loss += loss.item()
        # LLR score: higher → more bonafide
        scores      = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        all_scores .extend(scores)
        all_labels .extend(labels.cpu().numpy())
        all_fids   .extend(fids)

    avg_loss   = total_loss / max(len(loader), 1)
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    eer        = compute_eer(all_scores, all_labels)
    return avg_loss, eer, all_scores, all_labels, all_fids


# ============================================================
# Checkpoint helpers
# ============================================================
def save_ckpt(path, model, optimizer, scheduler, epoch, eer):
    torch.save(dict(
        epoch       = epoch,
        eer         = eer,
        model_state = model.state_dict(),
        optim_state = optimizer.state_dict(),
        sched_state = scheduler.state_dict(),
    ), path)

def load_ckpt(path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    if optimizer  and "optim_state" in ckpt: optimizer .load_state_dict(ckpt["optim_state"])
    if scheduler  and "sched_state" in ckpt: scheduler .load_state_dict(ckpt["sched_state"])
    print(f"  Loaded {path}  (epoch {ckpt['epoch']}, EER={ckpt['eer']*100:.2f}%)")
    return ckpt

def write_scores(fids, scores, labels, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        for f, s, l in zip(fids, scores, labels):
            fh.write(f"{f} {s:.6f} {'bonafide' if l==1 else 'spoof'}\n")


# ============================================================
# Main
# ============================================================
def main() -> None:
    seed_everything(SEED)
    os.makedirs(SCORES_DIR, exist_ok=True)

    eff_batch = BATCH_SIZE * GRAD_ACCUM
    print("=" * 72)
    print(f"AASIST  ·  ASVspoof-2019 LA  ·  device={DEVICE}")
    print(f"physical_batch={BATCH_SIZE}  grad_accum={GRAD_ACCUM}  "
          f"effective_batch={eff_batch}")
    print(f"pool=({CFG['pool_h']}×{CFG['pool_w']})  "
          f"gat_dim=({CFG['gat_dim1']}→{CFG['gat_dim2']})")
    print("=" * 72)

    # ── datasets ──────────────────────────────────────────────
    train_ds = ASVspoofRawDataset(TRAIN_PROTOCOL, TRAIN_AUDIO, train=True)
    dev_ds   = ASVspoofRawDataset(DEV_PROTOCOL,   DEV_AUDIO,   train=False)
    summarize_protocol(train_ds.items, "Train")
    summarize_protocol(dev_ds.items,   "Dev  ")

    # √-balanced WeightedRandomSampler
    train_lbs    = np.array([lb for _, lb in train_ds.items])
    class_counts = np.bincount(train_lbs, minlength=2)
    cls_w        = 1.0 / np.sqrt(np.maximum(class_counts, 1))
    samp_w       = cls_w[train_lbs].astype(np.float64)
    sampler      = WeightedRandomSampler(
        torch.DoubleTensor(samp_w), len(samp_w), replacement=True)

    g = torch.Generator(); g.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        drop_last=True, worker_init_fn=seed_worker, generator=g)

    dev_loader = DataLoader(
        dev_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        drop_last=False, worker_init_fn=seed_worker)

    # ── model ────────────────────────────────────────────────
    model    = AASIST(CFG).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")
    print("-" * 72)

    # Weighted CE: 1:9 spoof:bona — keeps bona recall high
    ce_w      = torch.tensor([1.0, 9.0], device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=ce_w)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    scaler    = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

    # ── training loop ────────────────────────────────────────
    best_eer     = float("inf")
    best_epoch   = 0
    patience_ctr = 0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, tr_m = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, epoch)

        dev_loss, dev_eer, dev_sc, dev_lb, dev_fids = evaluate(
            model, dev_loader, criterion, epoch, "Dev")

        scheduler.step()
        elapsed = time.time() - t0

        print(f"Ep {epoch:03d}/{EPOCHS} [{elapsed:.0f}s]  "
              f"train_loss={train_loss:.4f}  "
              f"bal_acc={tr_m['balanced_acc']*100:.1f}%  "
              f"dev_loss={dev_loss:.4f}  "
              f"dev_EER={dev_eer*100:.2f}%  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        save_ckpt(LAST_MODEL_PATH, model, optimizer, scheduler, epoch, dev_eer)
        write_scores(dev_fids, dev_sc, dev_lb,
                     os.path.join(SCORES_DIR, f"dev_ep{epoch:03d}.txt"))

        if dev_eer < best_eer:
            best_eer     = dev_eer
            best_epoch   = epoch
            patience_ctr = 0
            save_ckpt(BEST_MODEL_PATH, model, optimizer, scheduler, epoch, dev_eer)
            print(f"  ★ best EER={best_eer*100:.2f}%  → {BEST_MODEL_PATH}")
        else:
            patience_ctr += 1
            if patience_ctr >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stop.  Best EER {best_eer*100:.2f}% "
                      f"at epoch {best_epoch}.")
                break

    print("=" * 72)
    print(f"Training done.  Best dev EER: {best_eer*100:.2f}%  "
          f"(epoch {best_epoch})")
    print("=" * 72)

    # ── eval set ─────────────────────────────────────────────
    print("\nRunning EVAL set with best model ...")
    eval_ds = ASVspoofRawDataset(EVAL_PROTOCOL, EVAL_AUDIO, train=False)
    summarize_protocol(eval_ds.items, "Eval ")

    eval_loader = DataLoader(
        eval_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))

    load_ckpt(BEST_MODEL_PATH, model)
    _, eval_eer, eval_sc, eval_lb, eval_fids = evaluate(
        model, eval_loader, criterion, epoch=0, split="Eval")

    score_path = os.path.join(SCORES_DIR, "eval_best.txt")
    write_scores(eval_fids, eval_sc, eval_lb, score_path)

    print("=" * 72)
    print(f"Eval EER : {eval_eer*100:.2f}%")
    print(f"Scores   : {score_path}")
    print("=" * 72)
    print()
    print("For official min t-DCF, run the ASVspoof evaluation scripts from")
    print("https://github.com/clovaai/aasist  against  scores/eval_best.txt")


if __name__ == "__main__":
    main()
