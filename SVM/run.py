import os
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F

import torchaudio

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib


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

# --- NEW: eval split ---
EVAL_PROTOCOL = os.path.join(
    DATA_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.eval.trl.txt"
)

TRAIN_AUDIO = os.path.join(DATA_PATH, "ASVspoof2019_LA_train", "flac")
DEV_AUDIO   = os.path.join(DATA_PATH, "ASVspoof2019_LA_dev",   "flac")

# --- NEW: eval audio directory ---
EVAL_AUDIO  = os.path.join(DATA_PATH, "ASVspoof2019_LA_eval",  "flac")


# ============================================================
# Config  (audio / feature params unchanged from cnn_train.py)
# ============================================================
SEED        = 42
NUM_WORKERS = 0          # kept for reference; SVM uses sequential loading

SAMPLE_RATE  = 16000
SECONDS      = 4.0
NUM_SAMPLES  = int(SAMPLE_RATE * SECONDS)

N_MELS      = 80
N_FFT       = 1024
WIN_LENGTH  = 400
HOP_LENGTH  = 160
FMIN        = 20
FMAX        = 7600

# ============================================================
# SVM architecture config
# ============================================================
SVM_KERNEL   = "rbf"     # "rbf" | "linear" | "poly" | "sigmoid"
SVM_C        = 1.0       # Regularisation strength (lower = stronger)
SVM_GAMMA    = "scale"   # "scale" | "auto" | float
SVM_CLASS_WEIGHT = "balanced"   # handles spoof/bonafide imbalance

BEST_MODEL_PATH = "best_asvspoof2019_la_svm.joblib"


# ============================================================
# Reproducibility
# ============================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# Protocol parser  (identical to cnn_train.py)
#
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
# Audio loading + MelSpectrogram feature extraction
# (identical preprocessing pipeline to cnn_train.py)
# ============================================================
# Build transforms once (stateless, reusable)
_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate  = SAMPLE_RATE,
    n_fft        = N_FFT,
    win_length   = WIN_LENGTH,
    hop_length   = HOP_LENGTH,
    f_min        = FMIN,
    f_max        = FMAX,
    n_mels       = N_MELS,
    power        = 2.0,
    normalized   = False
)

_db_transform = torchaudio.transforms.AmplitudeToDB(
    stype  = "power",
    top_db = 80
)


def load_audio(file_id, audio_dir, train=False):
    """Load, resample, normalise and fixed-length crop — identical to Dataset."""
    audio_path = os.path.join(audio_dir, file_id + ".flac")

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

    # Peak normalisation
    wav = wav / (wav.abs().max() + 1e-8)

    # Fixed-length crop / pad
    if wav.numel() < NUM_SAMPLES:
        pad_len = NUM_SAMPLES - wav.numel()
        wav = F.pad(wav, (0, pad_len))
    else:
        if train:
            max_start = wav.numel() - NUM_SAMPLES
            start = random.randint(0, max_start) if max_start > 0 else 0
        else:
            start = max((wav.numel() - NUM_SAMPLES) // 2, 0)

        wav = wav[start:start + NUM_SAMPLES]

    return wav


def extract_features(file_id, audio_dir, train=False):
    """
    Identical mel-spectrogram pipeline as cnn_train.py, then
    collapse the 2-D map to a 1-D feature vector for the SVM.

    Returns a flat numpy array of shape (N_MELS,) using
    per-utterance statistics: mean and std across time
    -> final dim = N_MELS * 2 = 160 features.
    """
    wav    = load_audio(file_id, audio_dir, train=train)
    mel    = _mel_transform(wav)               # (n_mels, T)
    mel_db = _db_transform(mel)                # (n_mels, T)

    # Per-utterance normalisation (identical to cnn_train.py)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

    # Aggregate over time axis -> fixed-size feature vector
    feat_mean = mel_db.mean(dim=1)             # (n_mels,)
    feat_std  = mel_db.std(dim=1)              # (n_mels,)
    feat      = torch.cat([feat_mean, feat_std], dim=0)   # (n_mels * 2,)

    return feat.numpy()


# ============================================================
# Bulk feature extraction
# ============================================================
def extract_all_features(items, audio_dir, train=False, desc="Extracting"):
    X, y = [], []

    for file_id, label in tqdm(items, desc=desc, dynamic_ncols=True):
        feat = extract_features(file_id, audio_dir, train=train)
        X.append(feat)
        y.append(label)

    return np.stack(X, axis=0), np.asarray(y, dtype=np.int32)


# ============================================================
# Metrics  (identical to cnn_train.py — not modified)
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

    bona_scores  = scores[labels == 1]
    spoof_scores = scores[labels == 0]

    if len(bona_scores) == 0 or len(spoof_scores) == 0:
        return float("nan")

    thresholds = np.sort(np.unique(scores))

    fars = []
    frrs = []

    for threshold in thresholds:
        # False acceptance rate: spoof samples accepted as bonafide
        far = np.mean(spoof_scores >= threshold)

        # False rejection rate: bonafide samples rejected as spoof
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
    Finds threshold that minimises balanced error.

    labels:
        1 = bonafide
        0 = spoof

    scores:
        higher means more bonafide
    """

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
        self.total_correct = 0
        self.total_count   = 0

        self.spoof_correct = 0
        self.spoof_count   = 0

        self.bona_correct  = 0
        self.bona_count    = 0

    def update(self, preds, labels):
        """preds and labels are numpy int arrays."""
        correct = preds == labels

        self.total_correct += correct.sum()
        self.total_count   += labels.size

        spoof_mask = labels == 0
        bona_mask  = labels == 1

        self.spoof_correct += correct[spoof_mask].sum()
        self.spoof_count   += spoof_mask.sum()

        self.bona_correct  += correct[bona_mask].sum()
        self.bona_count    += bona_mask.sum()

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
# SVM  (replaces CNN architecture only)
# ============================================================
def build_svm():
    """
    Pipeline:
        1. StandardScaler  — zero-mean / unit-variance per feature
        2. SVC             — RBF kernel by default; probability=True
                             enables decision_function scores for EER.

    class_weight="balanced" mirrors the sqrt-weighted sampler used
    in the CNN baseline by up-weighting the minority class.
    """
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(
            kernel       = SVM_KERNEL,
            C            = SVM_C,
            gamma        = SVM_GAMMA,
            class_weight = SVM_CLASS_WEIGHT,
            probability  = True,   # enables predict_proba for EER scoring
            random_state = SEED,
            verbose      = True
        ))
    ])
    return svm


# ============================================================
# Evaluation  (mirrors evaluate() from cnn_train.py)
# ============================================================
def evaluate_svm(svm, X, y, split_name="Dev"):
    """
    Runs inference, computes raw metrics, EER, and threshold-tuned metrics.
    Returns raw_metrics, eer, threshold_metrics — same structure as CNN.
    """
    preds  = svm.predict(X)                       # hard labels
    proba  = svm.predict_proba(X)                 # shape (N, 2)
    scores = proba[:, 1]                          # bonafide probability as score

    tracker = MetricTracker()
    tracker.update(preds, y)
    raw_metrics = tracker.as_dict()

    eer = compute_eer(labels=y.tolist(), scores=scores.tolist())

    threshold_metrics = find_best_threshold_for_balanced_error(
        labels=y.tolist(),
        scores=scores.tolist()
    )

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

    return raw_metrics, eer, threshold_metrics


# ============================================================
# Main
# ============================================================
def main():
    seed_everything(SEED)

    print("=" * 80)
    print("ASVspoof2019 LA  —  SVM Baseline Training")
    print("=" * 80)
    print(f"Kernel:         {SVM_KERNEL}")
    print(f"C:              {SVM_C}")
    print(f"Gamma:          {SVM_GAMMA}")
    print(f"Class weight:   {SVM_CLASS_WEIGHT}")
    print(f"Feature dim:    {N_MELS * 2}  (mean + std over time, {N_MELS} mel bins)")
    print(f"Train protocol: {TRAIN_PROTOCOL}")
    print(f"Dev protocol:   {DEV_PROTOCOL}")
    print(f"Eval protocol:  {EVAL_PROTOCOL}")
    print(f"Train audio:    {TRAIN_AUDIO}")
    print(f"Dev audio:      {DEV_AUDIO}")
    print(f"Eval audio:     {EVAL_AUDIO}")
    print("=" * 80)

    # ----------------------------------------------------------
    # Parse protocols
    # ----------------------------------------------------------
    train_items = read_protocol(TRAIN_PROTOCOL)
    dev_items   = read_protocol(DEV_PROTOCOL)
    eval_items  = read_protocol(EVAL_PROTOCOL)  # NEW

    summarize_items(train_items, "Train")
    summarize_items(dev_items,   "Dev")
    summarize_items(eval_items,  "Eval")  # NEW

    # ----------------------------------------------------------
    # Feature extraction  (same audio pipeline as CNN)
    # ----------------------------------------------------------
    print("Extracting train features …")
    X_train, y_train = extract_all_features(
        train_items, TRAIN_AUDIO, train=False, desc="Train features"
    )

    print("Extracting dev features …")
    X_dev, y_dev = extract_all_features(
        dev_items, DEV_AUDIO, train=False, desc="Dev features"
    )

    # NEW: extract eval features
    print("Extracting eval features …")
    X_eval, y_eval = extract_all_features(
        eval_items, EVAL_AUDIO, train=False, desc="Eval features"
    )

    print(f"X_train shape: {X_train.shape}")
    print(f"X_dev   shape: {X_dev.shape}")
    print(f"X_eval  shape: {X_eval.shape}")  # NEW
    print("-" * 80)

    # ----------------------------------------------------------
    # Train SVM
    # ----------------------------------------------------------
    print("Training SVM …")
    svm = build_svm()
    svm.fit(X_train, y_train)
    print("SVM training complete.")
    print("-" * 80)

    # ----------------------------------------------------------
    # Evaluate on train split
    # ----------------------------------------------------------
    train_raw, train_eer, train_threshold = evaluate_svm(
        svm, X_train, y_train, split_name="Train"
    )

    # ----------------------------------------------------------
    # Evaluate on dev split
    # ----------------------------------------------------------
    dev_raw, dev_eer, dev_threshold = evaluate_svm(
        svm, X_dev, y_dev, split_name="Dev"
    )

    # ----------------------------------------------------------
    # NEW: Evaluate on eval split
    # ----------------------------------------------------------
    eval_raw, eval_eer, eval_threshold = evaluate_svm(
        svm, X_eval, y_eval, split_name="Eval"
    )

    # ----------------------------------------------------------
    # Train / dev / eval gap summary
    # ----------------------------------------------------------
    train_dev_gap   = dev_raw["balanced_err"]       - train_raw["balanced_err"]
    tuned_gap       = dev_threshold["balanced_error"] - train_threshold["balanced_error"]
    dev_eval_gap    = eval_raw["balanced_err"]      - dev_raw["balanced_err"]  # NEW

    print("=" * 80)
    print("Final Summary")
    print("=" * 80)
    print(f"Train EER:                   {train_eer                          * 100:.2f}%")
    print(f"Train balanced err:          {train_raw['balanced_err']          * 100:.2f}%")
    print()
    print(f"Dev EER:                     {dev_eer                            * 100:.2f}%")
    print(f"Dev balanced err (raw):      {dev_raw['balanced_err']            * 100:.2f}%")
    print(f"Dev balanced err (tuned):    {dev_threshold['balanced_error']    * 100:.2f}%")
    print(f"Dev tuned threshold:         {dev_threshold['threshold']:.6f}")
    print()
    # NEW eval block
    print(f"Eval EER:                    {eval_eer                           * 100:.2f}%")
    print(f"Eval balanced err (raw):     {eval_raw['balanced_err']           * 100:.2f}%")
    print(f"Eval balanced err (tuned):   {eval_threshold['balanced_error']   * 100:.2f}%")
    print(f"Eval tuned threshold:        {eval_threshold['threshold']:.6f}")
    print()
    print(f"Raw balanced train/dev gap:  {train_dev_gap  * 100:.2f}%")
    print(f"Tuned balanced train/dev gap:{tuned_gap       * 100:.2f}%")
    print(f"Raw balanced dev/eval gap:   {dev_eval_gap   * 100:.2f}%")  # NEW
    print("=" * 80)

    # ----------------------------------------------------------
    # Save model
    # ----------------------------------------------------------
    joblib.dump(svm, BEST_MODEL_PATH)
    print(f"Model saved to: {BEST_MODEL_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()