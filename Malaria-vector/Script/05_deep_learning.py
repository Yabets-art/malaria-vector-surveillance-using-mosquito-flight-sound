"""
05_deep_learning.py
Custom CNN for BioDCASE 2026 cross-domain mosquito genus classification.

Primary task: Aedes vs Anopheles vs Culex (3-class).
Secondary task: Anopheles vs non-Anopheles, evaluated by deriving P(Anopheles)
from the primary model's softmax probabilities. This avoids training a
redundant second classifier and guarantees a consistent shared representation.

Important:
- Uses the official Training / Validation / Test partitions.
- Never uses Test for model selection or early stopping.
- Reads original WAV files without modifying them.
- Resamples to 8 kHz and pads/crops to 0.625 seconds (5,000 samples),
  matching the classical-ML experiment for a fair model comparison.
- Domain/species labels are used only for post-hoc evaluation, not as inputs.

Expected project structure:
Pro2/
  Development_data/Development_data/
    raw_audio/
    metadata/
      Training_ids.txt
      Validation_ids.txt
      Test_ids.txt
  Malaria-vector/
    Script/05_deep_learning.py
    result/
    data/

The script automatically searches the project for Script 03's audio_manifest.csv.
That manifest must contain an audio filename/path and species label (or genus).
If the manifest only contains numeric species IDs, add their verified mapping to
SPECIES_ID_TO_NAME below. Do not guess the mapping.
"""

from __future__ import annotations

import os
import re
import json
import time
import math
import random
import logging
import platform
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from scipy import stats

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

SEED = 42
SAMPLE_RATE = 8000
CLIP_SECONDS = 0.625
TARGET_LENGTH = int(SAMPLE_RATE * CLIP_SECONDS)  # 5,000 samples

N_MELS = 64
N_FFT = 256
HOP_LENGTH = 80
F_MIN = 50.0
F_MAX = 3900.0

BATCH_SIZE = 128
EPOCHS = 25
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 6
NUM_WORKERS = 0  # Reliable default for Windows; increase only after testing.

# Set to True only if CUDA is available and stable.
USE_AMP = True

# If the manifest contains numeric species IDs only, populate this mapping
# from the dataset's official metadata or your verified Script 04 mapping.
# Example structure only (do not copy unverified numeric IDs):
# SPECIES_ID_TO_NAME = {"<id>": "Aedes aegypti", ...}
SPECIES_ID_TO_NAME: Dict[str, str] = {}

CLASS_NAMES = ["Aedes", "Anopheles", "Culex"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent                  # Malaria-vector
PRO2_DIR = PROJECT_DIR.parent                    # Pro2
RESULT_DIR = PROJECT_DIR / "result" / "deep_learning"
MODEL_DIR = RESULT_DIR / "models"
PREDICTION_DIR = RESULT_DIR / "predictions"
FIGURE_DIR = RESULT_DIR / "figures"
LOG_DIR = RESULT_DIR / "logs"

for directory in [RESULT_DIR, MODEL_DIR, PREDICTION_DIR, FIGURE_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "05_deep_learning.log"


# =============================================================================
# 2. LOGGING AND REPRODUCIBILITY
# =============================================================================

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
            logging.StreamHandler()
        ],
        force=True
    )


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 3. FIND DATASET AND MANIFEST
# =============================================================================

def find_dataset_root() -> Path:
    candidates = [
        PRO2_DIR / "Development_data" / "Development_data",
        PRO2_DIR / "Development_data",
    ]
    for candidate in candidates:
        if (candidate / "raw_audio").is_dir() and (candidate / "metadata").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate Development_data/Development_data containing "
        "'raw_audio' and 'metadata'. Check the project directory structure."
    )


def find_manifest(dataset_root: Path) -> Path:
    candidates = [
        PROJECT_DIR / "result" / "audio_preprocessing" / "audio_manifest.csv",
        PROJECT_DIR / "result" / "audio_preprocessing" / "tables" / "audio_manifest.csv",
        PROJECT_DIR / "data" / "processed" / "audio_manifest.csv",
        PROJECT_DIR / "data" / "audio_manifest.csv",
        PRO2_DIR / "audio_manifest.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path

    # Search within the project, but avoid traversing the raw audio tree.
    for path in PROJECT_DIR.rglob("audio_manifest.csv"):
        if "raw_audio" not in str(path).lower():
            return path

    raise FileNotFoundError(
        "Script 03's audio_manifest.csv was not found. Place it under "
        "Malaria-vector/result/audio_preprocessing/ or Malaria-vector/data/."
    )


def find_column(df: pd.DataFrame, choices: List[str]) -> Optional[str]:
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for choice in choices:
        if choice.lower() in lookup:
            return lookup[choice.lower()]
    return None


def normalize_genus(value) -> Optional[str]:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"aedes", "ae"} or text.startswith("aedes ") or text.startswith("ae."):
        return "Aedes"
    if text in {"anopheles", "an"} or text.startswith("anopheles ") or text.startswith("an."):
        return "Anopheles"
    if text in {"culex", "cx"} or text.startswith("culex ") or text.startswith("cx."):
        return "Culex"
    return None


def species_to_genus(value) -> Optional[str]:
    return normalize_genus(value)


def read_id_file(path: Path) -> set:
    if not path.is_file():
        raise FileNotFoundError(f"Required official split file missing: {path}")
    values = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            item = line.strip().split()[0] if line.strip() else ""
            if item:
                values.add(Path(item).stem)
    return values


def load_dataset_manifest(dataset_root: Path) -> pd.DataFrame:
    manifest_path = find_manifest(dataset_root)
    logging.info("Reading manifest: %s", manifest_path)
    df = pd.read_csv(manifest_path, low_memory=False)

    file_col = find_column(df, [
        "filename", "file_name", "audio_filename", "wav_file",
        "audio_path", "filepath", "file_path", "path"
    ])
    species_col = find_column(df, [
        "species", "species_name", "mosquito_species", "label"
    ])
    genus_col = find_column(df, ["genus", "genus_label"])
    species_id_col = find_column(df, ["species_id", "speciesid", "species_code"])
    domain_col = find_column(df, ["domain", "domain_id", "domainid"])
    split_col = find_column(df, ["split", "partition", "set"])

    if file_col is None:
        raise ValueError(
            f"No filename/path column recognized in {manifest_path}. "
            f"Columns found: {list(df.columns)}"
        )

    df["filename_key"] = df[file_col].astype(str).map(lambda x: Path(x).name)
    df["file_stem"] = df["filename_key"].map(lambda x: Path(x).stem)

    # Resolve species names where possible.
    if species_col is not None:
        df["species_name_resolved"] = df[species_col].astype(str)
    elif species_id_col is not None and SPECIES_ID_TO_NAME:
        df["species_name_resolved"] = df[species_id_col].astype(str).map(SPECIES_ID_TO_NAME)
    else:
        df["species_name_resolved"] = None

    if genus_col is not None:
        df["genus_resolved"] = df[genus_col].map(normalize_genus)
    else:
        df["genus_resolved"] = df["species_name_resolved"].map(species_to_genus)

    # Some manifests may encode species in the filename; numeric IDs still
    # require an explicit verified mapping, so no numeric inference is made.
    if df["genus_resolved"].isna().any():
        unresolved = int(df["genus_resolved"].isna().sum())
        raise ValueError(
            f"{unresolved:,} manifest rows have no recognized genus. "
            "Check the species/genus columns. If only numeric species IDs are "
            "available, populate SPECIES_ID_TO_NAME using verified official "
            "metadata. Do not infer the IDs."
        )

    if domain_col is not None:
        df["domain_eval"] = df[domain_col].astype(str)
    else:
        # Standard BioDCASE filenames contain _D_<domainID>_.
        df["domain_eval"] = df["file_stem"].str.extract(r"_D_([^_]+)_", expand=False)
        df["domain_eval"] = df["domain_eval"].fillna("Unknown")

    if split_col is not None:
        df["split_manifest"] = df[split_col].astype(str).str.lower()
    else:
        df["split_manifest"] = ""

    # Audio paths are resolved against raw_audio unless absolute and valid.
    raw_audio = dataset_root / "raw_audio"
    def resolve_audio_path(value: str) -> Path:
        p = Path(str(value))
        if p.is_absolute() and p.is_file():
            return p
        direct = raw_audio / p.name
        if direct.is_file():
            return direct
        return raw_audio / p

    df["audio_path_resolved"] = df[file_col].map(resolve_audio_path)
    df["exists"] = df["audio_path_resolved"].map(lambda p: p.is_file())
    missing = int((~df["exists"]).sum())
    if missing:
        logging.warning("%s manifest paths do not resolve to audio files.", f"{missing:,}")
    df = df[df["exists"]].copy()

    # Official split ID files are authoritative.
    metadata = dataset_root / "metadata"
    train_ids = read_id_file(metadata / "Training_ids.txt")
    val_ids = read_id_file(metadata / "Validation_ids.txt")
    test_ids = read_id_file(metadata / "Test_ids.txt")

    df["split"] = np.select(
        [
            df["file_stem"].isin(train_ids),
            df["file_stem"].isin(val_ids),
            df["file_stem"].isin(test_ids)
        ],
        ["Training", "Validation", "Test"],
        default="Unassigned"
    )
    df = df[df["split"].isin(["Training", "Validation", "Test"])].copy()

    # Guard against accidental overlap or omissions.
    split_counts = df["split"].value_counts().to_dict()
    logging.info("Resolved split counts: %s", split_counts)
    logging.info("Genus counts: %s", df["genus_resolved"].value_counts().to_dict())
    logging.info("Domain counts: %s", df["domain_eval"].value_counts().to_dict())

    if df["file_stem"].duplicated().any():
        duplicates = int(df["file_stem"].duplicated().sum())
        raise ValueError(f"Duplicate audio IDs in manifest after filtering: {duplicates}")

    missing_official = (len(train_ids) + len(val_ids) + len(test_ids)) - len(df)
    if missing_official:
        logging.warning(
            "Official split IDs not represented in usable manifest: %s. "
            "Check whether the manifest covers all audio files.",
            f"{missing_official:,}"
        )

    df["label"] = df["genus_resolved"].map(CLASS_TO_INDEX).astype(int)
    df.to_csv(RESULT_DIR / "cnn_dataset_manifest.csv", index=False)
    return df


# =============================================================================
# 4. AUDIO STANDARDIZATION
# =============================================================================

def standardize_waveform(audio: np.ndarray, source_sr: int) -> np.ndarray:
    """Mono, resample to 8 kHz, deterministic pad/crop to 5,000 samples."""
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 2:
        # soundfile returns (samples, channels)
        audio = audio.mean(axis=1)
    elif audio.ndim > 2:
        audio = audio.reshape(audio.shape[0], -1).mean(axis=1)

    if source_sr != SAMPLE_RATE:
        gcd = math.gcd(int(source_sr), SAMPLE_RATE)
        up = SAMPLE_RATE // gcd
        down = int(source_sr) // gcd
        audio = resample_poly(audio, up, down).astype(np.float32)

    if len(audio) > TARGET_LENGTH:
        start = (len(audio) - TARGET_LENGTH) // 2
        audio = audio[start:start + TARGET_LENGTH]
    elif len(audio) < TARGET_LENGTH:
        pad_total = TARGET_LENGTH - len(audio)
        left = pad_total // 2
        right = pad_total - left
        audio = np.pad(audio, (left, right), mode="constant")

    # Prevent invalid values while preserving relative amplitude.
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return audio.astype(np.float32)


class MosquitoAudioDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        audio_path = Path(row["audio_path_resolved"])
        try:
            audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            audio = standardize_waveform(audio, sr)
        except Exception as exc:
            raise RuntimeError(f"Audio read failed: {audio_path} | {exc}") from exc

        return (
            torch.from_numpy(audio),
            int(row["label"]),
            str(row["file_stem"]),
            str(row["domain_eval"]),
            str(row["species_name_resolved"])
        )


# =============================================================================
# 5. LOG-MEL TRANSFORM AND CNN
# =============================================================================

def make_mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int, f_min: float, f_max: float
) -> torch.Tensor:
    """Triangular mel filterbank, implemented with NumPy for portability."""
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)

    filters = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m:m + 3]
        left_slope = (fft_freqs - left) / max(center - left, 1e-12)
        right_slope = (right - fft_freqs) / max(right - center, 1e-12)
        filters[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))

    # Slaney-like area normalization.
    enorm = 2.0 / np.maximum(hz_points[2:n_mels + 2] - hz_points[:n_mels], 1e-12)
    filters *= enorm[:, None]
    return torch.tensor(filters, dtype=torch.float32)


class LogMelFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        window = torch.hann_window(N_FFT)
        mel_fb = make_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, F_MIN, F_MAX)
        self.register_buffer("window", window)
        self.register_buffer("mel_fb", mel_fb)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [batch, samples]
        spec = torch.stft(
            waveform,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True
        )
        power = spec.abs().pow(2)
        mel = torch.matmul(self.mel_fb.unsqueeze(0), power)
        log_mel = torch.log(mel.clamp_min(1e-10))

        # Per-recording normalization; no statistics are estimated from Test.
        mean = log_mel.mean(dim=(1, 2), keepdim=True)
        std = log_mel.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        log_mel = (log_mel - mean) / std
        return log_mel.unsqueeze(1)  # [batch, 1, mel, frames]


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class MosquitoCNN(nn.Module):
    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 192, pool=False),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(96, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =============================================================================
# 6. TRAINING AND EVALUATION UTILITIES
# =============================================================================

def make_loader(frame: pd.DataFrame, shuffle: bool) -> DataLoader:
    return DataLoader(
        MosquitoAudioDataset(frame),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )


def calculate_class_weights(train_frame: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = train_frame["label"].value_counts().reindex(range(3), fill_value=0).values
    if np.any(counts == 0):
        raise ValueError(f"At least one genus is absent from Training: {counts}")
    weights = len(train_frame) / (len(counts) * counts.astype(float))
    weights = weights / weights.mean()
    logging.info("Training class counts: %s", dict(zip(CLASS_NAMES, counts.tolist())))
    logging.info("Cross-entropy class weights: %s", weights.tolist())
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model, frontend, loader, optimizer, criterion, device, scaler
) -> Tuple[float, float]:
    model.train()
    frontend.eval()
    running_loss = 0.0
    all_true, all_pred = [], []

    for wave, labels, *_ in loader:
        wave = wave.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(USE_AMP and device.type == "cuda")
        ):
            features = frontend(wave)
            logits = model(features)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * len(labels)
        all_true.extend(labels.detach().cpu().numpy())
        all_pred.extend(logits.argmax(dim=1).detach().cpu().numpy())

    return running_loss / len(loader.dataset), f1_score(
        all_true, all_pred, average="macro", zero_division=0
    )


@torch.no_grad()
def predict(model, frontend, loader, device) -> pd.DataFrame:
    model.eval()
    frontend.eval()
    rows = []

    for wave, labels, file_ids, domains, species in loader:
        wave = wave.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(USE_AMP and device.type == "cuda")
        ):
            logits = model(frontend(wave))
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()

        preds = probs.argmax(axis=1)
        for i in range(len(labels)):
            row = {
                "file_id": file_ids[i],
                "domain": domains[i],
                "species": species[i],
                "y_true": int(labels[i]),
                "y_pred": int(preds[i]),
                "true_genus": CLASS_NAMES[int(labels[i])],
                "predicted_genus": CLASS_NAMES[int(preds[i])],
            }
            for j, class_name in enumerate(CLASS_NAMES):
                row[f"prob_{class_name.lower()}"] = float(probs[i, j])
            rows.append(row)

    return pd.DataFrame(rows)


def metric_summary(y_true, y_pred) -> Dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(3), zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "class_metrics": {
            CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            } for i in range(3)
        }
    }


def save_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(3))
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.xlabel("Predicted genus")
    plt.ylabel("Actual genus")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def evaluate_predictions(pred: pd.DataFrame, label: str) -> Dict:
    y_true = pred["y_true"].to_numpy()
    y_pred = pred["y_pred"].to_numpy()
    summary = metric_summary(y_true, y_pred)

    # Secondary binary task: Anopheles vs non-Anopheles.
    y_binary = (y_true == CLASS_TO_INDEX["Anopheles"]).astype(int)
    p_anopheles = pred["prob_anopheles"].to_numpy()
    pred_binary = (p_anopheles >= 0.5).astype(int)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_binary, pred_binary, labels=[1], zero_division=0
    )
    if len(np.unique(y_binary)) == 2:
        binary_roc = float(roc_auc_score(y_binary, p_anopheles))
        binary_pr = float(average_precision_score(y_binary, p_anopheles))
    else:
        binary_roc, binary_pr = None, None

    summary["secondary_anopheles_vs_rest"] = {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y_binary, pred_binary)),
        "balanced_accuracy": float(balanced_accuracy_score(y_binary, pred_binary)),
        "anopheles_precision": float(precision[0]),
        "anopheles_recall_sensitivity": float(recall[0]),
        "anopheles_f1": float(f1[0]),
        "anopheles_support": int(support[0]),
        "roc_auc": binary_roc,
        "pr_auc_average_precision": binary_pr,
        "note": "P(Anopheles) is taken from the correctly indexed Anopheles softmax column."
    }

    # Multiclass ROC-AUC, if every class occurs in this partition.
    if len(np.unique(y_true)) == 3:
        prob_matrix = pred[[f"prob_{c.lower()}" for c in CLASS_NAMES]].to_numpy()
        summary["multiclass_roc_auc_ovr_macro"] = float(
            roc_auc_score(y_true, prob_matrix, multi_class="ovr", average="macro")
        )
    else:
        summary["multiclass_roc_auc_ovr_macro"] = None

    # Domain-wise evaluation. Some domain/class cells may be absent.
    domain_rows = []
    for domain, group in pred.groupby("domain", dropna=False):
        d_summary = metric_summary(group["y_true"], group["y_pred"])
        yb = (group["y_true"].to_numpy() == CLASS_TO_INDEX["Anopheles"]).astype(int)
        pb = group["prob_anopheles"].to_numpy()
        db_pred = (pb >= 0.5).astype(int)
        if np.sum(yb == 1) == 0:
            anopheles_recall = None
        else:
            anopheles_recall = float(
                precision_recall_fscore_support(yb, db_pred, labels=[1],
                                                zero_division=0)[1][0]
            )
        domain_rows.append({
            "partition": label,
            "domain": str(domain),
            "n": int(len(group)),
            "accuracy": d_summary["accuracy"],
            "balanced_accuracy": d_summary["balanced_accuracy"],
            "macro_f1": d_summary["macro_f1"],
            "anopheles_recall": anopheles_recall,
            "anopheles_positive_n": int(np.sum(yb == 1))
        })

    pd.DataFrame(domain_rows).to_csv(
        PREDICTION_DIR / f"{label.lower()}_domain_metrics.csv", index=False
    )

    # Species-wise genus classification rates; this is NOT nine-species prediction.
    species_rows = []
    for species, group in pred.groupby("species", dropna=False):
        species_rows.append({
            "partition": label,
            "species": str(species),
            "n": int(len(group)),
            "correct_genus_classification_rate": float(
                (group["y_true"] == group["y_pred"]).mean()
            ),
            "true_genus": group["true_genus"].iloc[0]
        })
    pd.DataFrame(species_rows).to_csv(
        PREDICTION_DIR / f"{label.lower()}_species_genus_accuracy.csv", index=False
    )

    save_confusion_matrix(
        y_true, y_pred, f"{label}: 3-genus CNN confusion matrix",
        FIGURE_DIR / f"{label.lower()}_confusion_matrix.png"
    )

    # Binary confusion matrix.
    cm_bin = confusion_matrix(y_binary, pred_binary, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm_bin, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-Anopheles", "Anopheles"],
        yticklabels=["Non-Anopheles", "Anopheles"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{label}: Anopheles vs non-Anopheles")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{label.lower()}_binary_confusion_matrix.png", dpi=300)
    plt.close()

    return summary


# =============================================================================
# 7. MAIN WORKFLOW
# =============================================================================

def main() -> None:
    setup_logging()
    set_seed()
    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("=" * 78)
    logging.info("05 DEEP LEARNING: CUSTOM CNN")
    logging.info("Python: %s | Platform: %s", platform.python_version(), platform.platform())
    logging.info("PyTorch: %s | Device: %s", torch.__version__, device)
    if device.type == "cuda":
        logging.info("GPU: %s", torch.cuda.get_device_name(0))
    logging.info("=" * 78)

    dataset_root = find_dataset_root()
    logging.info("Dataset root: %s", dataset_root)

    frame = load_dataset_manifest(dataset_root)
    train_df = frame[frame["split"] == "Training"].copy()
    val_df = frame[frame["split"] == "Validation"].copy()
    test_df = frame[frame["split"] == "Test"].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("One or more official partitions are empty after manifest matching.")

    logging.info(
        "Final usable rows | Train=%s | Validation=%s | Test=%s",
        f"{len(train_df):,}", f"{len(val_df):,}", f"{len(test_df):,}"
    )
    for split_name, split_df in [
        ("Training", train_df), ("Validation", val_df), ("Test", test_df)
    ]:
        logging.info("%s genus distribution: %s", split_name,
                     split_df["genus_resolved"].value_counts().to_dict())

    train_loader = make_loader(train_df, shuffle=True)
    train_eval_loader = make_loader(train_df, shuffle=False)
    val_loader = make_loader(val_df, shuffle=False)
    test_loader = make_loader(test_df, shuffle=False)

    frontend = LogMelFrontend().to(device)
    model = MosquitoCNN(n_classes=3).to(device)
    class_weights = calculate_class_weights(train_df, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(USE_AMP and device.type == "cuda")
    )

    best_val_f1 = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    best_model_path = MODEL_DIR / "best_mosquito_cnn.pt"

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        train_loss, train_macro_f1 = train_one_epoch(
            model, frontend, train_loader, optimizer, criterion, device, scaler
        )
        val_pred = predict(model, frontend, val_loader, device)
        val_metrics = metric_summary(val_pred["y_true"], val_pred["y_pred"])
        val_macro_f1 = val_metrics["macro_f1"]

        scheduler.step(val_macro_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_macro_f1": train_macro_f1,
            "validation_macro_f1": val_macro_f1,
            "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
            "validation_accuracy": val_metrics["accuracy"],
            "learning_rate": current_lr,
            "epoch_seconds": time.time() - epoch_start
        }
        history.append(record)
        logging.info(
            "Epoch %02d/%02d | loss %.4f | train macro-F1 %.4f | "
            "val macro-F1 %.4f | val bal-acc %.4f | lr %.2e | %.1fs",
            epoch, EPOCHS, train_loss, train_macro_f1, val_macro_f1,
            val_metrics["balanced_accuracy"], current_lr, record["epoch_seconds"]
        )

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "frontend_state_dict": frontend.state_dict(),
                "class_names": CLASS_NAMES,
                "config": {
                    "sample_rate": SAMPLE_RATE,
                    "clip_seconds": CLIP_SECONDS,
                    "n_mels": N_MELS,
                    "n_fft": N_FFT,
                    "hop_length": HOP_LENGTH
                },
                "best_validation_macro_f1": best_val_f1
            }, best_model_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            logging.info("Early stopping at epoch %d.", epoch)
            break

    pd.DataFrame(history).to_csv(RESULT_DIR / "training_history.csv", index=False)

    # Plot learning curves.
    hist = pd.DataFrame(history)
    plt.figure(figsize=(9, 5))
    plt.plot(hist["epoch"], hist["train_loss"], marker="o", label="Training loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted cross-entropy loss")
    plt.title("CNN training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "training_loss.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(hist["epoch"], hist["train_macro_f1"], marker="o", label="Training macro-F1")
    plt.plot(hist["epoch"], hist["validation_macro_f1"], marker="o",
             label="Validation macro-F1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.title("CNN learning curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "learning_curve_macro_f1.png", dpi=300)
    plt.close()

    # Reload best checkpoint selected only by Validation macro-F1.
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    frontend.load_state_dict(checkpoint["frontend_state_dict"])
    logging.info("Best epoch: %d | best validation macro-F1: %.4f",
                 best_epoch, best_val_f1)

    # Final predictions for all partitions. Test is evaluated only now.
    train_predictions = predict(model, frontend, train_eval_loader, device)
    val_predictions = predict(model, frontend, val_loader, device)
    test_predictions = predict(model, frontend, test_loader, device)

    train_predictions.to_csv(PREDICTION_DIR / "training_predictions.csv", index=False)
    val_predictions.to_csv(PREDICTION_DIR / "validation_predictions.csv", index=False)
    test_predictions.to_csv(PREDICTION_DIR / "test_predictions.csv", index=False)

    metrics = {
        "model": "Custom CNN on log-Mel spectrograms",
        "primary_task": "Three-genus classification: Aedes, Anopheles, Culex",
        "secondary_task": "Anopheles vs non-Anopheles derived from P(Anopheles)",
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_val_f1),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "audio_standardization": {
            "sample_rate_hz": SAMPLE_RATE,
            "clip_seconds": CLIP_SECONDS,
            "target_samples": TARGET_LENGTH,
            "long_recording_policy": "deterministic center crop",
            "short_recording_policy": "zero padding",
            "original_audio_modified": False
        },
        "log_mel": {
            "n_mels": N_MELS, "n_fft": N_FFT,
            "hop_length": HOP_LENGTH, "f_min": F_MIN, "f_max": F_MAX
        },
        "partitions": {
            "training_n": int(len(train_df)),
            "validation_n": int(len(val_df)),
            "test_n": int(len(test_df))
        },
        "training_history": history,
        "training_metrics": evaluate_predictions(train_predictions, "Training"),
        "validation_metrics": evaluate_predictions(val_predictions, "Validation"),
        "test_metrics": evaluate_predictions(test_predictions, "Test"),
        "runtime_seconds": float(time.time() - start_time),
        "caveats": [
            "The official Test partition is mixed-domain, not a pure unseen-domain test.",
            "Overall metrics can be dominated by the large D5 domain; inspect domain-wise results.",
            "Species-wise values are genus-classification rates within each species, not nine-class species accuracy.",
            "The fixed 0.625-second center-crop policy matches the classical ML pipeline but may discard information from longer recordings.",
            "Per-recording log-Mel normalization is applied independently to each recording."
        ]
    }

    with (RESULT_DIR / "cnn_metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Machine-readable concise comparison table.
    comparison_rows = []
    for split_name in ["training_metrics", "validation_metrics", "test_metrics"]:
        m = metrics[split_name]
        comparison_rows.append({
            "partition": split_name.replace("_metrics", "").title(),
            "n": m["n"],
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "multiclass_roc_auc_ovr_macro": m["multiclass_roc_auc_ovr_macro"],
            "anopheles_sensitivity": m["secondary_anopheles_vs_rest"]["anopheles_recall_sensitivity"],
            "anopheles_roc_auc": m["secondary_anopheles_vs_rest"]["roc_auc"],
            "anopheles_pr_auc": m["secondary_anopheles_vs_rest"]["pr_auc_average_precision"]
        })
    pd.DataFrame(comparison_rows).to_csv(RESULT_DIR / "overall_metrics.csv", index=False)

    # Classification report for primary task.
    report = classification_report(
        test_predictions["y_true"], test_predictions["y_pred"],
        labels=range(3), target_names=CLASS_NAMES, output_dict=True,
        zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR / "test_classification_report.csv"
    )

    logging.info("CNN workflow completed in %.2f minutes.", (time.time() - start_time) / 60)
    logging.info("Results saved to: %s", RESULT_DIR)
    logging.info("Best checkpoint: %s", best_model_path)


if __name__ == "__main__":
    main()
