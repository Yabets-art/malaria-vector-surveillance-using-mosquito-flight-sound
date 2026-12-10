#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_pretrained_AST.py
Transfer learning with the pretrained Audio Spectrogram Transformer (AST).

Primary task:
    Aedes vs Anopheles vs Culex (three-genus classification).

Secondary task:
    Anopheles vs non-Anopheles, derived from the correctly indexed
    P(Anopheles) output of the three-class model.

Research design:
- Uses the official BioDCASE Training / Validation / Test partitions.
- Initializes from MIT/ast-finetuned-audioset-10-10-0.4593 (AudioSet-pretrained AST).
- Converts the dataset's 8 kHz recordings to 16 kHz, as required by the
  pretrained AST feature extractor. Upsampling does not add information.
- Uses the same 0.625-second segment policy as Scripts 04 and 05.
- Adapts the pretrained AST temporal positional embeddings from 1024 to
  128 spectrogram frames by interpolation. This avoids padding every short
  mosquito clip to the original 10-second AST input length.
- Freezes the lower AST layers and fine-tunes the final transformer layers
  and classification head by default. This is a practical transfer-learning
  strategy for an HPC environment where GPU availability may be limited.
- Caches AST input features on disk, so audio decoding/resampling and
  feature extraction are not repeated every epoch.
- Selects the best checkpoint using Validation macro-F1 only.
- Test is evaluated once after model selection.

Expected project structure:
Pro2/
  Development_data/Development_data/
    raw_audio/
    metadata/
  Malaria-vector/
    Script/06_pretrained_AST.py
    result/deep_learning/cnn_dataset_manifest.csv  # created by Script 05
    result/pretrained_ast/

Install:
    pip install numpy pandas scipy soundfile scikit-learn matplotlib seaborn
    pip install torch transformers

For HPC:
    Request a GPU partition if available. This script detects CUDA automatically.
    For a CPU-only run, use the conservative defaults below and consider reducing
    MAX_EPOCHS to 5-8 for an initial feasibility run. Do not report a reduced
    pilot run as the final full-data benchmark.
"""

from __future__ import annotations

import os
import json
import time
import math
import random
import logging
import hashlib
import platform
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    ASTForAudioClassification
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    f1_score
)

import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

SEED = 42

# Official audio handling used in the previous experiments.
SOURCE_CANONICAL_SR = 8000
AST_SAMPLE_RATE = 16000
CLIP_SECONDS = 0.625
SOURCE_TARGET_SAMPLES = int(SOURCE_CANONICAL_SR * CLIP_SECONDS)  # 5,000

# AST pretrained AudioSet feature extractor configuration.
AST_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_NUM_MEL_BINS = 128
AST_MAX_LENGTH = 128  # Short-clip adaptation; see positional embedding interpolation.

# Training. Batch size is deliberately conservative for GPU/CPU compatibility.
BATCH_SIZE = 16
MAX_EPOCHS = 12
LEARNING_RATE_HEAD = 2e-4
LEARNING_RATE_BACKBONE = 2e-5
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 0  # Windows-safe default; on Linux HPC, 2-4 may improve throughput.
USE_AMP = True

# Transfer-learning policy:
# Freeze all AST layers except the final N transformer blocks.
UNFREEZE_LAST_N_BLOCKS = 2
FREEZE_PATCH_EMBEDDINGS = True

# Disk feature cache: one feature tensor per audio clip.
USE_FEATURE_CACHE = True
CACHE_DTYPE = np.float16
CACHE_BATCH_SIZE = 32  # feature-extractor batch size during cache creation

CLASS_NAMES = ["Aedes", "Anopheles", "Culex"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PRO2_DIR = PROJECT_DIR.parent

RESULT_NAME = os.environ.get("AST_RESULT_NAME", "pretrained_ast")
RESULT_DIR = PROJECT_DIR / "result" / RESULT_NAME
MODEL_DIR = RESULT_DIR / "models"
PREDICTION_DIR = RESULT_DIR / "predictions"
FIGURE_DIR = RESULT_DIR / "figures"
LOG_DIR = RESULT_DIR / "logs"
CACHE_DIR = PROJECT_DIR / "data" / "processed" / "ast_feature_cache"

for folder in [RESULT_DIR, MODEL_DIR, PREDICTION_DIR, FIGURE_DIR, LOG_DIR, CACHE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "06_pretrained_AST.log"
MANIFEST_PATH = PROJECT_DIR / "result" / "deep_learning" / "cnn_dataset_manifest.csv"


# =============================================================================
# 2. LOGGING AND REPRODUCIBILITY
# =============================================================================

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
            logging.StreamHandler()
        ],
        force=True
    )


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha1_text(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


# =============================================================================
# 3. LOAD AND VALIDATE OFFICIAL PARTITIONS
# =============================================================================

def find_dataset_root() -> Path:
    candidates = [
        PRO2_DIR / "Development_data" / "Development_data",
        PRO2_DIR / "Development_data"
    ]
    for candidate in candidates:
        if (candidate / "raw_audio").is_dir() and (candidate / "metadata").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find Development_data/Development_data with raw_audio and metadata."
    )


def read_ids(path: Path) -> set:
    if not path.is_file():
        raise FileNotFoundError(f"Missing official split file: {path}")
    ids = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            value = line.strip()
            if value:
                ids.add(Path(value.split()[0]).stem)
    return ids


def load_manifest(dataset_root: Path) -> pd.DataFrame:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Required manifest from Script 05 not found: {MANIFEST_PATH}\n"
            "Run Script 05 successfully first, or update MANIFEST_PATH to the "
            "cnn_dataset_manifest.csv generated by Script 05."
        )

    df = pd.read_csv(MANIFEST_PATH, low_memory=False)
    required = [
        "file_stem", "audio_path_resolved", "split", "label",
        "genus_resolved", "domain_eval", "species_name_resolved"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Script 05 manifest is missing required columns: {missing}")

    df["audio_path_resolved"] = df["audio_path_resolved"].astype(str)
    df["file_stem"] = df["file_stem"].astype(str)
    df["split"] = df["split"].astype(str)
    df["genus_resolved"] = df["genus_resolved"].astype(str)
    df["domain_eval"] = df["domain_eval"].astype(str)
    df["species_name_resolved"] = df["species_name_resolved"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)

    if not set(df["label"].unique()).issubset({0, 1, 2}):
        raise ValueError("Unexpected label values in manifest; expected 0, 1, 2.")

    # Independently verify that the manifest's split assignments agree with
    # the official metadata ID files. The official ID files remain authoritative.
    metadata = dataset_root / "metadata"
    official = {
        "Training": read_ids(metadata / "Training_ids.txt"),
        "Validation": read_ids(metadata / "Validation_ids.txt"),
        "Test": read_ids(metadata / "Test_ids.txt")
    }

    for split_name, official_ids in official.items():
        manifest_ids = set(df.loc[df["split"] == split_name, "file_stem"])
        if not manifest_ids.issubset(official_ids):
            raise ValueError(
                f"{split_name}: manifest contains IDs absent from official "
                "partition metadata."
            )

    # No overlap across the three official partitions.
    sets = [official["Training"], official["Validation"], official["Test"]]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("Official split ID files overlap.")

    # Validate paths and expected genus/label mapping.
    df = df[df["split"].isin(["Training", "Validation", "Test"])].copy()
    missing_audio = (~df["audio_path_resolved"].map(lambda p: Path(p).is_file())).sum()
    if missing_audio:
        raise FileNotFoundError(
            f"{missing_audio:,} audio files referenced by the manifest are missing."
        )

    expected = {"Aedes": 0, "Anopheles": 1, "Culex": 2}
    for genus, label in expected.items():
        observed = df.loc[df["genus_resolved"] == genus, "label"].unique()
        if len(observed) and set(observed) != {label}:
            raise ValueError(f"Inconsistent genus/label mapping for {genus}: {observed}")

    if df["file_stem"].duplicated().any():
        raise ValueError("Duplicate audio IDs found in the Script 05 manifest.")

    logging.info("Manifest rows: %s", f"{len(df):,}")
    logging.info("Partition counts: %s", df["split"].value_counts().to_dict())
    logging.info("Genus counts: %s", df["genus_resolved"].value_counts().to_dict())
    return df.reset_index(drop=True)


# =============================================================================
# 4. AUDIO READING AND AST FEATURE CACHE
# =============================================================================

def standardize_audio(audio: np.ndarray, source_sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim > 2:
        audio = audio.reshape(audio.shape[0], -1).mean(axis=1)

    if source_sr != SOURCE_CANONICAL_SR:
        gcd = math.gcd(int(source_sr), SOURCE_CANONICAL_SR)
        audio = resample_poly(
            audio,
            SOURCE_CANONICAL_SR // gcd,
            int(source_sr) // gcd
        ).astype(np.float32)

    if len(audio) > SOURCE_TARGET_SAMPLES:
        start = (len(audio) - SOURCE_TARGET_SAMPLES) // 2
        audio = audio[start:start + SOURCE_TARGET_SAMPLES]
    elif len(audio) < SOURCE_TARGET_SAMPLES:
        missing = SOURCE_TARGET_SAMPLES - len(audio)
        left = missing // 2
        right = missing - left
        audio = np.pad(audio, (left, right), mode="constant")

    # Convert 8 kHz to the AST's required 16 kHz input.
    # This interpolation does not add acoustic information above the original
    # 8 kHz Nyquist frequency.
    audio_16k = resample_poly(audio, 2, 1).astype(np.float32)
    return np.nan_to_num(audio_16k, nan=0.0, posinf=0.0, neginf=0.0)


def cache_signature() -> str:
    settings = (
        f"{AST_MODEL_NAME}|{AST_SAMPLE_RATE}|{AST_NUM_MEL_BINS}|"
        f"{AST_MAX_LENGTH}|{SOURCE_CANONICAL_SR}|{CLIP_SECONDS}|"
        "center_crop_zero_pad|resample_poly_2x"
    )
    return sha1_text(settings)[:16]


def cache_file_for(stem: str) -> Path:
    return CACHE_DIR / f"{stem}_{cache_signature()}.npy"


def create_or_load_feature_cache(
    frame: pd.DataFrame,
    feature_extractor,
    split_name: str
) -> None:
    """
    Creates one AST feature tensor per file. Features are generated once and
    reused in all epochs. The cache is independent of labels and split.
    """
    missing_rows = []
    for row in frame.itertuples(index=False):
        cache_path = cache_file_for(row.file_stem)
        if not cache_path.is_file():
            missing_rows.append(row)

    if not missing_rows:
        logging.info("%s AST feature cache complete (%s files).",
                     split_name, f"{len(frame):,}")
        return

    logging.info(
        "%s: creating AST feature cache for %s files.",
        split_name, f"{len(missing_rows):,}"
    )

    batch_audio = []
    batch_rows = []
    processed = 0
    cache_start = time.time()

    def flush_batch():
        nonlocal batch_audio, batch_rows, processed
        if not batch_audio:
            return

        encoded = feature_extractor(
            batch_audio,
            sampling_rate=AST_SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=AST_MAX_LENGTH,
            truncation=True
        )
        features = encoded["input_values"]
        if features.ndim != 3:
            raise RuntimeError(
                f"Unexpected AST feature shape {features.shape}; expected [batch, time, mel]."
            )

        for i, row in enumerate(batch_rows):
            cache_path = cache_file_for(row.file_stem)
            np.save(cache_path, features[i].astype(CACHE_DTYPE))
        processed += len(batch_rows)

        if processed % 1000 < len(batch_rows) or processed == len(missing_rows):
            elapsed = time.time() - cache_start
            logging.info(
                "%s cache: %s/%s new files (%.1f files/sec)",
                split_name, f"{processed:,}", f"{len(missing_rows):,}",
                processed / max(elapsed, 1e-9)
            )
        batch_audio = []
        batch_rows = []

    for row in missing_rows:
        try:
            audio, sr = sf.read(
                Path(row.audio_path_resolved),
                dtype="float32",
                always_2d=False
            )
            waveform = standardize_audio(audio, sr)
            batch_audio.append(waveform)
            batch_rows.append(row)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read/prepare {row.audio_path_resolved}: {exc}"
            ) from exc

        if len(batch_audio) >= CACHE_BATCH_SIZE:
            flush_batch()

    flush_batch()
    logging.info("%s feature cache completed in %.1f minutes.",
                 split_name, (time.time() - cache_start) / 60)


class CachedASTDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        feature_path = cache_file_for(row["file_stem"])
        if not feature_path.is_file():
            raise FileNotFoundError(f"Missing cached AST feature: {feature_path}")
        features = np.load(feature_path, mmap_mode=None).astype(np.float32)
        return (
            torch.from_numpy(features),
            int(row["label"]),
            str(row["file_stem"]),
            str(row["domain_eval"]),
            str(row["species_name_resolved"])
        )


def make_loader(frame: pd.DataFrame, shuffle: bool) -> DataLoader:
    return DataLoader(
        CachedASTDataset(frame),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )


# =============================================================================
# 5. LOAD PRETRAINED AST AND ADAPT POSITION EMBEDDINGS
# =============================================================================

def interpolate_ast_position_embeddings(model, new_max_length: int) -> None:
    """
    The standard AudioSet AST checkpoint uses 128 mel bins and 1024 time frames.
    For 128-frame short clips, interpolate only the temporal positional grid.

    The standard AST positional embedding has:
        2 special tokens + 12 frequency positions x 101 time positions.
    For max_length=128:
        2 special tokens + 12 x 12 patch positions.

    This preserves pretrained transformer and patch-projection weights while
    adapting the temporal positional embedding to the short-clip input.
    """
    ast = model.audio_spectrogram_transformer
    embeddings = ast.embeddings
    position = embeddings.position_embeddings

    old = position.detach()
    if old.ndim != 3 or old.shape[0] != 1:
        raise RuntimeError(f"Unexpected AST position embedding shape: {tuple(old.shape)}")

    num_special = 2
    hidden = old.shape[-1]
    patch_count = old.shape[1] - num_special
    frequency_bins = 12

    if patch_count % frequency_bins != 0:
        raise RuntimeError(
            f"Cannot reshape AST positional grid: {patch_count} patches "
            f"is not divisible by {frequency_bins} frequency positions."
        )

    old_time = patch_count // frequency_bins
    new_time = (new_max_length - 16) // 10 + 1
    if new_time < 1:
        raise ValueError("AST_MAX_LENGTH is too short for AST patching.")

    special_tokens = old[:, :num_special, :]
    patch_positions = old[:, num_special:, :].reshape(
        1, frequency_bins, old_time, hidden
    )

    # Interpolate temporal positions only; preserve the frequency grid.
    patch_positions = patch_positions.permute(0, 1, 3, 2).reshape(
        frequency_bins, hidden, old_time
    )
    patch_positions = torch.nn.functional.interpolate(
        patch_positions,
        size=new_time,
        mode="linear",
        align_corners=False
    )
    patch_positions = patch_positions.reshape(
        1, frequency_bins, hidden, new_time
    ).permute(0, 1, 3, 2).reshape(1, frequency_bins * new_time, hidden)

    new_position = torch.cat([special_tokens, patch_positions], dim=1)
    embeddings.position_embeddings = nn.Parameter(new_position)

    # Keep the configuration consistent with the shorter input length.
    model.config.max_length = new_max_length
    ast.config.max_length = new_max_length

    logging.info(
        "AST positional embeddings adapted: time grid %d -> %d; "
        "sequence length %d -> %d.",
        old_time, new_time, old.shape[1], new_position.shape[1]
    )


def load_pretrained_model(device: torch.device):
    logging.info("Loading pretrained AST checkpoint: %s", AST_MODEL_NAME)

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        AST_MODEL_NAME,
        num_mel_bins=AST_NUM_MEL_BINS,
        max_length=AST_MAX_LENGTH
    )

    config = AutoConfig.from_pretrained(AST_MODEL_NAME)
    config.num_labels = len(CLASS_NAMES)
    config.id2label = {i: name for i, name in enumerate(CLASS_NAMES)}
    config.label2id = {name: i for i, name in enumerate(CLASS_NAMES)}
    # IMPORTANT: load the original 1024-frame architecture first so the
    # pretrained 1024-frame positional embeddings are actually loaded.
    # We interpolate them to AST_MAX_LENGTH only after loading the checkpoint.
    config.num_mel_bins = AST_NUM_MEL_BINS

    model = ASTForAudioClassification.from_pretrained(
        AST_MODEL_NAME,
        config=config,
        ignore_mismatched_sizes=True
    )

    interpolate_ast_position_embeddings(model, AST_MAX_LENGTH)
    configure_trainable_layers(model)
    model.to(device)

    return feature_extractor, model


def configure_trainable_layers(model):
    # Freeze all parameters first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    ast = model.audio_spectrogram_transformer

    # Unfreeze the final transformer blocks.
    # Transformers releases have used different AST encoder attribute names.
    if hasattr(ast, "encoder") and hasattr(ast.encoder, "layer"):
        encoder_layers = ast.encoder.layer
    elif hasattr(ast, "encoder") and hasattr(ast.encoder, "layers"):
        encoder_layers = ast.encoder.layers
    elif hasattr(ast, "layers"):
        encoder_layers = ast.layers
    else:
        raise AttributeError(
            "Could not locate AST transformer blocks. Inspect the installed "
            "Transformers ASTModel implementation and update this compatibility block."
        )

    n_unfreeze = min(UNFREEZE_LAST_N_BLOCKS, len(encoder_layers))
    for layer in encoder_layers[-n_unfreeze:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True

    # Keep patch projection frozen by default.
    if not FREEZE_PATCH_EMBEDDINGS:
        for parameter in ast.embeddings.patch_embeddings.parameters():
            parameter.requires_grad = True

    # Train the new three-class classification head.
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logging.info(
        "Trainable parameters: %s / %s (%.2f%%)",
        f"{trainable:,}", f"{total:,}", 100 * trainable / total
    )


# =============================================================================
# 6. TRAINING, PREDICTION, AND METRICS
# =============================================================================

def class_weights(frame: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = frame["label"].value_counts().reindex(range(3), fill_value=0).values
    if np.any(counts == 0):
        raise ValueError(f"At least one genus absent from Training: {counts}")
    weights = len(frame) / (3.0 * counts.astype(float))
    weights = weights / weights.mean()
    logging.info("Training class counts: %s", dict(zip(CLASS_NAMES, counts.tolist())))
    logging.info("Class weights: %s", weights.tolist())
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    loss_sum = 0.0
    y_true, y_pred = [], []

    for features, labels, *_ in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(USE_AMP and device.type == "cuda")
        ):
            logits = model(input_values=features).logits
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item() * len(labels)
        y_true.extend(labels.detach().cpu().numpy())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().numpy())

    return (
        loss_sum / len(loader.dataset),
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )


@torch.no_grad()
def predict(model, loader, device) -> pd.DataFrame:
    model.eval()
    rows = []

    for features, labels, file_ids, domains, species in loader:
        features = features.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(USE_AMP and device.type == "cuda")
        ):
            logits = model(input_values=features).logits
            probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()

        predicted = probabilities.argmax(axis=1)
        for i in range(len(labels)):
            true_label = int(labels[i])
            pred_label = int(predicted[i])
            row = {
                "file_id": file_ids[i],
                "domain": domains[i],
                "species": species[i],
                "y_true": true_label,
                "y_pred": pred_label,
                "true_genus": CLASS_NAMES[true_label],
                "predicted_genus": CLASS_NAMES[pred_label]
            }
            for j, name in enumerate(CLASS_NAMES):
                row[f"prob_{name.lower()}"] = float(probabilities[i, j])
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_metrics(pred: pd.DataFrame) -> Dict:
    y_true = pred["y_true"].to_numpy()
    y_pred = pred["y_pred"].to_numpy()

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    result = {
        "n": int(len(pred)),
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

    # Binary Anopheles task, correctly using column P(Anopheles).
    y_binary = (y_true == CLASS_TO_INDEX["Anopheles"]).astype(int)
    p_anopheles = pred["prob_anopheles"].to_numpy()
    binary_prediction = (p_anopheles >= 0.5).astype(int)

    b_precision, b_recall, b_f1, b_support = precision_recall_fscore_support(
        y_binary, binary_prediction, labels=[1], zero_division=0
    )
    if len(np.unique(y_binary)) == 2:
        binary_roc = float(roc_auc_score(y_binary, p_anopheles))
        binary_pr = float(average_precision_score(y_binary, p_anopheles))
    else:
        binary_roc, binary_pr = None, None

    result["secondary_anopheles_vs_rest"] = {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y_binary, binary_prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_binary, binary_prediction)),
        "anopheles_precision": float(b_precision[0]),
        "anopheles_sensitivity_recall": float(b_recall[0]),
        "anopheles_f1": float(b_f1[0]),
        "anopheles_support": int(b_support[0]),
        "roc_auc": binary_roc,
        "pr_auc_average_precision": binary_pr
    }

    if len(np.unique(y_true)) == 3:
        probs = pred[[f"prob_{name.lower()}" for name in CLASS_NAMES]].to_numpy()
        result["multiclass_roc_auc_ovr_macro"] = float(
            roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        )
    else:
        result["multiclass_roc_auc_ovr_macro"] = None

    return result


def save_evaluation_outputs(pred: pd.DataFrame, split_name: str) -> Dict:
    pred.to_csv(PREDICTION_DIR / f"{split_name.lower()}_predictions.csv", index=False)
    metrics = summarize_metrics(pred)

    # Three-class confusion matrix.
    cm = confusion_matrix(pred["y_true"], pred["y_pred"], labels=[0, 1, 2])
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.xlabel("Predicted genus")
    plt.ylabel("Actual genus")
    plt.title(f"{split_name}: AST three-genus confusion matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{split_name.lower()}_confusion_matrix.png", dpi=300)
    plt.close()

    # Binary confusion matrix.
    yb = (pred["y_true"].to_numpy() == CLASS_TO_INDEX["Anopheles"]).astype(int)
    pb = pred["prob_anopheles"].to_numpy()
    yp = (pb >= 0.5).astype(int)
    cm_bin = confusion_matrix(yb, yp, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm_bin, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-Anopheles", "Anopheles"],
        yticklabels=["Non-Anopheles", "Anopheles"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{split_name}: AST Anopheles vs non-Anopheles")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{split_name.lower()}_binary_confusion_matrix.png", dpi=300)
    plt.close()

    # Domain-wise evaluation.
    domain_rows = []
    for domain, group in pred.groupby("domain", dropna=False):
        d = summarize_metrics(group)
        domain_rows.append({
            "partition": split_name,
            "domain": str(domain),
            "n": d["n"],
            "accuracy": d["accuracy"],
            "balanced_accuracy": d["balanced_accuracy"],
            "macro_f1": d["macro_f1"],
            "anopheles_recall": d["secondary_anopheles_vs_rest"]["anopheles_sensitivity_recall"]
                if d["secondary_anopheles_vs_rest"]["anopheles_support"] > 0 else None,
            "anopheles_positive_n": d["secondary_anopheles_vs_rest"]["anopheles_support"]
        })
    pd.DataFrame(domain_rows).to_csv(
        PREDICTION_DIR / f"{split_name.lower()}_domain_metrics.csv", index=False
    )

    # Per-species genus classification rate (not species classification).
    species_rows = []
    for species, group in pred.groupby("species", dropna=False):
        species_rows.append({
            "partition": split_name,
            "species": str(species),
            "n": int(len(group)),
            "true_genus": str(group["true_genus"].iloc[0]),
            "correct_genus_classification_rate": float(
                (group["y_true"] == group["y_pred"]).mean()
            )
        })
    pd.DataFrame(species_rows).to_csv(
        PREDICTION_DIR / f"{split_name.lower()}_species_genus_accuracy.csv",
        index=False
    )

    return metrics


# =============================================================================
# 7. MAIN
# =============================================================================

def main():
    setup_logging()
    set_seed()
    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("=" * 80)
    logging.info("SCRIPT 06: PRETRAINED AUDIO SPECTROGRAM TRANSFORMER")
    logging.info("Python: %s | Platform: %s", platform.python_version(), platform.platform())
    logging.info("PyTorch: %s | Device: %s", torch.__version__, device)
    logging.info("Transformers: pretrained AST model %s", AST_MODEL_NAME)

    if device.type == "cuda":
        logging.info("GPU: %s", torch.cuda.get_device_name(0))
        logging.info("CUDA capability: %s", torch.cuda.get_device_capability(0))
    else:
        logging.warning(
            "CUDA is unavailable. AST fine-tuning on CPU can be slow. "
            "Prefer an HPC GPU allocation for the final full-data experiment."
        )

    logging.info("AST input: %d Hz | %d mel bins | %d frames",
                 AST_SAMPLE_RATE, AST_NUM_MEL_BINS, AST_MAX_LENGTH)
    logging.info("Batch size: %d | Epochs: %d | Unfreeze last blocks: %d",
                 BATCH_SIZE, MAX_EPOCHS, UNFREEZE_LAST_N_BLOCKS)
    logging.info("=" * 80)

    dataset_root = find_dataset_root()
    df = load_manifest(dataset_root)

    train_df = df[df["split"] == "Training"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "Validation"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "Test"].copy().reset_index(drop=True)

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("At least one official partition is empty.")

    # Load feature extractor and pretrained model.
    feature_extractor, model = load_pretrained_model(device)

    # Create persistent feature cache once. Re-running after interruption
    # skips cache files already created.
    if USE_FEATURE_CACHE:
        for name, split_df in [
            ("Training", train_df), ("Validation", val_df), ("Test", test_df)
        ]:
            create_or_load_feature_cache(split_df, feature_extractor, name)

    train_loader = make_loader(train_df, shuffle=True)
    train_eval_loader = make_loader(train_df, shuffle=False)
    val_loader = make_loader(val_df, shuffle=False)
    test_loader = make_loader(test_df, shuffle=False)

    weights = class_weights(train_df, device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    # Separate learning rates for pretrained transformer layers and new head.
    backbone_params = []
    head_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("classifier"):
            head_params.append(parameter)
        else:
            backbone_params.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": LEARNING_RATE_BACKBONE},
            {"params": head_params, "lr": LEARNING_RATE_HEAD}
        ],
        weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, min_lr=1e-7
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(USE_AMP and device.type == "cuda")
    )

    best_val_f1 = -np.inf
    best_epoch = 0
    no_improvement = 0
    history = []
    best_path = MODEL_DIR / "best_pretrained_ast.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        train_loss, train_f1 = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val_predictions = predict(model, val_loader, device)
        val_metrics = summarize_metrics(val_predictions)
        val_f1 = val_metrics["macro_f1"]

        scheduler.step(val_f1)
        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_macro_f1": float(train_f1),
            "validation_macro_f1": float(val_f1),
            "validation_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "validation_accuracy": float(val_metrics["accuracy"]),
            "learning_rate_backbone": float(optimizer.param_groups[0]["lr"]),
            "learning_rate_head": float(optimizer.param_groups[1]["lr"]),
            "epoch_seconds": float(time.time() - epoch_start)
        }
        history.append(record)

        logging.info(
            "Epoch %02d/%02d | loss %.4f | train macro-F1 %.4f | "
            "val macro-F1 %.4f | val balanced acc %.4f | %.1f min",
            epoch, MAX_EPOCHS, train_loss, train_f1, val_f1,
            val_metrics["balanced_accuracy"], record["epoch_seconds"] / 60
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_validation_macro_f1": best_val_f1,
                "class_names": CLASS_NAMES,
                "model_name": AST_MODEL_NAME,
                "ast_max_length": AST_MAX_LENGTH,
                "ast_num_mel_bins": AST_NUM_MEL_BINS
            }, best_path)
        else:
            no_improvement += 1

        if no_improvement >= EARLY_STOPPING_PATIENCE:
            logging.info("Early stopping at epoch %d.", epoch)
            break

        # Save a lightweight epoch log after each epoch for HPC interruption safety.
        pd.DataFrame(history).to_csv(RESULT_DIR / "training_history.csv", index=False)

    pd.DataFrame(history).to_csv(RESULT_DIR / "training_history.csv", index=False)

    # Learning curves.
    history_df = pd.DataFrame(history)
    plt.figure(figsize=(9, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted cross-entropy loss")
    plt.title("Pretrained AST training loss")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "training_loss.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(history_df["epoch"], history_df["train_macro_f1"],
             marker="o", label="Training macro-F1")
    plt.plot(history_df["epoch"], history_df["validation_macro_f1"],
             marker="o", label="Validation macro-F1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.title("Pretrained AST learning curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "learning_curve_macro_f1.png", dpi=300)
    plt.close()

    # Restore the checkpoint selected using Validation only.
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logging.info("Best epoch: %d | validation macro-F1: %.4f",
                 best_epoch, best_val_f1)

    # Final predictions. Test is not used in training or checkpoint selection.
    train_pred = predict(model, train_eval_loader, device)
    val_pred = predict(model, val_loader, device)
    test_pred = predict(model, test_loader, device)

    train_metrics = save_evaluation_outputs(train_pred, "Training")
    val_metrics = save_evaluation_outputs(val_pred, "Validation")
    test_metrics = save_evaluation_outputs(test_pred, "Test")

    # Test classification report.
    report = classification_report(
        test_pred["y_true"], test_pred["y_pred"],
        labels=[0, 1, 2], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR / "test_classification_report.csv"
    )

    overall = pd.DataFrame([
        {
            "partition": name,
            "n": metric["n"],
            "accuracy": metric["accuracy"],
            "balanced_accuracy": metric["balanced_accuracy"],
            "macro_precision": metric["macro_precision"],
            "macro_recall": metric["macro_recall"],
            "macro_f1": metric["macro_f1"],
            "weighted_f1": metric["weighted_f1"],
            "multiclass_roc_auc_ovr_macro": metric["multiclass_roc_auc_ovr_macro"],
            "anopheles_sensitivity": metric["secondary_anopheles_vs_rest"]["anopheles_sensitivity_recall"],
            "anopheles_roc_auc": metric["secondary_anopheles_vs_rest"]["roc_auc"],
            "anopheles_pr_auc": metric["secondary_anopheles_vs_rest"]["pr_auc_average_precision"]
        }
        for name, metric in [
            ("Training", train_metrics),
            ("Validation", val_metrics),
            ("Test", test_metrics)
        ]
    ])
    overall.to_csv(RESULT_DIR / "overall_metrics.csv", index=False)

    summary = {
        "model": "Pretrained Audio Spectrogram Transformer (AST)",
        "checkpoint": AST_MODEL_NAME,
        "pretraining_source": "AudioSet",
        "primary_task": "Three-genus classification: Aedes, Anopheles, Culex",
        "secondary_task": "Anopheles vs non-Anopheles derived from P(Anopheles)",
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_val_f1),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "trainable_parameter_policy": {
            "unfrozen_last_transformer_blocks": UNFREEZE_LAST_N_BLOCKS,
            "patch_embeddings_frozen": FREEZE_PATCH_EMBEDDINGS,
            "classification_head_trainable": True
        },
        "audio_processing": {
            "original_canonical_sample_rate": SOURCE_CANONICAL_SR,
            "ast_sample_rate": AST_SAMPLE_RATE,
            "clip_seconds": CLIP_SECONDS,
            "source_samples": SOURCE_TARGET_SAMPLES,
            "ast_num_mel_bins": AST_NUM_MEL_BINS,
            "ast_max_length_frames": AST_MAX_LENGTH,
            "resampling_note": "8 kHz to 16 kHz interpolation; no new acoustic information is created.",
            "long_recording_policy": "deterministic center crop",
            "short_recording_policy": "zero padding",
            "original_audio_modified": False
        },
        "partition_sizes": {
            "training": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df))
        },
        "training_history": history,
        "training_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "runtime_seconds": float(time.time() - start_time),
        "caveats": [
            "AST temporal positional embeddings were interpolated from the pretrained 1024-frame grid to 128 frames.",
            "The AST input is resampled to 16 kHz because that is the pretrained feature extractor's expected sample rate; the original recordings are predominantly 8 kHz.",
            "The official Test partition is mixed-domain, not a pure unseen-domain test.",
            "Overall metrics may be dominated by D5; inspect domain-wise metrics.",
            "Species-wise results are genus-classification rates within species, not nine-class species classification.",
            "Domain D3/D4 estimates may be unstable due to small Test sample sizes.",
            "The model is fine-tuned from an AudioSet-pretrained AST checkpoint, not trained from scratch."
        ]
    }

    with (RESULT_DIR / "ast_metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    logging.info("Completed in %.2f hours.", (time.time() - start_time) / 3600)
    logging.info("Best model: %s", best_path)
    logging.info("Results: %s", RESULT_DIR)
    logging.info("Feature cache: %s", CACHE_DIR)


if __name__ == "__main__":
    main()
