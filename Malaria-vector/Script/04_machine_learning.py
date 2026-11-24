# =============================================================================
# PROJECT:
# Cross-Domain Acoustic Identification of Malaria Vectors
#
# SCRIPT:
# 04_machine_learning.py
#
# PURPOSE:
# Traditional Machine Learning using MFCC and engineered acoustic features
# with LightGBM.
#
# PRIMARY TASK:
# Three-class mosquito genus classification:
# Aedes vs Anopheles vs Culex
#
# SECONDARY TASK:
# Binary classification:
# Anopheles vs Non-Anopheles
#
# DATA:
# BioDCASE 2026 Cross-Domain Mosquito Species Classification Dataset
#
# IMPORTANT METHODOLOGICAL PRINCIPLES:
# 1. Preserve official Training, Validation and Test partitions.
# 2. Never use domain/species IDs as predictive features.
# 3. Use Validation for model selection and early stopping.
# 4. Use Test only for final evaluation.
# 5. Preserve original WAV files.
# 6. Standardize audio in memory only.
# 7. Save extracted features and checkpoints for reproducibility.
# =============================================================================


# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================

import os
import sys
import json
import time
import logging
import warnings
import platform

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import soundfile as sf

import librosa

from scipy.signal import resample_poly
from math import gcd

from tqdm import tqdm

from joblib import Parallel, delayed, dump

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from sklearn.preprocessing import label_binarize

from lightgbm import LGBMClassifier, early_stopping, log_evaluation


warnings.filterwarnings("ignore")


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

RANDOM_STATE = 42

# Audio configuration
TARGET_SAMPLE_RATE = 8000
TARGET_DURATION = 0.625
TARGET_SAMPLES = int(TARGET_SAMPLE_RATE * TARGET_DURATION)

# Feature configuration
N_MFCC = 20
N_FFT = 512
HOP_LENGTH = 128

# Processing configuration
BATCH_SIZE = 1000

CPU_COUNT = os.cpu_count() or 2

N_JOBS = max(1, min(4, CPU_COUNT - 1))

# LightGBM configuration
N_ESTIMATORS = 2000
EARLY_STOPPING_ROUNDS = 100

# Model configuration
MODEL_NAME = "LightGBM"

# Resume feature extraction if previous execution was interrupted
RESUME_FEATURE_EXTRACTION = True

# =============================================================================
# 3. DIRECTORY CONFIGURATION
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = SCRIPT_DIR.parent

PRO2_DIR = PROJECT_DIR.parent

DATASET_DIR = (
    PRO2_DIR
    / "Development_data"
    / "Development_data"
)

AUDIO_DIR = DATASET_DIR / "raw_audio"

METADATA_DIR = DATASET_DIR / "metadata"

FEATURE_DIR = (
    PROJECT_DIR
    / "data"
    / "features"
    / "classical_ml"
)

RESULT_DIR = (
    PROJECT_DIR
    / "result"
    / "classical_ml"
)

MODEL_DIR = RESULT_DIR / "models"

TABLE_DIR = RESULT_DIR / "tables"

FIGURE_DIR = RESULT_DIR / "figures"

LOG_DIR = RESULT_DIR / "logs"

for directory in [
    FEATURE_DIR,
    RESULT_DIR,
    MODEL_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 4. LOGGING
# =============================================================================

LOG_FILE = LOG_DIR / "machine_learning.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


# =============================================================================
# 5. REPRODUCIBILITY
# =============================================================================

np.random.seed(RANDOM_STATE)


# =============================================================================
# 6. SPECIES AND GENUS DEFINITIONS
# =============================================================================

SPECIES_TO_GENUS = {
    "Aedes aegypti": "Aedes",
    "Aedes albopictus": "Aedes",

    "Anopheles arabiensis": "Anopheles",
    "Anopheles dirus": "Anopheles",
    "Anopheles gambiae": "Anopheles",
    "Anopheles minimus": "Anopheles",
    "Anopheles stephensi": "Anopheles",

    "Culex pipiens": "Culex",
    "Culex quinquefasciatus": "Culex"
}

GENUS_CLASSES = [
    "Aedes",
    "Anopheles",
    "Culex"
]

BINARY_CLASSES = [
    "Non-Anopheles",
    "Anopheles"
]


# =============================================================================
# 7. FIND AUDIO MANIFEST
# =============================================================================

def locate_manifest():

    possible_locations = [
        PROJECT_DIR / "data" / "processed" / "audio_preprocessing",
        PROJECT_DIR / "data" / "processed",
        PROJECT_DIR / "data"
    ]

    for location in possible_locations:

        candidate = location / "audio_manifest.csv"

        if candidate.exists():
            return candidate

    # Fallback: search within processed directory
    processed_dir = PROJECT_DIR / "data" / "processed"

    if processed_dir.exists():

        matches = list(
            processed_dir.rglob("audio_manifest.csv")
        )

        if matches:
            return matches[0]

    raise FileNotFoundError(
        "audio_manifest.csv was not found. "
        "Check Script 03 output location."
    )


MANIFEST_PATH = locate_manifest()

logger.info(f"Project directory: {PROJECT_DIR}")
logger.info(f"Audio directory: {AUDIO_DIR}")
logger.info(f"Manifest: {MANIFEST_PATH}")


# =============================================================================
# 8. LOAD AUDIO MANIFEST
# =============================================================================

def load_manifest():

    logger.info("Loading audio manifest...")

    df = pd.read_csv(
        MANIFEST_PATH,
        encoding="utf-8-sig"
    )

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    required_columns = [
        "species",
        "genus",
        "domain",
        "split",
        "filename"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Required manifest columns missing: {missing}"
        )

    df["species"] = df["species"].astype(str).str.strip()

    df["genus"] = df["genus"].astype(str).str.strip()

    df["domain"] = df["domain"].astype(str).str.strip()

    df["split"] = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.capitalize()
    )

    df["filename"] = df["filename"].astype(str)

    # Verify species-genus mapping
    expected_genus = df["species"].map(SPECIES_TO_GENUS)

    mismatches = (
        expected_genus.notna()
        & (expected_genus != df["genus"])
    )

    if mismatches.any():

        raise ValueError(
            "Species-genus inconsistencies detected."
        )

    if expected_genus.isna().any():

        unknown = (
            df.loc[expected_genus.isna(), "species"]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Unknown species labels: {unknown}"
        )

    if df["filename"].duplicated().any():

        raise ValueError(
            "Duplicate audio filenames detected."
        )

    allowed_splits = {
        "Training",
        "Validation",
        "Test"
    }

    if not set(df["split"].unique()).issubset(allowed_splits):

        raise ValueError(
            "Unexpected split labels detected."
        )

    df["binary_target"] = np.where(
        df["genus"] == "Anopheles",
        "Anopheles",
        "Non-Anopheles"
    )

    logger.info(
        f"Manifest loaded: {len(df):,} recordings"
    )

    logger.info(
        "\n" + df["split"].value_counts().to_string()
    )

    return df


manifest = load_manifest()


# =============================================================================
# 9. AUDIO FILE RESOLUTION
# =============================================================================

def resolve_audio_path(row):

    filename = row["filename"]

    # Preferred location: known dataset audio directory
    candidate = AUDIO_DIR / filename

    if candidate.exists():
        return candidate

    # Fallback: original manifest path
    if "audio_path" in row.index:

        original_path = Path(
            str(row["audio_path"])
        )

        if original_path.exists():
            return original_path

    return None


manifest["resolved_audio_path"] = manifest.apply(
    resolve_audio_path,
    axis=1
)

missing_audio = (
    manifest["resolved_audio_path"].isna()
)

if missing_audio.any():

    missing_count = int(missing_audio.sum())

    raise FileNotFoundError(
        f"{missing_count:,} audio files could not be located. "
        "Check AUDIO_DIR and the extracted dataset."
    )

logger.info("All audio paths successfully resolved.")


# =============================================================================
# 10. FEATURE DEFINITIONS
# =============================================================================

def build_feature_names():

    names = []

    # MFCC means and standard deviations
    for i in range(N_MFCC):

        names.append(f"mfcc_{i+1}_mean")

        names.append(f"mfcc_{i+1}_std")

    # Delta MFCC means and standard deviations
    for i in range(N_MFCC):

        names.append(f"delta_mfcc_{i+1}_mean")

        names.append(f"delta_mfcc_{i+1}_std")

    spectral_features = [
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "spectral_flatness",
        "zero_crossing_rate",
        "rms_energy"
    ]

    for feature in spectral_features:

        names.append(f"{feature}_mean")

        names.append(f"{feature}_std")

    return names


FEATURE_NAMES = build_feature_names()

N_FEATURES = len(FEATURE_NAMES)

logger.info(
    f"Number of acoustic features: {N_FEATURES}"
)


# =============================================================================
# 11. AUDIO STANDARDIZATION
# =============================================================================

def standardize_audio(audio, original_sr):

    # Convert stereo/multichannel to mono if necessary
    if audio.ndim == 2:

        audio = np.mean(
            audio,
            axis=1
        )

    audio = np.asarray(
        audio,
        dtype=np.float32
    )

    # Remove non-finite values
    audio = np.nan_to_num(
        audio,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Resample to 8 kHz
    if original_sr != TARGET_SAMPLE_RATE:

        divisor = gcd(
            int(original_sr),
            TARGET_SAMPLE_RATE
        )

        up = TARGET_SAMPLE_RATE // divisor

        down = int(original_sr) // divisor

        audio = resample_poly(
            audio,
            up,
            down
        ).astype(np.float32)

    # Fixed duration: 0.625 seconds
    if len(audio) < TARGET_SAMPLES:

        padding = TARGET_SAMPLES - len(audio)

        left_padding = padding // 2

        right_padding = padding - left_padding

        audio = np.pad(
            audio,
            (left_padding, right_padding),
            mode="constant"
        )

    elif len(audio) > TARGET_SAMPLES:

        start = (
            len(audio) - TARGET_SAMPLES
        ) // 2

        audio = audio[
            start:start + TARGET_SAMPLES
        ]

    return audio


# =============================================================================
# 12. ACOUSTIC FEATURE EXTRACTION
# =============================================================================

def extract_acoustic_features(audio):

    features = []

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=TARGET_SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # MFCC first-order derivatives
    delta_mfcc = librosa.feature.delta(
        mfcc,
        order=1
    )

    for matrix in [
        mfcc,
        delta_mfcc
    ]:

        means = np.mean(
            matrix,
            axis=1
        )

        stds = np.std(
            matrix,
            axis=1
        )

        for mean, std in zip(means, stds):

            features.extend([
                mean,
                std
            ])

    # Spectral features
    feature_matrices = [

        librosa.feature.spectral_centroid(
            y=audio,
            sr=TARGET_SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        ),

        librosa.feature.spectral_bandwidth(
            y=audio,
            sr=TARGET_SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        ),

        librosa.feature.spectral_rolloff(
            y=audio,
            sr=TARGET_SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        ),

        librosa.feature.spectral_flatness(
            y=audio,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        ),

        librosa.feature.zero_crossing_rate(
            audio,
            frame_length=N_FFT,
            hop_length=HOP_LENGTH
        ),

        librosa.feature.rms(
            y=audio,
            frame_length=N_FFT,
            hop_length=HOP_LENGTH
        )
    ]

    for matrix in feature_matrices:

        matrix = np.asarray(matrix)

        features.extend([
            float(np.mean(matrix)),
            float(np.std(matrix))
        ])

    features = np.asarray(
        features,
        dtype=np.float32
    )

    if len(features) != N_FEATURES:

        raise ValueError(
            f"Expected {N_FEATURES} features, "
            f"obtained {len(features)}."
        )

    return np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


# =============================================================================
# 13. PROCESS ONE RECORDING
# =============================================================================

def process_one_recording(audio_path):

    try:

        audio, sample_rate = sf.read(
            audio_path,
            dtype="float32",
            always_2d=False
        )

        audio = standardize_audio(
            audio,
            sample_rate
        )

        features = extract_acoustic_features(
            audio
        )

        return features, "OK", ""

    except Exception as error:

        return (
            np.full(
                N_FEATURES,
                np.nan,
                dtype=np.float32
            ),
            "ERROR",
            str(error)
        )


# =============================================================================
# 14. FEATURE EXTRACTION CHECKPOINTS
# =============================================================================

FEATURE_MATRIX_PATH = (
    FEATURE_DIR / "feature_matrix.npy"
)

FEATURE_STATUS_PATH = (
    FEATURE_DIR / "feature_status.npy"
)

FEATURE_ERRORS_PATH = (
    TABLE_DIR / "feature_extraction_errors.csv"
)

FEATURE_METADATA_PATH = (
    FEATURE_DIR / "feature_manifest.csv"
)

N_RECORDINGS = len(manifest)


def initialize_feature_storage():

    if (
        RESUME_FEATURE_EXTRACTION
        and FEATURE_MATRIX_PATH.exists()
        and FEATURE_STATUS_PATH.exists()
    ):

        logger.info(
            "Existing feature extraction checkpoint found."
        )

        matrix = np.lib.format.open_memmap(
            FEATURE_MATRIX_PATH,
            mode="r+"
        )

        status = np.load(
            FEATURE_STATUS_PATH
        )

        if (
            matrix.shape != (N_RECORDINGS, N_FEATURES)
            or len(status) != N_RECORDINGS
        ):

            raise ValueError(
                "Existing checkpoint dimensions do not "
                "match the current manifest."
            )

        return matrix, status

    logger.info(
        "Initializing new feature extraction storage."
    )

    matrix = np.lib.format.open_memmap(
        FEATURE_MATRIX_PATH,
        mode="w+",
        dtype=np.float32,
        shape=(N_RECORDINGS, N_FEATURES)
    )

    matrix[:] = np.nan

    status = np.zeros(
        N_RECORDINGS,
        dtype=np.int8
    )

    np.save(
        FEATURE_STATUS_PATH,
        status
    )

    return matrix, status


# =============================================================================
# 15. RUN FEATURE EXTRACTION
# =============================================================================

def run_feature_extraction():

    logger.info("=" * 75)

    logger.info("STARTING ACOUSTIC FEATURE EXTRACTION")

    logger.info("=" * 75)

    start_time = time.time()

    matrix, status = initialize_feature_storage()

    errors = []

    pending_indices = np.where(
        status == 0
    )[0]

    logger.info(
        f"Total recordings: {N_RECORDINGS:,}"
    )

    logger.info(
        f"Already processed: {(status == 1).sum():,}"
    )

    logger.info(
        f"Remaining: {len(pending_indices):,}"
    )

    for batch_start in tqdm(
        range(
            0,
            len(pending_indices),
            BATCH_SIZE
        ),
        desc="Feature extraction"
    ):

        batch_indices = pending_indices[
            batch_start:batch_start + BATCH_SIZE
        ]

        batch_paths = [
            str(manifest.iloc[i]["resolved_audio_path"])
            for i in batch_indices
        ]

        results = Parallel(
            n_jobs=N_JOBS,
            prefer="threads"
        )(
            delayed(process_one_recording)(path)
            for path in batch_paths
        )

        for index, result in zip(
            batch_indices,
            results
        ):

            features, result_status, error_message = result

            if result_status == "OK":

                matrix[index, :] = features

                status[index] = 1

            else:

                status[index] = -1

                errors.append({
                    "manifest_index": int(index),
                    "filename": manifest.iloc[index]["filename"],
                    "error": error_message
                })

        # Checkpoint after every batch
        matrix.flush()

        np.save(
            FEATURE_STATUS_PATH,
            status
        )

    elapsed = time.time() - start_time

    successful = int(
        np.sum(status == 1)
    )

    failed = int(
        np.sum(status == -1)
    )

    if errors:

        pd.DataFrame(errors).to_csv(
            FEATURE_ERRORS_PATH,
            index=False
        )

    else:

        pd.DataFrame(
            columns=[
                "manifest_index",
                "filename",
                "error"
            ]
        ).to_csv(
            FEATURE_ERRORS_PATH,
            index=False
        )

    logger.info(
        f"Successful feature extraction: {successful:,}"
    )

    logger.info(
        f"Failed feature extraction: {failed:,}"
    )

    logger.info(
        f"Elapsed time: {elapsed / 3600:.2f} hours"
    )

    if successful == 0:

        raise RuntimeError(
            "No acoustic features were extracted."
        )

    if failed > 0:

        logger.warning(
            "Some recordings failed feature extraction. "
            "They will be excluded from model training."
        )

    # Save metadata
    manifest.to_csv(
        FEATURE_METADATA_PATH,
        index=False
    )

    # Save extraction summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_recordings": int(N_RECORDINGS),
        "successful_recordings": successful,
        "failed_recordings": failed,
        "feature_count": int(N_FEATURES),
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "target_duration_seconds": TARGET_DURATION,
        "target_samples": TARGET_SAMPLES,
        "mfcc_coefficients": N_MFCC,
        "fft_size": N_FFT,
        "hop_length": HOP_LENGTH,
        "parallel_jobs": N_JOBS,
        "batch_size": BATCH_SIZE,
        "elapsed_seconds": elapsed
    }

    with open(
        RESULT_DIR / "feature_extraction_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return matrix, status


# =============================================================================
# 16. EXTRACT FEATURES
# =============================================================================

feature_matrix, feature_status = run_feature_extraction()


# =============================================================================
# 17. PREPARE MODELING DATA
# =============================================================================

logger.info("=" * 75)

logger.info("PREPARING MODELING DATA")

logger.info("=" * 75)


valid_indices = np.where(
    feature_status == 1
)[0]

model_metadata = (
    manifest.iloc[valid_indices]
    .reset_index(drop=True)
)

X = np.asarray(
    feature_matrix[valid_indices],
    dtype=np.float32
)

# Primary target
y_genus = model_metadata[
    "genus"
].values

# Secondary target
y_binary = model_metadata[
    "binary_target"
].values

# Official partition labels
splits = model_metadata[
    "split"
].values

domains = model_metadata[
    "domain"
].values

species = model_metadata[
    "species"
].values


# Verify feature integrity
if not np.isfinite(X).all():

    raise ValueError(
        "Non-finite values found in the feature matrix."
    )


# Save final feature metadata
model_metadata.to_csv(
    FEATURE_DIR / "modeling_feature_manifest.csv",
    index=False
)


# =============================================================================
# 18. PARTITION DATA
# =============================================================================

train_mask = splits == "Training"

val_mask = splits == "Validation"

test_mask = splits == "Test"

if not train_mask.any():
    raise ValueError("Training partition is empty.")

if not val_mask.any():
    raise ValueError("Validation partition is empty.")

if not test_mask.any():
    raise ValueError("Test partition is empty.")

X_train = X[train_mask]
X_val = X[val_mask]
X_test = X[test_mask]

y_train_genus = y_genus[train_mask]
y_val_genus = y_genus[val_mask]
y_test_genus = y_genus[test_mask]

y_train_binary = y_binary[train_mask]
y_val_binary = y_binary[val_mask]
y_test_binary = y_binary[test_mask]

logger.info(
    f"Training: {len(X_train):,}"
)

logger.info(
    f"Validation: {len(X_val):,}"
)

logger.info(
    f"Test: {len(X_test):,}"
)


# =============================================================================
# 19. SAVE FEATURE DISTRIBUTION
# =============================================================================

feature_distribution = pd.DataFrame({
    "feature": FEATURE_NAMES,
    "mean": np.mean(X, axis=0),
    "std": np.std(X, axis=0),
    "minimum": np.min(X, axis=0),
    "maximum": np.max(X, axis=0)
})

feature_distribution.to_csv(
    TABLE_DIR / "feature_distribution.csv",
    index=False
)


# =============================================================================
# 20. LIGHTGBM MODEL FACTORY
# =============================================================================

def create_lightgbm_model():

    return LGBMClassifier(

        objective="multiclass",

        n_estimators=N_ESTIMATORS,

        learning_rate=0.05,

        num_leaves=31,

        max_depth=-1,

        min_child_samples=30,

        subsample=0.8,

        subsample_freq=1,

        colsample_bytree=0.8,

        reg_alpha=0.1,

        reg_lambda=1.0,

        class_weight="balanced",

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS,

        verbosity=-1
    )


# =============================================================================
# 21. METRIC CALCULATION
# =============================================================================

def calculate_metrics(y_true, y_pred, y_probability, classes):

    results = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    }

    # Multiclass ROC-AUC
    try:

        y_binary_matrix = label_binarize(
            y_true,
            classes=classes
        )

        results["roc_auc_ovr_macro"] = roc_auc_score(
            y_binary_matrix,
            y_probability,
            average="macro",
            multi_class="ovr"
        )

    except Exception:

        results["roc_auc_ovr_macro"] = np.nan

    return results


# =============================================================================
# 22. TRAIN PRIMARY MODEL
# =============================================================================

logger.info("=" * 75)

logger.info("TRAINING PRIMARY THREE-CLASS MODEL")

logger.info("=" * 75)


genus_model = create_lightgbm_model()

genus_model.set_params(
    objective="multiclass",
    num_class=3
)

genus_start = time.time()

genus_model.fit(

    X_train,

    y_train_genus,

    eval_set=[
        (X_val, y_val_genus)
    ],

    eval_metric="multi_logloss",

    callbacks=[
        early_stopping(
            EARLY_STOPPING_ROUNDS,
            verbose=True
        ),

        log_evaluation(
            period=100
        )
    ]
)

genus_training_time = (
    time.time() - genus_start
)

logger.info(
    f"Primary model training time: "
    f"{genus_training_time:.2f} seconds"
)

dump(
    genus_model,
    MODEL_DIR / "lightgbm_genus_model.joblib"
)


# =============================================================================
# 23. VALIDATION EVALUATION
# =============================================================================

val_genus_predictions = genus_model.predict(
    X_val
)

val_genus_probabilities = genus_model.predict_proba(
    X_val
)

genus_classes = list(
    genus_model.classes_
)

validation_genus_metrics = calculate_metrics(
    y_val_genus,
    val_genus_predictions,
    val_genus_probabilities,
    genus_classes
)


# =============================================================================
# 24. FINAL PRIMARY TEST EVALUATION
# =============================================================================

logger.info("=" * 75)

logger.info("FINAL PRIMARY TEST EVALUATION")

logger.info("=" * 75)


test_genus_predictions = genus_model.predict(
    X_test
)

test_genus_probabilities = genus_model.predict_proba(
    X_test
)

test_genus_metrics = calculate_metrics(
    y_test_genus,
    test_genus_predictions,
    test_genus_probabilities,
    genus_classes
)

test_genus_metrics["training_time_seconds"] = (
    genus_training_time
)

test_genus_metrics["best_iteration"] = int(
    genus_model.best_iteration_
)

logger.info(
    "\nPRIMARY TEST RESULTS\n"
    + json.dumps(
        test_genus_metrics,
        indent=4
    )
)


# =============================================================================
# 25. PRIMARY CLASSIFICATION REPORT
# =============================================================================

genus_report = classification_report(

    y_test_genus,

    test_genus_predictions,

    labels=GENUS_CLASSES,

    output_dict=True,

    zero_division=0
)

pd.DataFrame(
    genus_report
).transpose().to_csv(
    TABLE_DIR / "genus_classification_report.csv"
)


# =============================================================================
# 26. PRIMARY CONFUSION MATRIX
# =============================================================================

genus_cm = confusion_matrix(

    y_test_genus,

    test_genus_predictions,

    labels=GENUS_CLASSES
)

plt.figure(figsize=(8, 6))

sns.heatmap(

    genus_cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=GENUS_CLASSES,

    yticklabels=GENUS_CLASSES
)

plt.title(
    "LightGBM: Genus Classification Confusion Matrix"
)

plt.xlabel("Predicted genus")

plt.ylabel("Actual genus")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_genus_confusion_matrix.png",
    dpi=300
)

plt.close()


# =============================================================================
# 27. PRIMARY DOMAIN-WISE PERFORMANCE
# =============================================================================

domain_results = []

for domain in sorted(
    np.unique(domains[test_mask])
):

    domain_mask = (
        domains[test_mask] == domain
    )

    if domain_mask.sum() == 0:
        continue

    actual = y_test_genus[domain_mask]

    predicted = test_genus_predictions[domain_mask]

    result = {

        "domain": domain,

        "recording_count": int(
            domain_mask.sum()
        ),

        "accuracy": accuracy_score(
            actual,
            predicted
        ),

        "balanced_accuracy": balanced_accuracy_score(
            actual,
            predicted
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )
    }

    domain_results.append(result)


domain_results_df = pd.DataFrame(
    domain_results
)

domain_results_df.to_csv(
    TABLE_DIR / "genus_domain_performance.csv",
    index=False
)


# =============================================================================
# 28. SPECIES-WISE PERFORMANCE
# =============================================================================

species_results = []

for species_name in sorted(
    np.unique(species[test_mask])
):

    species_mask = (
        species[test_mask] == species_name
    )

    actual = y_test_genus[species_mask]

    predicted = test_genus_predictions[species_mask]

    species_results.append({

        "species": species_name,

        "genus": SPECIES_TO_GENUS[species_name],

        "recording_count": int(
            species_mask.sum()
        ),

        "accuracy": accuracy_score(
            actual,
            predicted
        ),

        "correct_predictions": int(
            np.sum(actual == predicted)
        ),

        "recall": recall_score(
            actual,
            predicted,
            labels=[SPECIES_TO_GENUS[species_name]],
            average="macro",
            zero_division=0
        )
    })


pd.DataFrame(
    species_results
).to_csv(
    TABLE_DIR / "genus_species_performance.csv",
    index=False
)


# =============================================================================
# 29. TRAIN SECONDARY BINARY MODEL
# =============================================================================

logger.info("=" * 75)

logger.info("TRAINING SECONDARY ANOPHELES CLASSIFIER")

logger.info("=" * 75)


binary_model = LGBMClassifier(

    objective="binary",

    n_estimators=N_ESTIMATORS,

    learning_rate=0.05,

    num_leaves=31,

    max_depth=-1,

    min_child_samples=30,

    subsample=0.8,

    subsample_freq=1,

    colsample_bytree=0.8,

    reg_alpha=0.1,

    reg_lambda=1.0,

    class_weight="balanced",

    random_state=RANDOM_STATE,

    n_jobs=N_JOBS,

    verbosity=-1
)


binary_start = time.time()

binary_model.fit(

    X_train,

    y_train_binary,

    eval_set=[
        (X_val, y_val_binary)
    ],

    eval_metric="binary_logloss",

    callbacks=[
        early_stopping(
            EARLY_STOPPING_ROUNDS,
            verbose=True
        ),

        log_evaluation(
            period=100
        )
    ]
)

binary_training_time = (
    time.time() - binary_start
)

dump(
    binary_model,
    MODEL_DIR / "lightgbm_anopheles_binary_model.joblib"
)


# =============================================================================
# 30. BINARY VALIDATION
# =============================================================================

val_binary_predictions = binary_model.predict(
    X_val
)

val_binary_probabilities = binary_model.predict_proba(
    X_val
)[:, 1]


# =============================================================================
# 31. BINARY TEST EVALUATION
# =============================================================================

test_binary_predictions = binary_model.predict(
    X_test
)

positive_class_index = list(binary_model.classes_).index(
    "Anopheles"
)

test_binary_probabilities = binary_model.predict_proba(
    X_test
)[:, positive_class_index]


binary_test_metrics = {

    "accuracy": accuracy_score(
        y_test_binary,
        test_binary_predictions
    ),

    "balanced_accuracy": balanced_accuracy_score(
        y_test_binary,
        test_binary_predictions
    ),

    "precision_macro": precision_score(
        y_test_binary,
        test_binary_predictions,
        average="macro",
        zero_division=0
    ),

    "recall_macro": recall_score(
        y_test_binary,
        test_binary_predictions,
        average="macro",
        zero_division=0
    ),

    "macro_f1": f1_score(
        y_test_binary,
        test_binary_predictions,
        average="macro",
        zero_division=0
    ),

    "anopheles_recall": recall_score(
        y_test_binary,
        test_binary_predictions,
        pos_label="Anopheles",
        zero_division=0
    ),

    "anopheles_precision": precision_score(
        y_test_binary,
        test_binary_predictions,
        pos_label="Anopheles",
        zero_division=0
    ),

    "anopheles_f1": f1_score(
        y_test_binary,
        test_binary_predictions,
        pos_label="Anopheles",
        zero_division=0
    ),

    "roc_auc": roc_auc_score(
        (y_test_binary == "Anopheles").astype(int),
        test_binary_probabilities
    ),

    "pr_auc": average_precision_score(
        (y_test_binary == "Anopheles").astype(int),
        test_binary_probabilities
    ),

    "training_time_seconds": binary_training_time,

    "best_iteration": int(
        binary_model.best_iteration_
    )
}


logger.info(
    "\nBINARY TEST RESULTS\n"
    + json.dumps(
        binary_test_metrics,
        indent=4
    )
)


# =============================================================================
# 32. BINARY CLASSIFICATION REPORT
# =============================================================================

binary_report = classification_report(

    y_test_binary,

    test_binary_predictions,

    labels=BINARY_CLASSES,

    output_dict=True,

    zero_division=0
)

pd.DataFrame(
    binary_report
).transpose().to_csv(
    TABLE_DIR / "anopheles_classification_report.csv"
)


# =============================================================================
# 33. BINARY CONFUSION MATRIX
# =============================================================================

binary_cm = confusion_matrix(

    y_test_binary,

    test_binary_predictions,

    labels=BINARY_CLASSES
)

plt.figure(figsize=(7, 6))

sns.heatmap(

    binary_cm,

    annot=True,

    fmt="d",

    cmap="Greens",

    xticklabels=BINARY_CLASSES,

    yticklabels=BINARY_CLASSES
)

plt.title(
    "LightGBM: Anopheles vs Non-Anopheles"
)

plt.xlabel("Predicted class")

plt.ylabel("Actual class")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_anopheles_confusion_matrix.png",
    dpi=300
)

plt.close()


# =============================================================================
# 34. ANOPHELES RECALL BY DOMAIN
# =============================================================================

binary_domain_results = []

for domain in sorted(
    np.unique(domains[test_mask])
):

    domain_mask = (
        domains[test_mask] == domain
    )

    actual = y_test_binary[domain_mask]

    predicted = test_binary_predictions[domain_mask]

    result = {

        "domain": domain,

        "recording_count": int(
            domain_mask.sum()
        ),

        "anopheles_count": int(
            np.sum(actual == "Anopheles")
        ),

        "anopheles_recall": recall_score(

            actual,

            predicted,

            pos_label="Anopheles",

            zero_division=0
        ),

        "macro_f1": f1_score(

            actual,

            predicted,

            average="macro",

            zero_division=0
        )
    }

    binary_domain_results.append(result)


pd.DataFrame(
    binary_domain_results
).to_csv(
    TABLE_DIR / "anopheles_domain_performance.csv",
    index=False
)


# =============================================================================
# 35. FEATURE IMPORTANCE
# =============================================================================

def save_feature_importance(model, filename, title):

    importance = pd.DataFrame({

        "feature": FEATURE_NAMES,

        "importance": model.feature_importances_

    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        TABLE_DIR / filename,
        index=False
    )

    top = importance.head(20).sort_values(
        "importance"
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        top["feature"],
        top["importance"]
    )

    plt.title(title)

    plt.xlabel("Feature importance")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename.replace(".csv", ".png"),
        dpi=300
    )

    plt.close()


save_feature_importance(

    genus_model,

    "genus_feature_importance.csv",

    "LightGBM: Top 20 Genus Classification Features"
)


save_feature_importance(

    binary_model,

    "anopheles_feature_importance.csv",

    "LightGBM: Top 20 Anopheles Classification Features"
)


# =============================================================================
# 36. SAVE MODEL PERFORMANCE SUMMARY
# =============================================================================

performance_summary = {

    "project": (
        "Cross-Domain Acoustic Identification "
        "of Malaria Vectors"
    ),

    "script": "04_machine_learning.py",

    "model": MODEL_NAME,

    "execution_timestamp": datetime.now().isoformat(),

    "dataset": {

        "total_manifest_recordings": int(
            len(manifest)
        ),

        "successful_feature_recordings": int(
            len(valid_indices)
        ),

        "training_recordings": int(
            train_mask.sum()
        ),

        "validation_recordings": int(
            val_mask.sum()
        ),

        "test_recordings": int(
            test_mask.sum()
        )
    },

    "audio_configuration": {

        "sample_rate": TARGET_SAMPLE_RATE,

        "duration_seconds": TARGET_DURATION,

        "samples": TARGET_SAMPLES,

        "resampling": "In-memory resampling",

        "short_recordings": "Zero-padding",

        "long_recordings": "Deterministic center cropping"
    },

    "feature_configuration": {

        "feature_count": N_FEATURES,

        "mfcc_coefficients": N_MFCC,

        "fft_size": N_FFT,

        "hop_length": HOP_LENGTH,

        "feature_names": FEATURE_NAMES
    },

    "primary_genus_model": {

        "validation_metrics": validation_genus_metrics,

        "test_metrics": test_genus_metrics,

        "classes": genus_classes
    },

    "secondary_binary_model": {

        "test_metrics": binary_test_metrics,

        "positive_class": "Anopheles",

        "negative_class": "Non-Anopheles"
    },

    "methodological_notes": [

        "Official dataset partitions were preserved.",

        "Validation was used for early stopping.",

        "Test was used for final evaluation.",

        "Domain IDs were excluded from predictive features.",

        "Species IDs were excluded from predictive features.",

        "Original audio files were not modified.",

        "Features were extracted from standardized audio."
    ]
}


with open(
    RESULT_DIR / "machine_learning_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        performance_summary,
        file,
        indent=4
    )


# =============================================================================
# 37. SAVE MODEL PERFORMANCE TABLE
# =============================================================================

performance_table = pd.DataFrame([

    {
        "model": "LightGBM - Genus",
        **test_genus_metrics
    },

    {
        "model": "LightGBM - Anopheles Binary",
        **binary_test_metrics
    }

])

performance_table.to_csv(
    TABLE_DIR / "model_performance_summary.csv",
    index=False
)


# =============================================================================
# 38. SAVE TEST PREDICTIONS
# =============================================================================

prediction_output = model_metadata.loc[
    test_mask,
    [
        "filename",
        "species",
        "genus",
        "domain",
        "split"
    ]
].copy()

prediction_output["predicted_genus"] = (
    test_genus_predictions
)

prediction_output["predicted_binary"] = (
    test_binary_predictions
)

prediction_output["anopheles_probability"] = (
    test_binary_probabilities
)

for i, class_name in enumerate(genus_classes):

    prediction_output[
        f"probability_{class_name.lower()}"
    ] = test_genus_probabilities[:, i]


prediction_output.to_csv(
    TABLE_DIR / "test_predictions.csv",
    index=False
)


# =============================================================================
# 39. EXECUTION METADATA
# =============================================================================

execution_metadata = {

    "execution_timestamp": datetime.now().isoformat(),

    "python_version": sys.version,

    "platform": platform.platform(),

    "processor_count": CPU_COUNT,

    "parallel_jobs": N_JOBS,

    "random_state": RANDOM_STATE,

    "dataset_records": int(len(manifest)),

    "successful_features": int(len(valid_indices)),

    "feature_count": N_FEATURES,

    "target_sample_rate": TARGET_SAMPLE_RATE,

    "target_duration": TARGET_DURATION,

    "batch_size": BATCH_SIZE

}


with open(
    RESULT_DIR / "execution_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        execution_metadata,
        file,
        indent=4
    )


# =============================================================================
# 40. FINAL REPORT
# =============================================================================

logger.info("=" * 75)

logger.info("SCRIPT 04 COMPLETED SUCCESSFULLY")

logger.info("=" * 75)

logger.info(
    f"Feature records: {len(valid_indices):,}"
)

logger.info(
    f"Feature dimensions: {N_FEATURES}"
)

logger.info(
    f"Primary test macro-F1: "
    f"{test_genus_metrics['macro_f1']:.4f}"
)

logger.info(
    f"Primary test balanced accuracy: "
    f"{test_genus_metrics['balanced_accuracy']:.4f}"
)

logger.info(
    f"Binary Anopheles recall: "
    f"{binary_test_metrics['anopheles_recall']:.4f}"
)

logger.info(
    f"Binary Anopheles PR-AUC: "
    f"{binary_test_metrics['pr_auc']:.4f}"
)

logger.info(
    f"Results directory: {RESULT_DIR}"
)

logger.info(
    "Original audio files remain unchanged."
)

logger.info("=" * 75)