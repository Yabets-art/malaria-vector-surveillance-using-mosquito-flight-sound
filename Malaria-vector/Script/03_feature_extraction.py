"""
===============================================================================
PROJECT:
Cross-Domain Acoustic Identification of Malaria Vectors

SCRIPT:
03_audio_preprocessing.py

PURPOSE:
Full audio-level quality assessment and non-destructive preprocessing
of the BioDCASE 2026 mosquito acoustic dataset.

INPUT:
    result/dataset_inspection/tables/audio_inventory_with_splits.csv

    Original WAV recordings:
    Development_data/Development_data/raw_audio/

OUTPUT:
    data/processed/audio_preprocessing/

    1. audio_manifest.csv
    2. audio_quality_summary.json
    3. audio_quality_by_species.csv
    4. audio_quality_by_genus.csv
    5. audio_quality_by_domain.csv
    6. audio_quality_by_split.csv
    7. audio_validation_errors.csv
    8. duration_distribution.png
    9. duration_by_species.png
    10. duration_by_domain.png
    11. sample_rate_distribution.png
    12. audio_quality.log

IMPORTANT:
    - Original WAV files are never modified.
    - Official data partitions are preserved.
    - No test data is used for model tuning.
    - No arbitrary padding or truncation is applied.
    - Duration statistics are calculated before choosing model input length.

===============================================================================
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf


# =============================================================================
# 1. PROJECT CONFIGURATION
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

INSPECTION_DIR = (
    PROJECT_DIR
    / "result"
    / "dataset_inspection"
)

INVENTORY_FILE = (
    INSPECTION_DIR
    / "tables"
    / "audio_inventory_with_splits.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "audio_preprocessing"
)

FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
LOG_DIR = OUTPUT_DIR / "logs"

for directory in [
    OUTPUT_DIR,
    FIGURE_DIR,
    TABLE_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# Expected dataset characteristics from initial inspection.
# These are used as reference checks, not assumptions about every file.

EXPECTED_TOTAL_RECORDINGS = 271380

EXPECTED_SAMPLE_RATE = 8000

EXPECTED_CHANNELS = 1

EXPECTED_SPLITS = [
    "Training",
    "Validation",
    "Test",
]

EXPECTED_DOMAINS = [
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
]

EXPECTED_GENERA = [
    "Aedes",
    "Anopheles",
    "Culex",
]

EXPECTED_SPECIES = [
    "Aedes aegypti",
    "Aedes albopictus",
    "Culex quinquefasciatus",
    "Anopheles gambiae",
    "Anopheles arabiensis",
    "Anopheles dirus",
    "Culex pipiens",
    "Anopheles minimus",
    "Anopheles stephensi",
]


# =============================================================================
# 2. LOGGING
# =============================================================================

log_file = LOG_DIR / "audio_quality.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            log_file,
            mode="w",
            encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger(__name__)


# =============================================================================
# 3. HELPER FUNCTIONS
# =============================================================================

def find_column(df, candidates):
    """Find a column using alternative possible names."""

    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for candidate in candidates:

        key = candidate.lower().replace(" ", "_")

        if key in normalized:
            return normalized[key]

    return None


def save_csv(df, filename):

    path = TABLE_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    logger.info("Saved: %s", path)

    return path


def save_figure(filename):

    path = FIGURE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    logger.info("Saved figure: %s", path)


def safe_int(value):

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_split(value):

    mapping = {
        "train": "Training",
        "training": "Training",
        "val": "Validation",
        "valid": "Validation",
        "validation": "Validation",
        "test": "Test",
        "testing": "Test",
    }

    return mapping.get(
        str(value).strip().lower()
    )


# =============================================================================
# 4. LOAD OFFICIAL INVENTORY
# =============================================================================

def load_inventory():

    logger.info("=" * 75)
    logger.info("STEP 1: LOADING OFFICIAL AUDIO INVENTORY")
    logger.info("=" * 75)

    if not INVENTORY_FILE.exists():

        raise FileNotFoundError(
            f"Inventory file not found:\n{INVENTORY_FILE}"
        )

    if not AUDIO_DIR.exists():

        raise FileNotFoundError(
            f"Original audio directory not found:\n{AUDIO_DIR}"
        )

    df = pd.read_csv(
        INVENTORY_FILE
    )

    df.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in df.columns
    ]

    logger.info(
        "Inventory rows: %s",
        f"{len(df):,}"
    )

    # Resolve required columns.
    species_col = find_column(
        df,
        ["species", "species_name"]
    )

    genus_col = find_column(
        df,
        ["genus", "mosquito_genus"]
    )

    domain_col = find_column(
        df,
        ["domain", "recording_domain"]
    )

    split_col = find_column(
        df,
        ["split", "dataset_split", "partition"]
    )

    filename_col = find_column(
        df,
        ["filename", "file_name", "audio_filename", "name"]
    )

    path_col = find_column(
        df,
        [
            "filepath",
            "file_path",
            "audio_path",
            "path",
            "full_path",
        ]
    )

    if filename_col is None and path_col is None:

        raise ValueError(
            "Inventory must contain a filename or file path column."
        )

    required_columns = {
        "species": species_col,
        "genus": genus_col,
        "domain": domain_col,
        "split": split_col,
    }

    missing = [
        name
        for name, column in required_columns.items()
        if column is None
    ]

    if missing:

        raise ValueError(
            f"Missing required inventory columns: {missing}"
        )

    # Create standardized manifest.
    manifest = pd.DataFrame()

    manifest["species"] = (
        df[species_col]
        .astype(str)
        .str.strip()
    )

    manifest["genus"] = (
        df[genus_col]
        .astype(str)
        .str.strip()
    )

    manifest["domain"] = (
        df[domain_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    manifest["split"] = (
        df[split_col]
        .apply(normalize_split)
    )

    # Filename
    if filename_col is not None:

        manifest["filename"] = (
            df[filename_col]
            .astype(str)
            .apply(lambda x: Path(x).name)
        )

    else:

        manifest["filename"] = (
            df[path_col]
            .astype(str)
            .apply(lambda x: Path(x).name)
        )

    # Resolve audio paths.
    # Prefer existing paths, otherwise reconstruct from filename.

    audio_paths = []

    for i, row in df.iterrows():

        candidate = None

        if path_col is not None:

            raw_path = str(row[path_col]).strip()

            if raw_path and raw_path.lower() != "nan":

                candidate = Path(raw_path)

                if candidate.exists():

                    audio_paths.append(
                        str(candidate.resolve())
                    )

                    continue
    for position, (_, row) in enumerate(df.iterrows()):
        reconstructed = (
        AUDIO_DIR
        / manifest.iloc[position]["filename"]
    )

        audio_paths.append(
            str(reconstructed.resolve())
        )

    manifest["audio_path"] = audio_paths

    # Remove invalid split assignments.
    invalid_split = manifest["split"].isna()

    if invalid_split.any():

        raise ValueError(
            f"{invalid_split.sum()} recordings have invalid split labels."
        )

    # Validate filenames.
    filename_pattern = re.compile(
        r"^S_(\d+)_D_(\d+)_(\d+)\.wav$",
        flags=re.IGNORECASE
    )

    extracted = manifest["filename"].str.extract(
        filename_pattern
    )

    manifest["species_id"] = pd.to_numeric(
        extracted[0],
        errors="coerce"
    )

    manifest["domain_id"] = pd.to_numeric(
        extracted[1],
        errors="coerce"
    )

    manifest["clip_index"] = pd.to_numeric(
        extracted[2],
        errors="coerce"
    )

    invalid_names = manifest["species_id"].isna()

    if invalid_names.any():

        logger.warning(
            "%s filenames do not match the expected naming pattern.",
            invalid_names.sum()
        )

    # Check duplicate filenames.
    duplicate_count = int(
        manifest["filename"].duplicated().sum()
    )

    if duplicate_count > 0:

        logger.warning(
            "Duplicate filenames detected: %s",
            duplicate_count
        )

    # Check metadata labels.
    if not manifest["genus"].isin(EXPECTED_GENERA).all():

        raise ValueError(
            "Unexpected genus labels were detected."
        )

    if not manifest["domain"].isin(EXPECTED_DOMAINS).all():

        raise ValueError(
            "Unexpected domain labels were detected."
        )

    if not manifest["species"].isin(EXPECTED_SPECIES).all():

        raise ValueError(
            "Unexpected species labels were detected."
        )

    logger.info(
        "Official inventory successfully loaded."
    )

    return manifest


# =============================================================================
# 5. FULL AUDIO HEADER INSPECTION
# =============================================================================

def inspect_audio_file(row):

    path = Path(row["audio_path"])

    result = {
        "filename": row["filename"],
        "audio_path": row["audio_path"],
        "status": "OK",
        "error_message": None,
        "audio_format": None,
        "subtype": None,
        "sample_rate": None,
        "channels": None,
        "frames": None,
        "duration_seconds": None,
        "file_size_mb": None,
    }

    try:

        if not path.exists():

            result["status"] = "MISSING_FILE"

            result["error_message"] = (
                "Audio file does not exist."
            )

            return result

        info = sf.info(
            str(path)
        )

        result["audio_format"] = info.format

        result["subtype"] = info.subtype

        result["sample_rate"] = safe_int(
            info.samplerate
        )

        result["channels"] = safe_int(
            info.channels
        )

        result["frames"] = safe_int(
            info.frames
        )

        if info.samplerate > 0:

            result["duration_seconds"] = (
                info.frames / info.samplerate
            )

        result["file_size_mb"] = (
            path.stat().st_size / (1024 ** 2)
        )

        # Basic validity checks.
        if info.frames <= 0:

            result["status"] = "INVALID_FRAMES"

            result["error_message"] = (
                "Audio contains zero or negative frames."
            )

        elif info.samplerate <= 0:

            result["status"] = "INVALID_SAMPLE_RATE"

            result["error_message"] = (
                "Invalid sample rate."
            )

        elif info.channels <= 0:

            result["status"] = "INVALID_CHANNELS"

            result["error_message"] = (
                "Invalid channel count."
            )

        elif info.format != "WAV":

            result["status"] = "UNEXPECTED_FORMAT"

            result["error_message"] = (
                f"Expected WAV; found {info.format}."
            )

    except Exception as error:

        result["status"] = "UNREADABLE"

        result["error_message"] = str(error)

    return result


def inspect_all_audio(manifest):

    logger.info("=" * 75)
    logger.info("STEP 2: FULL AUDIO HEADER INSPECTION")
    logger.info("=" * 75)

    total = len(manifest)

    logger.info(
        "Inspecting %s audio recordings.",
        f"{total:,}"
    )

    results = []

    start_time = time.time()

    for position, (_, row) in enumerate(
        manifest.iterrows(),
        start=1
    ):

        results.append(
            inspect_audio_file(row)
        )

        if position % 10000 == 0:

            elapsed = time.time() - start_time

            logger.info(
                "Progress: %s / %s (%.1f%%) | %.1f seconds",
                f"{position:,}",
                f"{total:,}",
                position / total * 100,
                elapsed
            )

    audio_info = pd.DataFrame(results)

    logger.info(
        "Full audio inspection completed."
    )

    return audio_info


# =============================================================================
# 6. CREATE STANDARDIZED AUDIO MANIFEST
# =============================================================================

def create_audio_manifest(manifest, audio_info):

    logger.info("=" * 75)
    logger.info("STEP 3: CREATING STANDARDIZED AUDIO MANIFEST")
    logger.info("=" * 75)

    result = pd.concat(
        [
            manifest.reset_index(drop=True),
            audio_info.drop(
                columns=[
                    "filename",
                    "audio_path",
                ]
            ).reset_index(drop=True),
        ],
        axis=1
    )

    # Reference sample-rate flag.
    result["expected_sample_rate"] = (
        result["sample_rate"] == EXPECTED_SAMPLE_RATE
    )

    result["expected_channels"] = (
        result["channels"] == EXPECTED_CHANNELS
    )

    result["valid_audio"] = (
        result["status"] == "OK"
    )

    # Duration category for descriptive inspection only.
    result["duration_category"] = pd.cut(
        result["duration_seconds"],
        bins=[
            0,
            0.5,
            0.75,
            1.0,
            1.5,
            2.0,
            np.inf,
        ],
        labels=[
            "<=0.5s",
            "0.5-0.75s",
            "0.75-1.0s",
            "1.0-1.5s",
            "1.5-2.0s",
            ">2.0s",
        ],
        include_lowest=True
    )

    output_file = (
        OUTPUT_DIR
        / "audio_manifest.csv"
    )

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    logger.info(
        "Saved standardized manifest: %s",
        output_file
    )

    return result


# =============================================================================
# 7. QUALITY SUMMARY
# =============================================================================

def calculate_quality_summary(df):

    logger.info("=" * 75)
    logger.info("STEP 4: AUDIO QUALITY SUMMARY")
    logger.info("=" * 75)

    valid = df[
        df["valid_audio"]
    ].copy()

    durations = valid[
        "duration_seconds"
    ].dropna()

    summary = {
        "audit_timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),

        "total_inventory_records": int(len(df)),

        "expected_total_recordings": EXPECTED_TOTAL_RECORDINGS,

        "total_matches_expected": (
            len(df) == EXPECTED_TOTAL_RECORDINGS
        ),

        "valid_audio_files": int(
            df["valid_audio"].sum()
        ),

        "invalid_audio_files": int(
            (~df["valid_audio"]).sum()
        ),

        "missing_audio_files": int(
            (df["status"] == "MISSING_FILE").sum()
        ),

        "unreadable_audio_files": int(
            (df["status"] == "UNREADABLE").sum()
        ),

        "sample_rate_distribution": {
            str(key): int(value)
            for key, value in
            valid["sample_rate"].value_counts().items()
        },

        "channel_distribution": {
            str(key): int(value)
            for key, value in
            valid["channels"].value_counts().items()
        },

        "format_distribution": {
            str(key): int(value)
            for key, value in
            valid["audio_format"].value_counts().items()
        },

        "subtype_distribution": {
            str(key): int(value)
            for key, value in
            valid["subtype"].value_counts().items()
        },

        "expected_sample_rate_count": int(
            df["expected_sample_rate"].sum()
        ),

        "expected_channel_count": int(
            df["expected_channels"].sum()
        ),

        "duration_statistics": {},

        "file_size_statistics_mb": {},

        "status_distribution": {
            str(key): int(value)
            for key, value in
            df["status"].value_counts().items()
        },
    }

    if len(durations) > 0:

        summary["duration_statistics"] = {
            "count": int(durations.count()),
            "mean": float(durations.mean()),
            "std": float(durations.std()),
            "minimum": float(durations.min()),
            "maximum": float(durations.max()),
            "median": float(durations.median()),
            "q01": float(durations.quantile(0.01)),
            "q05": float(durations.quantile(0.05)),
            "q10": float(durations.quantile(0.10)),
            "q25": float(durations.quantile(0.25)),
            "q75": float(durations.quantile(0.75)),
            "q90": float(durations.quantile(0.90)),
            "q95": float(durations.quantile(0.95)),
            "q99": float(durations.quantile(0.99)),
        }

        sizes = valid[
            "file_size_mb"
        ].dropna()

        if len(sizes) > 0:

            summary["file_size_statistics_mb"] = {
                "mean": float(sizes.mean()),
                "median": float(sizes.median()),
                "minimum": float(sizes.min()),
                "maximum": float(sizes.max()),
            }

    return summary


# =============================================================================
# 8. GROUPED AUDIO QUALITY TABLES
# =============================================================================

def grouped_quality_table(
    df,
    group_column
):

    valid = df[
        df["valid_audio"]
    ].copy()

    grouped = (
        valid.groupby(
            group_column,
            observed=True
        )
        .agg(
            recording_count=("filename", "count"),

            mean_duration=(
                "duration_seconds",
                "mean"
            ),

            median_duration=(
                "duration_seconds",
                "median"
            ),

            min_duration=(
                "duration_seconds",
                "min"
            ),

            max_duration=(
                "duration_seconds",
                "max"
            ),

            mean_sample_rate=(
                "sample_rate",
                "mean"
            ),

            mean_channels=(
                "channels",
                "mean"
            ),

            mean_file_size_mb=(
                "file_size_mb",
                "mean"
            ),
        )
        .reset_index()
    )

    return grouped


def generate_grouped_tables(df):

    logger.info("=" * 75)
    logger.info("STEP 5: GROUPED AUDIO QUALITY TABLES")
    logger.info("=" * 75)

    groups = [
        ("species", "audio_quality_by_species.csv"),
        ("genus", "audio_quality_by_genus.csv"),
        ("domain", "audio_quality_by_domain.csv"),
        ("split", "audio_quality_by_split.csv"),
    ]

    for group_column, filename in groups:

        table = grouped_quality_table(
            df,
            group_column
        )

        save_csv(
            table,
            filename
        )


# =============================================================================
# 9. AUDIO VALIDATION ERRORS
# =============================================================================

def generate_error_table(df):

    logger.info("=" * 75)
    logger.info("STEP 6: AUDIO VALIDATION ERRORS")
    logger.info("=" * 75)

    errors = df[
        (df["status"] != "OK")
        | (~df["expected_sample_rate"])
        | (~df["expected_channels"])
    ].copy()

    save_csv(
        errors,
        "audio_validation_errors.csv"
    )

    logger.info(
        "Recordings requiring attention: %s",
        f"{len(errors):,}"
    )

    return errors


# =============================================================================
# 10. VISUALIZATIONS
# =============================================================================

def generate_visualizations(df):

    logger.info("=" * 75)
    logger.info("STEP 7: GENERATING AUDIO QUALITY FIGURES")
    logger.info("=" * 75)

    valid = df[
        df["valid_audio"]
    ].copy()

    # -------------------------------------------------------
    # Figure 1: Overall duration distribution
    # -------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.hist(
        valid["duration_seconds"].dropna(),
        bins=50,
        edgecolor="black"
    )

    plt.title(
        "Distribution of Audio Recording Durations"
    )

    plt.xlabel("Duration (seconds)")
    plt.ylabel("Number of Recordings")

    save_figure(
        "01_duration_distribution.png"
    )

    # -------------------------------------------------------
    # Figure 2: Duration by species
    # -------------------------------------------------------

    plt.figure(figsize=(13, 7))

    species_order = EXPECTED_SPECIES

    duration_data = [
        valid.loc[
            valid["species"] == species,
            "duration_seconds"
        ].dropna()
        for species in species_order
    ]

    plt.boxplot(
        duration_data,
        tick_labels=species_order,
        showfliers=False
    )

    plt.title(
        "Audio Duration Distribution by Mosquito Species"
    )

    plt.xlabel("Species")
    plt.ylabel("Duration (seconds)")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    save_figure(
        "02_duration_by_species.png"
    )

    # -------------------------------------------------------
    # Figure 3: Duration by domain
    # -------------------------------------------------------

    plt.figure(figsize=(10, 6))

    domain_data = [
        valid.loc[
            valid["domain"] == domain,
            "duration_seconds"
        ].dropna()
        for domain in EXPECTED_DOMAINS
    ]

    plt.boxplot(
        domain_data,
        tick_labels=EXPECTED_DOMAINS,
        showfliers=False
    )

    plt.title(
        "Audio Duration Distribution by Recording Domain"
    )

    plt.xlabel("Recording Domain")
    plt.ylabel("Duration (seconds)")

    save_figure(
        "03_duration_by_domain.png"
    )

    # -------------------------------------------------------
    # Figure 4: Sample-rate distribution
    # -------------------------------------------------------

    sample_rates = (
        valid["sample_rate"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        sample_rates.index.astype(str),
        sample_rates.values
    )

    plt.title(
        "Audio Sample Rate Distribution"
    )

    plt.xlabel("Sample Rate (Hz)")
    plt.ylabel("Number of Recordings")

    save_figure(
        "04_sample_rate_distribution.png"
    )

    # -------------------------------------------------------
    # Figure 5: Duration distribution by split
    # -------------------------------------------------------

    plt.figure(figsize=(10, 6))

    split_data = [
        valid.loc[
            valid["split"] == split,
            "duration_seconds"
        ].dropna()
        for split in EXPECTED_SPLITS
    ]

    plt.boxplot(
        split_data,
        tick_labels=EXPECTED_SPLITS,
        showfliers=False
    )

    plt.title(
        "Audio Duration Distribution by Official Split"
    )

    plt.xlabel("Dataset Split")
    plt.ylabel("Duration (seconds)")

    save_figure(
        "05_duration_by_split.png"
    )


# =============================================================================
# 11. FINAL QUALITY ASSESSMENT
# =============================================================================

def generate_final_report(
    df,
    summary,
    errors
):

    logger.info("=" * 75)
    logger.info("STEP 8: FINAL AUDIO QUALITY ASSESSMENT")
    logger.info("=" * 75)

    valid_count = summary["valid_audio_files"]

    total_count = summary["total_inventory_records"]

    validity_percentage = (
        valid_count / total_count * 100
        if total_count > 0
        else 0
    )

    summary["valid_audio_percentage"] = float(
        validity_percentage
    )

    summary["invalid_audio_percentage"] = float(
        100 - validity_percentage
    )

    summary["all_recordings_readable"] = (
        summary["invalid_audio_files"] == 0
    )

    summary["all_recordings_have_expected_sample_rate"] = (
        summary["expected_sample_rate_count"] == total_count
    )

    summary["all_recordings_have_expected_channels"] = (
        summary["expected_channel_count"] == total_count
    )

    summary["quality_assessment"] = (
        "PASS"
        if (
            summary["all_recordings_readable"]
            and summary["total_matches_expected"]
        )
        else "REVIEW_REQUIRED"
    )

    summary["preprocessing_decisions"] = {
        "original_audio_modified": False,
        "physical_resampling_performed": False,
        "physical_padding_performed": False,
        "physical_truncation_performed": False,
        "official_partitions_preserved": True,
        "fixed_duration_selected": False,
        "reason": (
            "The full duration distribution must be reviewed before "
            "selecting a fixed model input length."
        ),
    }

    output_json = (
        OUTPUT_DIR
        / "audio_quality_summary.json"
    )

    with open(
        output_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Create a compact quality checklist.
    checks = [
        {
            "check": "Total inventory count matches expected dataset size",
            "result": summary["total_matches_expected"],
        },
        {
            "check": "All audio files readable",
            "result": summary["all_recordings_readable"],
        },
        {
            "check": "All recordings use expected 8 kHz sample rate",
            "result": summary[
                "all_recordings_have_expected_sample_rate"
            ],
        },
        {
            "check": "All recordings are mono",
            "result": summary[
                "all_recordings_have_expected_channels"
            ],
        },
        {
            "check": "Official partitions preserved",
            "result": True,
        },
        {
            "check": "Original recordings modified",
            "result": False,
        },
    ]

    save_csv(
        pd.DataFrame(checks),
        "audio_quality_checklist.csv"
    )

    logger.info(
        "Audio quality assessment: %s",
        summary["quality_assessment"]
    )

    logger.info(
        "Valid recordings: %s (%.2f%%)",
        f"{valid_count:,}",
        validity_percentage
    )

    logger.info(
        "Invalid recordings: %s",
        f"{summary['invalid_audio_files']:,}"
    )

    logger.info(
        "Duration statistics: %s",
        summary["duration_statistics"]
    )

    return summary


# =============================================================================
# 12. MAIN
# =============================================================================

def main():

    start = datetime.now()

    logger.info("=" * 80)
    logger.info("STARTING SCRIPT 03: AUDIO PREPROCESSING AND QUALITY ASSESSMENT")
    logger.info("=" * 80)

    try:

        # 1. Load official inventory
        manifest = load_inventory()

        # 2. Inspect every WAV header
        audio_info = inspect_all_audio(
            manifest
        )

        # 3. Create standardized manifest
        processed_manifest = create_audio_manifest(
            manifest,
            audio_info
        )

        # 4. Calculate quality summary
        summary = calculate_quality_summary(
            processed_manifest
        )

        # 5. Generate grouped tables
        generate_grouped_tables(
            processed_manifest
        )

        # 6. Identify validation issues
        errors = generate_error_table(
            processed_manifest
        )

        # 7. Generate figures
        generate_visualizations(
            processed_manifest
        )

        # 8. Generate final report
        summary = generate_final_report(
            processed_manifest,
            summary,
            errors
        )

        # Execution metadata
        execution = {
            "script": Path(__file__).name,
            "start_time": start.isoformat(),
            "end_time": datetime.now().isoformat(),
            "duration_seconds": (
                datetime.now() - start
            ).total_seconds(),
            "status": "SUCCESS",
        }

        with open(
            OUTPUT_DIR / "execution_metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                execution,
                file,
                indent=4
            )

        # Final terminal output
        print("\n")
        print("=" * 80)
        print("AUDIO PREPROCESSING AND QUALITY ASSESSMENT COMPLETED")
        print("=" * 80)

        print(
            f"\nTotal recordings: "
            f"{summary['total_inventory_records']:,}"
        )

        print(
            f"Valid recordings: "
            f"{summary['valid_audio_files']:,}"
        )

        print(
            f"Invalid recordings: "
            f"{summary['invalid_audio_files']:,}"
        )

        print(
            f"Valid audio percentage: "
            f"{summary['valid_audio_percentage']:.2f}%"
        )

        print("\nDURATION STATISTICS")

        for key, value in summary[
            "duration_statistics"
        ].items():

            print(
                f"{key:<15}: {value:.4f}"
            )

        print("\nSAMPLE RATE DISTRIBUTION")

        for key, value in summary[
            "sample_rate_distribution"
        ].items():

            print(
                f"{key} Hz: {value:,}"
            )

        print("\nQUALITY ASSESSMENT")

        print(
            summary["quality_assessment"]
        )

        print("\nOUTPUT DIRECTORY")

        print(
            OUTPUT_DIR
        )

        print("\n" + "=" * 80)

        logger.info(
            "SCRIPT COMPLETED SUCCESSFULLY"
        )

    except Exception as error:

        logger.exception(
            "SCRIPT FAILED: %s",
            error
        )

        raise


if __name__ == "__main__":

    main()