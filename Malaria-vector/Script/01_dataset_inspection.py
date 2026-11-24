"""
PROJECT:
Cross-Domain Acoustic Identification of Malaria Vectors

SCRIPT:
01_dataset_inspection.py

PURPOSE:
Comprehensive initial inspection of the BioDCASE 2026
Cross-Domain Mosquito Species Classification dataset.

ANALYSES:
1. Dataset and file inventory
2. Species and genus distribution
3. Acquisition domain distribution
4. Official train/validation/test split inspection
5. Species-by-domain and genus-by-domain analysis
6. Audio metadata inspection using a reproducible sample
7. Data integrity and split consistency checks
8. Publication-quality exploratory figures

IMPORTANT:
- Original audio files are never modified.
- All outputs are saved inside Malaria-vector/result/.
- Audio is not loaded entirely into memory.
"""

from pathlib import Path
from collections import Counter
import re
import json
import logging
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import soundfile as sf


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
AUDIO_SAMPLE_SIZE = 100

# Set True to inspect the audio headers of every WAV file.
# This can take considerably longer.
FULL_AUDIO_SCAN = False

# Project directory structure:
#
# Pro2/
# ├── Development_data/
# │   └── Development_data/
# │       ├── metadata/
# │       └── raw_audio/
# └── Malaria-vector/
#     └── Script/
#         └── 01_dataset_inspection.py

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

RESULT_DIR = PROJECT_DIR / "result"

INSPECTION_DIR = RESULT_DIR / "dataset_inspection"

FIGURE_DIR = INSPECTION_DIR / "figures"

TABLE_DIR = INSPECTION_DIR / "tables"

LOG_DIR = INSPECTION_DIR / "logs"


# ============================================================
# 2. SPECIES AND GENUS MAPPING
# ============================================================

SPECIES_MAPPING = {
    1: {
        "species": "Aedes aegypti",
        "genus": "Aedes"
    },
    2: {
        "species": "Aedes albopictus",
        "genus": "Aedes"
    },
    3: {
        "species": "Culex quinquefasciatus",
        "genus": "Culex"
    },
    4: {
        "species": "Anopheles gambiae",
        "genus": "Anopheles"
    },
    5: {
        "species": "Anopheles arabiensis",
        "genus": "Anopheles"
    },
    6: {
        "species": "Anopheles dirus",
        "genus": "Anopheles"
    },
    7: {
        "species": "Culex pipiens",
        "genus": "Culex"
    },
    8: {
        "species": "Anopheles minimus",
        "genus": "Anopheles"
    },
    9: {
        "species": "Anopheles stephensi",
        "genus": "Anopheles"
    }
}

GENUS_ORDER = [
    "Anopheles",
    "Aedes",
    "Culex"
]

SPECIES_ORDER = [
    SPECIES_MAPPING[i]["species"]
    for i in range(1, 10)
]


# Expected filename format:
# S_1_D_5_16608.wav

FILENAME_PATTERN = re.compile(
    r"^S_(\d+)_D_(\d+)_(\d+)\.wav$",
    re.IGNORECASE
)


# ============================================================
# 3. DIRECTORY AND LOGGING SETUP
# ============================================================

for directory in [
    INSPECTION_DIR,
    FIGURE_DIR,
    TABLE_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "dataset_inspection.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")

random.seed(RANDOM_STATE)

np.random.seed(RANDOM_STATE)

sns.set_theme(
    style="whitegrid",
    context="notebook"
)


# ============================================================
# 4. VALIDATE DATASET DIRECTORIES
# ============================================================

def validate_directories():

    logger.info("=" * 65)
    logger.info("PROJECT DIRECTORY VALIDATION")
    logger.info("=" * 65)

    logger.info("Project directory: %s", PROJECT_DIR)
    logger.info("Dataset directory: %s", DATASET_DIR)
    logger.info("Audio directory: %s", AUDIO_DIR)
    logger.info("Metadata directory: %s", METADATA_DIR)

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio directory not found: {AUDIO_DIR}"
        )

    if not METADATA_DIR.exists():
        raise FileNotFoundError(
            f"Metadata directory not found: {METADATA_DIR}"
        )

    required_files = [
        "Training_ids.txt",
        "Validation_ids.txt",
        "TrainVal_ids.txt",
        "Test_ids.txt",
        "split_summary.json"
    ]

    for filename in required_files:

        path = METADATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required metadata file missing: {path}"
            )

    logger.info("All required directories and metadata files exist.")


# ============================================================
# 5. READ OFFICIAL SPLIT FILES
# ============================================================

def read_split_file(filepath):

    """
    Read audio IDs from official metadata files.

    Supports IDs with or without the .wav extension
    and ignores blank lines.
    """

    identifiers = set()

    with open(filepath, "r", encoding="utf-8-sig") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            # Handle comma-separated or whitespace-separated
            # entries by extracting valid audio identifiers.

            matches = re.findall(
                r"S_\d+_D_\d+_\d+(?:\.wav)?",
                line,
                flags=re.IGNORECASE
            )

            if matches:

                for item in matches:

                    identifiers.add(
                        Path(item).stem.lower()
                    )

            else:

                identifiers.add(
                    Path(line).stem.lower()
                )

    return identifiers


def inspect_official_splits():

    logger.info("=" * 65)
    logger.info("OFFICIAL DATA SPLIT INSPECTION")
    logger.info("=" * 65)

    split_files = {
        "Training": "Training_ids.txt",
        "Validation": "Validation_ids.txt",
        "TrainVal": "TrainVal_ids.txt",
        "Test": "Test_ids.txt"
    }

    splits = {}

    for split_name, filename in split_files.items():

        filepath = METADATA_DIR / filename

        splits[split_name] = read_split_file(filepath)

        logger.info(
            "%s recordings: %s",
            split_name,
            f"{len(splits[split_name]):,}"
        )

    training = splits["Training"]

    validation = splits["Validation"]

    trainval = splits["TrainVal"]

    test = splits["Test"]

    checks = {

        "Training_and_validation_disjoint":
            len(training.intersection(validation)) == 0,

        "Training_and_validation_equal_TrainVal":
            training.union(validation) == trainval,

        "TrainVal_and_Test_disjoint":
            len(trainval.intersection(test)) == 0,

        "Training_and_Test_disjoint":
            len(training.intersection(test)) == 0,

        "Validation_and_Test_disjoint":
            len(validation.intersection(test)) == 0
    }

    logger.info("Split consistency checks:")

    for name, passed in checks.items():

        logger.info(
            "%s: %s",
            name,
            "PASS" if passed else "CHECK REQUIRED"
        )

    split_summary_path = METADATA_DIR / "split_summary.json"

    with open(
        split_summary_path,
        "r",
        encoding="utf-8"
    ) as file:

        try:
            split_summary = json.load(file)

        except json.JSONDecodeError:

            logger.warning(
                "Could not parse split_summary.json"
            )

            split_summary = {}

    with open(
        INSPECTION_DIR / "official_split_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            split_summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    return splits, checks, split_summary


# ============================================================
# 6. INVENTORY AUDIO FILES
# ============================================================

def build_audio_inventory():

    logger.info("=" * 65)
    logger.info("BUILDING AUDIO FILE INVENTORY")
    logger.info("=" * 65)

    audio_files = sorted(
        AUDIO_DIR.glob("*.wav")
    )

    logger.info(
        "Total WAV files discovered: %s",
        f"{len(audio_files):,}"
    )

    records = []

    invalid_files = []

    for index, filepath in enumerate(audio_files, start=1):

        filename = filepath.name

        match = FILENAME_PATTERN.match(filename)

        if match is None:

            invalid_files.append(filename)

            continue

        species_id = int(match.group(1))

        domain_id = int(match.group(2))

        clip_index = int(match.group(3))

        if species_id not in SPECIES_MAPPING:

            invalid_files.append(filename)

            continue

        species_info = SPECIES_MAPPING[species_id]

        records.append({

            "file_name": filename,

            "file_id": filepath.stem,

            "file_path": str(filepath.resolve()),

            "species_id": species_id,

            "species": species_info["species"],

            "genus": species_info["genus"],

            "domain_id": domain_id,

            "domain": f"D{domain_id}",

            "clip_index": clip_index,

            "file_size_mb":
                filepath.stat().st_size / (1024 ** 2)

        })

        if index % 50000 == 0:

            logger.info(
                "Processed %s filenames...",
                f"{index:,}"
            )

    inventory = pd.DataFrame(records)

    if inventory.empty:

        raise RuntimeError(
            "No valid audio filenames were found. "
            "Please verify the filename format."
        )

    inventory.to_csv(
        TABLE_DIR / "complete_audio_inventory.csv",
        index=False
    )

    if invalid_files:

        pd.DataFrame({
            "invalid_file": invalid_files
        }).to_csv(
            TABLE_DIR / "invalid_audio_filenames.csv",
            index=False
        )

    logger.info(
        "Valid recordings: %s",
        f"{len(inventory):,}"
    )

    logger.info(
        "Invalid filenames: %s",
        f"{len(invalid_files):,}"
    )

    return inventory, invalid_files


# ============================================================
# 7. MERGE OFFICIAL SPLIT LABELS
# ============================================================

def attach_split_labels(inventory, splits):

    logger.info("=" * 65)
    logger.info("ASSIGNING OFFICIAL SPLIT LABELS")
    logger.info("=" * 65)

    training = splits["Training"]

    validation = splits["Validation"]

    test = splits["Test"]

    file_ids = inventory["file_id"].str.lower()

    inventory["split"] = "Unassigned"

    inventory.loc[
        file_ids.isin(training),
        "split"
    ] = "Training"

    inventory.loc[
        file_ids.isin(validation),
        "split"
    ] = "Validation"

    inventory.loc[
        file_ids.isin(test),
        "split"
    ] = "Test"

    # Find metadata IDs without corresponding audio files.

    available_ids = set(file_ids)

    missing_audio = {}

    for split_name, identifiers in splits.items():

        missing_audio[split_name] = sorted(
            identifiers - available_ids
        )

    for split_name, missing in missing_audio.items():

        logger.info(
            "%s metadata IDs without audio: %s",
            split_name,
            f"{len(missing):,}"
        )

    # Identify audio files absent from all official splits.

    inventory["in_official_split"] = (
        inventory["split"] != "Unassigned"
    )

    inventory.to_csv(
        TABLE_DIR / "audio_inventory_with_splits.csv",
        index=False
    )

    pd.DataFrame([
        {
            "split": split_name,
            "missing_audio_count": len(missing),
            "missing_audio_ids": ";".join(missing[:100])
        }
        for split_name, missing in missing_audio.items()
    ]).to_csv(
        TABLE_DIR / "split_integrity.csv",
        index=False
    )

    return inventory, missing_audio


# ============================================================
# 8. DISTRIBUTION ANALYSIS
# ============================================================

def distribution_analysis(inventory):

    logger.info("=" * 65)
    logger.info("SPECIES, GENUS AND DOMAIN DISTRIBUTIONS")
    logger.info("=" * 65)

    # Species distribution

    species_counts = (
        inventory.groupby("species")
        .size()
        .reindex(SPECIES_ORDER, fill_value=0)
        .reset_index(name="recording_count")
    )

    species_counts["percentage"] = (
        species_counts["recording_count"]
        / len(inventory)
        * 100
    )

    species_counts.to_csv(
        TABLE_DIR / "species_distribution.csv",
        index=False
    )

    # Genus distribution

    genus_counts = (
        inventory.groupby("genus")
        .size()
        .reindex(GENUS_ORDER, fill_value=0)
        .reset_index(name="recording_count")
    )

    genus_counts["percentage"] = (
        genus_counts["recording_count"]
        / len(inventory)
        * 100
    )

    genus_counts.to_csv(
        TABLE_DIR / "genus_distribution.csv",
        index=False
    )

    # Domain distribution

    domain_counts = (
        inventory.groupby("domain")
        .size()
        .sort_index()
        .reset_index(name="recording_count")
    )

    domain_counts["percentage"] = (
        domain_counts["recording_count"]
        / len(inventory)
        * 100
    )

    domain_counts.to_csv(
        TABLE_DIR / "domain_distribution.csv",
        index=False
    )

    # Species by domain

    species_domain = pd.crosstab(
        inventory["species"],
        inventory["domain"]
    ).reindex(
        SPECIES_ORDER,
        fill_value=0
    )

    species_domain.to_csv(
        TABLE_DIR / "species_by_domain.csv"
    )

    # Genus by domain

    genus_domain = pd.crosstab(
        inventory["genus"],
        inventory["domain"]
    ).reindex(
        GENUS_ORDER,
        fill_value=0
    )

    genus_domain.to_csv(
        TABLE_DIR / "genus_by_domain.csv"
    )

    # Species by official split

    species_split = pd.crosstab(
        inventory["species"],
        inventory["split"]
    ).reindex(
        SPECIES_ORDER,
        fill_value=0
    )

    species_split.to_csv(
        TABLE_DIR / "species_by_split.csv"
    )

    # Genus by official split

    genus_split = pd.crosstab(
        inventory["genus"],
        inventory["split"]
    ).reindex(
        GENUS_ORDER,
        fill_value=0
    )

    genus_split.to_csv(
        TABLE_DIR / "genus_by_split.csv"
    )

    # Domain by official split

    domain_split = pd.crosstab(
        inventory["domain"],
        inventory["split"]
    )

    domain_split.to_csv(
        TABLE_DIR / "domain_by_split.csv"
    )

    # Full species x domain x split distribution

    species_domain_split = (
        inventory.groupby(
            ["species", "genus", "domain", "split"]
        )
        .size()
        .reset_index(name="recording_count")
    )

    species_domain_split.to_csv(
        TABLE_DIR / "species_domain_split_distribution.csv",
        index=False
    )

    logger.info("Distribution tables successfully generated.")

    return {
        "species": species_counts,
        "genus": genus_counts,
        "domain": domain_counts,
        "species_domain": species_domain,
        "genus_domain": genus_domain,
        "species_split": species_split,
        "genus_split": genus_split,
        "domain_split": domain_split
    }


# ============================================================
# 9. AUDIO PROPERTY INSPECTION
# ============================================================

def inspect_audio_properties(inventory):

    logger.info("=" * 65)
    logger.info("AUDIO PROPERTY INSPECTION")
    logger.info("=" * 65)

    if FULL_AUDIO_SCAN:

        sample = inventory.copy()

        logger.info(
            "Full audio scan enabled: inspecting all recordings."
        )

    else:

        sample_size = min(
            AUDIO_SAMPLE_SIZE,
            len(inventory)
        )

        sample = inventory.sample(
            n=sample_size,
            random_state=RANDOM_STATE
        )

        logger.info(
            "Inspecting reproducible sample of %s recordings.",
            sample_size
        )

    audio_records = []

    for index, row in enumerate(
        sample.itertuples(index=False),
        start=1
    ):

        filepath = Path(row.file_path)

        try:

            info = sf.info(str(filepath))

            duration = (
                info.frames / info.samplerate
                if info.samplerate > 0
                else np.nan
            )

            audio_records.append({

                "file_name": row.file_name,

                "species": row.species,

                "genus": row.genus,

                "domain": row.domain,

                "split": row.split,

                "sample_rate": info.samplerate,

                "channels": info.channels,

                "frames": info.frames,

                "duration_seconds": duration,

                "format": info.format,

                "subtype": info.subtype,

                "file_size_mb":
                    filepath.stat().st_size / (1024 ** 2),

                "status": "OK"

            })

        except Exception as error:

            audio_records.append({

                "file_name": row.file_name,

                "species": row.species,

                "genus": row.genus,

                "domain": row.domain,

                "split": row.split,

                "sample_rate": np.nan,

                "channels": np.nan,

                "frames": np.nan,

                "duration_seconds": np.nan,

                "format": None,

                "subtype": None,

                "file_size_mb": np.nan,

                "status": str(error)

            })

        if index % 25 == 0:

            logger.info(
                "Audio files inspected: %s",
                f"{index:,}"
            )

    audio_properties = pd.DataFrame(audio_records)

    audio_properties.to_csv(
        TABLE_DIR / "audio_properties_sample.csv",
        index=False
    )

    successful = audio_properties[
        audio_properties["status"] == "OK"
    ]

    failed = audio_properties[
        audio_properties["status"] != "OK"
    ]

    if not successful.empty:

        numeric_columns = [
            "sample_rate",
            "channels",
            "frames",
            "duration_seconds",
            "file_size_mb"
        ]

        summary = successful[numeric_columns].describe()

        summary.to_csv(
            TABLE_DIR / "audio_properties_summary.csv"
        )

    logger.info(
        "Successfully inspected: %s",
        f"{len(successful):,}"
    )

    logger.info(
        "Failed audio inspections: %s",
        f"{len(failed):,}"
    )

    return audio_properties


# ============================================================
# 10. DATA VISUALIZATION
# ============================================================

def generate_figures(inventory, distributions, audio_properties):

    logger.info("=" * 65)
    logger.info("GENERATING DATASET FIGURES")
    logger.info("=" * 65)

    # --------------------------------------------------------
    # Figure 1: Species distribution
    # --------------------------------------------------------

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=distributions["species"],
        x="recording_count",
        y="species"
    )

    plt.title(
        "Distribution of Mosquito Species",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Number of Audio Recordings")

    plt.ylabel("Mosquito Species")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "01_species_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 2: Genus distribution
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=distributions["genus"],
        x="genus",
        y="recording_count",
        order=GENUS_ORDER
    )

    plt.title(
        "Distribution of Mosquito Genera",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Mosquito Genus")

    plt.ylabel("Number of Recordings")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "02_genus_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 3: Domain distribution
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=distributions["domain"],
        x="domain",
        y="recording_count"
    )

    plt.title(
        "Audio Recording Distribution Across Domains",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Acquisition Domain")

    plt.ylabel("Number of Recordings")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "03_domain_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 4: Species by domain heatmap
    # --------------------------------------------------------

    plt.figure(figsize=(12, 7))

    sns.heatmap(
        distributions["species_domain"],
        annot=True,
        fmt=",",
        cmap="YlGnBu",
        linewidths=0.5
    )

    plt.title(
        "Species Distribution Across Acquisition Domains",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Acquisition Domain")

    plt.ylabel("Mosquito Species")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "04_species_domain_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 5: Genus by domain heatmap
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    sns.heatmap(
        distributions["genus_domain"],
        annot=True,
        fmt=",",
        cmap="YlGnBu",
        linewidths=0.5
    )

    plt.title(
        "Genus Distribution Across Acquisition Domains",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Acquisition Domain")

    plt.ylabel("Mosquito Genus")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "05_genus_domain_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 6: Species distribution across splits
    # --------------------------------------------------------

    plot_data = inventory.groupby(
        ["species", "split"]
    ).size().reset_index(name="recording_count")

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=plot_data,
        x="species",
        y="recording_count",
        hue="split",
        order=SPECIES_ORDER
    )

    plt.title(
        "Species Distribution Across Official Data Splits",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Mosquito Species")

    plt.ylabel("Number of Recordings")

    plt.xticks(
        rotation=40,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "06_species_by_split.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Figure 7: Audio duration distribution
    # --------------------------------------------------------

    if (
        audio_properties is not None
        and not audio_properties.empty
    ):

        valid_duration = audio_properties[
            audio_properties["duration_seconds"].notna()
        ]

        if not valid_duration.empty:

            plt.figure(figsize=(10, 6))

            sns.histplot(
                data=valid_duration,
                x="duration_seconds",
                bins=30,
                kde=True
            )

            plt.title(
                "Distribution of Audio Clip Durations "
                "(Inspection Sample)",
                fontsize=14,
                fontweight="bold"
            )

            plt.xlabel("Duration (seconds)")

            plt.ylabel("Frequency")

            plt.tight_layout()

            plt.savefig(
                FIGURE_DIR / "07_audio_duration_distribution.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

    logger.info("All available figures generated successfully.")


# ============================================================
# 11. GENERATE OVERALL DATASET SUMMARY
# ============================================================

def generate_dataset_summary(
    inventory,
    invalid_files,
    splits,
    checks,
    missing_audio,
    audio_properties
):

    logger.info("=" * 65)
    logger.info("GENERATING FINAL DATASET SUMMARY")
    logger.info("=" * 65)

    summary = {

        "project": (
            "Cross-Domain Acoustic Identification "
            "of Malaria Vectors"
        ),

        "dataset": (
            "BioDCASE 2026 Cross-Domain "
            "Mosquito Species Classification"
        ),

        "random_state": RANDOM_STATE,

        "total_valid_audio_files": int(len(inventory)),

        "invalid_audio_filenames": int(len(invalid_files)),

        "species_count": int(inventory["species"].nunique()),

        "genus_count": int(inventory["genus"].nunique()),

        "domain_count": int(inventory["domain"].nunique()),

        "official_split_counts": {
            key: int(len(value))
            for key, value in splits.items()
        },

        "official_split_checks": {
            key: bool(value)
            for key, value in checks.items()
        },

        "metadata_ids_without_audio": {
            key: int(len(value))
            for key, value in missing_audio.items()
        },

        "species_distribution": {
            str(key): int(value)
            for key, value in
            inventory["species"].value_counts().items()
        },

        "genus_distribution": {
            str(key): int(value)
            for key, value in
            inventory["genus"].value_counts().items()
        },

        "domain_distribution": {
            str(key): int(value)
            for key, value in
            inventory["domain"].value_counts().items()
        },

        "split_distribution": {
            str(key): int(value)
            for key, value in
            inventory["split"].value_counts().items()
        },

        "audio_inspection": {

            "sample_size": int(len(audio_properties)),

            "successful": int(
                (audio_properties["status"] == "OK").sum()
            ),

            "failed": int(
                (audio_properties["status"] != "OK").sum()
            )
        },

        "audio_scan_mode": (
            "Full scan"
            if FULL_AUDIO_SCAN
            else "Reproducible sample"
        )

    }

    summary_path = (
        INSPECTION_DIR / "dataset_inspection_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info(
        "Summary saved: %s",
        summary_path
    )

    return summary


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    logger.info("\n")
    logger.info("#" * 75)
    logger.info("BIO DCASE 2026 DATASET INSPECTION STARTED")
    logger.info("#" * 75)

    validate_directories()

    splits, checks, split_summary = inspect_official_splits()

    inventory, invalid_files = build_audio_inventory()

    inventory, missing_audio = attach_split_labels(
        inventory,
        splits
    )

    distributions = distribution_analysis(inventory)

    audio_properties = inspect_audio_properties(
        inventory
    )

    generate_figures(
        inventory,
        distributions,
        audio_properties
    )

    summary = generate_dataset_summary(
        inventory,
        invalid_files,
        splits,
        checks,
        missing_audio,
        audio_properties
    )

    logger.info("\n")
    logger.info("#" * 75)
    logger.info("DATASET INSPECTION COMPLETED")
    logger.info("#" * 75)

    logger.info(
        "Total valid recordings: %s",
        f"{len(inventory):,}"
    )

    logger.info(
        "Species identified: %s",
        inventory["species"].nunique()
    )

    logger.info(
        "Genera identified: %s",
        inventory["genus"].nunique()
    )

    logger.info(
        "Domains identified: %s",
        inventory["domain"].nunique()
    )

    logger.info(
        "Results directory: %s",
        INSPECTION_DIR
    )

    print("\n" + "=" * 70)

    print("DATASET INSPECTION FINISHED SUCCESSFULLY")

    print("=" * 70)

    print(
        f"\nTotal audio recordings: "
        f"{len(inventory):,}"
    )

    print(
        f"Species: "
        f"{inventory['species'].nunique()}"
    )

    print(
        f"Genera: "
        f"{inventory['genus'].nunique()}"
    )

    print(
        f"Acquisition domains: "
        f"{inventory['domain'].nunique()}"
    )

    print(
        f"\nOutputs saved in:\n{INSPECTION_DIR}"
    )


if __name__ == "__main__":

    main()