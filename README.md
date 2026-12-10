# Cross-Domain Acoustic Identification of Malaria Vectors

Research code for analyzing mosquito flight sounds and evaluating acoustic
classification across recording domains. The project compares engineered
audio features with conventional machine learning, a custom convolutional
network, and a pretrained Audio Spectrogram Transformer (AST).

> **Data note:** The dataset is not tracked in this repository. Provide the
> BioDCASE 2026 development data separately and follow its license and usage
> terms.

## At a glance

| | |
|---|---|
| **Primary task** | Classify recordings by mosquito genus: *Aedes*, *Anopheles*, or *Culex* |
| **Secondary task** | Assess *Anopheles* versus non-*Anopheles* classification |
| **Dataset design** | Nine species, three genera, and five recording domains |
| **Model families** | LightGBM, custom CNN, and pretrained AST |
| **Implementation** | Python; optional GPU/HPC execution for deep learning |

The experiments preserve the dataset's official Training, Validation, and
Test partitions. Validation is used for model selection; Test is reserved for
final evaluation. The supplied scripts note that the official Test partition
is mixed-domain, so it should not be described as a pure unseen-domain test.

## Repository layout

```text
.
├── Development_data/
│   └── Development_data/
│       ├── metadata/
│       └── raw_audio/
├── Malaria-vector/
│   ├── Script/
│   │   ├── 01_dataset_inspection.py
│   │   ├── 02_split_domain_audit.py
│   │   ├── 03_feature_extraction.py
│   │   ├── 04_machine_learning.py
│   │   ├── 05_deep_learning.py
│   │   ├── 06_pretrained_AST.py
│   │   └── 07_model_comparison.py
│   ├── data/
│   └── result/
├── run_deep_learning.sbatch
└── run_pretrained_AST.sbatch
```

`Development_data/` is expected at the repository root. Generated features,
models, logs, figures, and analysis results are written under
`Malaria-vector/data/` and `Malaria-vector/result/`; these generated files and
the raw audio are excluded from version control.

## Setup

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy soundfile scikit-learn \
  matplotlib seaborn librosa tqdm joblib lightgbm
```

For the neural-network experiments, install PyTorch using the instructions
appropriate for your operating system and CPU/GPU, then install Transformers:

```bash
python -m pip install torch transformers
```

AST initialization uses a pretrained model from Hugging Face and may require
network access on the first run. The repository currently has no dependency
lockfile; for reproducible environments, record the package versions used for
each experiment.

## Prepare the data

Place the dataset so the scripts can find this layout:

```text
Development_data/
└── Development_data/
    ├── metadata/
    │   ├── Training_ids.txt
    │   ├── Validation_ids.txt
    │   └── Test_ids.txt
    └── raw_audio/
        └── *.wav
```

The inspection script also reads `TrainVal_ids.txt` when available. Keep the
official metadata and audio filenames intact. The scripts resolve data paths
relative to the repository; do not move the dataset inside `Malaria-vector/`.

## Workflow

Run commands from the repository root. Scripts 01–03 provide inspection,
domain auditing, and audio preprocessing. Script 04 runs the LightGBM
experiment; Script 05 creates the CNN dataset manifest and trains the CNN.
Script 06 consumes that manifest, so run Script 05 before AST. Script 07
compares whichever model outputs are available.

```mermaid
flowchart LR
    A["01 · Inspect"] --> B["02 · Split/domain audit"]
    A --> C["03 · Audio preprocessing"]
    C --> E["05 · CNN + manifest"]
    D["04 · LightGBM"] --> G["07 · Compare"]
    E --> F["06 · Pretrained AST"]
    E --> G
    F --> G
```

```bash
python Malaria-vector/Script/01_dataset_inspection.py
python Malaria-vector/Script/02_split_domain_audit.py
python Malaria-vector/Script/03_feature_extraction.py

# LightGBM experiment
python Malaria-vector/Script/04_machine_learning.py

# CNN; creates the manifest needed by the AST script
python Malaria-vector/Script/05_deep_learning.py

# Run after Script 05
python Malaria-vector/Script/06_pretrained_AST.py

# Consolidate and audit available model results
python Malaria-vector/Script/07_model_comparison.py
```

| Script | Purpose |
|---|---|
| `01_dataset_inspection.py` | Inventory recordings and metadata, inspect species/domain/split distributions, and check data integrity. |
| `02_split_domain_audit.py` | Audit official split coverage and species/genus representation across recording domains. |
| `03_feature_extraction.py` | Assess audio quality and create audio-level preprocessing outputs and a manifest. |
| `04_machine_learning.py` | Extract engineered acoustic features and train/evaluate LightGBM classifiers. |
| `05_deep_learning.py` | Train/evaluate a custom CNN on audio-derived features. |
| `06_pretrained_AST.py` | Fine-tune a pretrained AST for genus classification. |
| `07_model_comparison.py` | Consolidate available model outputs and independently audit test predictions. |

Scripts create their output directories as needed. Run `07_model_comparison.py`
after the model runs whose results you want included; it does not train models.
Some stages process a large audio collection and can require substantial time,
memory, and storage. Check the configuration at the top of each script before
starting a full run.

## Slurm / HPC

Two example batch scripts are provided:

```bash
sbatch run_deep_learning.sbatch
sbatch run_pretrained_AST.sbatch
```

Review the partition, resource requests, output locations, and Python
interpreter path in each file for your cluster before submitting. The scripts
are examples configured for a particular HPC environment, not portable
defaults. AST execution can use CUDA when available; the Python script also
supports CPU execution.

## Outputs

Results are organized by analysis or model under `Malaria-vector/result/`,
including dataset-inspection tables/figures, split-audit outputs, model
checkpoints, predictions, metrics, and the final model-comparison package.
Intermediate processed data is stored under `Malaria-vector/data/processed/`
or other model-specific data directories. These generated artifacts are
intentionally ignored by Git.

## Reproducibility and interpretation

- Preserve the official Training, Validation, and Test assignments.
- Use Validation for model selection and early stopping; do not tune on Test.
- Treat the final Test scores as evaluation on the supplied mixed-domain
  partition, not as a standalone unseen-domain benchmark.
- Keep original recordings unchanged. Preprocessing is performed for analysis
  and model input.
- Record environment, hardware, configuration, and run metadata when reporting
  results.

## License and data use

No license or dataset terms are currently documented in this repository.
Before reuse or redistribution, confirm the applicable license for this code
and the separate terms governing the audio dataset and pretrained model.
