<div align="center">

# 🦟 Acoustic Surveillance of Malaria Vectors

### Identifying *Anopheles* mosquitoes from the sound of their wingbeats

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-AST-FFD21E">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-baseline-2E8B57">
  <img alt="Dataset" src="https://img.shields.io/badge/Data-BioDCASE%202026-6A5ACD">
  <img alt="Status" src="https://img.shields.io/badge/Status-Research-orange">
</p>

<p>
  <a href="#-project-aim">Aim</a> •
  <a href="#-how-it-works">How it works</a> •
  <a href="#-results">Results</a> •
  <a href="#-from-model-to-surveillance">Surveillance use</a> •
  <a href="#-getting-started">Getting started</a> •
  <a href="#-pipeline">Pipeline</a>
</p>

</div>

---

## 🎯 Project aim

Malaria is transmitted only by mosquitoes of the genus ***Anopheles***.
Knowing **where** and **when** these vectors are active is central to malaria
control, but conventional surveillance relies on traps, manual collection,
and expert microscopy: it is slow, labour-intensive, and hard to scale.

Every mosquito produces a characteristic flight tone from its wingbeat. This
project uses that sound to build a **low-cost, automated acoustic
identification system** that can:

1. 🎧 **Listen** to a short flight recording captured by a microphone or smartphone.
2. 🧠 **Identify** the mosquito genus: *Aedes*, *Anopheles*, or *Culex*.
3. 🚨 **Flag malaria vectors**, the *Anopheles* versus non-*Anopheles* decision that matters for public health.
4. 🗺️ **Feed surveillance**: aggregate detections over time and location to support vector monitoring and early warning.

> **Model comparison is a means, not the end.** LightGBM, a custom CNN, and a
> pretrained Audio Spectrogram Transformer (AST) are benchmarked so that the
> **best-performing model can be selected and used to predict on new,
> unlabelled recordings**. That prediction step is the goal of the project.

---

## 📌 At a glance

| | |
|---|---|
| 🎯 **Goal** | Acoustic detection of malaria vectors for surveillance |
| 🏷️ **Primary task** | 3-class genus classification: *Aedes* · *Anopheles* · *Culex* |
| 🚨 **Public-health task** | *Anopheles* vs. non-*Anopheles* detection |
| 🧬 **Data** | BioDCASE 2026 development set: 9 species, 3 genera, 5 recording domains (D1–D5) |
| 🔊 **Input** | Mono audio at 8 kHz, standardised to 0.625 s clips |
| 🤖 **Models** | LightGBM (engineered features) · Custom CNN (log-mel) · Pretrained AST (transfer learning) |
| 🏆 **Selected model** | **Custom CNN**, the best Test performance on every headline metric |
| ⚙️ **Compute** | CPU-capable; GPU / Slurm HPC recommended for deep learning |

<details>
<summary><b>Species covered</b></summary>

| Genus | Species |
|---|---|
| *Anopheles* (malaria vectors) | *An. gambiae*, *An. arabiensis*, *An. dirus*, *An. minimus*, *An. stephensi* |
| *Aedes* | *Ae. aegypti*, *Ae. albopictus* |
| *Culex* | *Cx. quinquefasciatus*, *Cx. pipiens* |

</details>

---

## 🔬 How it works

```mermaid
flowchart LR
    subgraph R["Research phase"]
        direction LR
        A["🎙️ Labelled<br/>recordings"] --> B["🔍 Inspection<br/>& domain audit"]
        B --> C["🎚️ Preprocessing<br/>8 kHz · 0.625 s"]
        C --> D1["🌳 LightGBM"]
        C --> D2["🧱 CNN"]
        C --> D3["🤖 AST"]
        D1 --> E["⚖️ Compare &<br/>independent audit"]
        D2 --> E
        D3 --> E
        E --> F["🏆 Select<br/>best model"]
    end

    subgraph S["Surveillance phase"]
        direction LR
        G["🎧 New field<br/>recordings"] --> H["🧠 Predict genus<br/>+ Anopheles probability"]
        H --> I["🗺️ Vector maps,<br/>trends & alerts"]
    end

    F ==> H

    classDef best fill:#1f883d,color:#fff,stroke:#1f883d
    classDef goal fill:#0969da,color:#fff,stroke:#0969da
    class F best
    class H,I goal
```

| Model | Representation | Why it is included |
|---|---|---|
| 🌳 **LightGBM** | MFCC, delta-MFCC, and other engineered acoustic features | Fast, interpretable baseline |
| 🧱 **Custom CNN** | 64-band log-mel spectrogram (50–3900 Hz) | Learns flight-tone patterns directly; lightweight enough for deployment |
| 🤖 **Pretrained AST** | 128-band mel input at 16 kHz, `MIT/ast-finetuned-audioset` | Tests whether large-scale audio pretraining transfers to insect sounds |

---

## 📊 Results

Evaluated on the official mixed-domain **Test** partition (27,217
recordings). Metrics were recomputed independently from each model's saved
predictions by `07_model_comparison.py`.

| Model | Accuracy | Balanced acc. | Macro F1 | *Anopheles* ROC-AUC | *Anopheles* PR-AUC | *Anopheles* recall |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🌳 LightGBM | 86.1% | 85.8% | 85.9% | 95.5% | 88.9% | 82.7% |
| 🤖 AST | 86.9% | 86.3% | 86.3% | 95.2% | 83.8% | 81.1% |
| 🧱 **CNN** 🏆 | **90.6%** | **90.4%** | **90.2%** | **97.1%** | **90.1%** | **88.5%** |

**➡️ The custom CNN is selected as the prediction model.** It achieves the
highest score on every metric, including *Anopheles* recall, which matters
most for surveillance because a missed vector is the costliest error. It is
also far smaller than the AST in the saved checkpoints, which makes it a
promising fit for low-cost or edge hardware.

<details>
<summary><b>⚠️ Domain robustness: read before deploying</b></summary>

Performance is not uniform across recording domains. Domain D5 dominates the
Test set (22,979 of 27,217 recordings), and all models perform strongly there
(CNN macro F1 ≈ 97%). On the smaller domains D1–D4, macro F1 drops sharply
(roughly 24–56% across models). Headline scores therefore mostly reflect
in-domain performance.

In practice this means:

- Validate the model on recordings from **your own devices and environment**
  before relying on its outputs.
- Treat predictions as **screening evidence** to prioritise confirmation, not
  as a replacement for morphological or molecular identification.
- Improving cross-domain generalisation (augmentation, domain adaptation,
  local fine-tuning) is the main open research direction.

Per-domain and per-species breakdowns are written to
`Malaria-vector/result/model_comparison/tables/`.

</details>

---

## 🛰️ From model to surveillance

After selection, the trained CNN checkpoint
(`Malaria-vector/result/deep_learning/models/best_mosquito_cnn.pt`) is the
model to use for prediction. The intended operational flow is:

| Step | What happens |
|---|---|
| 1. **Capture** | Record mosquito flight near traps, in houses, or with smartphones. |
| 2. **Standardise** | Resample to 8 kHz mono and segment into 0.625 s clips, matching the training setup. |
| 3. **Predict** | Run the CNN to obtain genus probabilities and an *Anopheles* probability for each clip. |
| 4. **Decide** | Flag clips whose *Anopheles* probability exceeds a threshold tuned on Validation data for high recall. |
| 5. **Aggregate** | Summarise detections by site, date, and time of night into counts, trends, and hotspot maps. |
| 6. **Act** | Use alerts to prioritise entomological confirmation and vector-control interventions. |

### 🔮 Predict on new recordings: `08_predict.py`

Steps 2–4 are implemented in `08_predict.py`. Point it at one `.wav` file or a
folder, which is searched recursively:

```bash
# Predict every recording in a folder
python Malaria-vector/Script/08_predict.py --input path/to/field_recordings

# Lower the Anopheles threshold to favour recall, and keep per-window results
python Malaria-vector/Script/08_predict.py --input path/to/field_recordings \
  --threshold 0.4 --save-windows --run-name site_A_2026-12
```

Results are written to `Malaria-vector/result/predictions/<run-name>/`:

| File | Contents |
|---|---|
| `predictions.csv` | One row per recording: `predicted_genus`, `confidence`, `prob_aedes` / `prob_anopheles` / `prob_culex`, `anopheles_probability`, `malaria_vector_flag`, duration, and status |
| `window_predictions.csv` | One row per 0.625 s window with start/end times (only with `--save-windows`) |
| `summary.json` | Genus counts, number and percentage of flagged recordings, model and run settings |
| `08_predict.log` | Run log |

<details>
<summary><b>Options and behaviour</b></summary>

| Option | Default | Meaning |
|---|---|---|
| `--input`, `-i` | required | `.wav` file or folder |
| `--threshold` | `0.5` | Flag a recording when P(*Anopheles*) ≥ threshold |
| `--long-audio` | `windows` | `windows`: average probabilities over sliding 0.625 s windows. `center`: one centre crop, exactly as in training |
| `--window-hop` | `0.5` | Window hop as a fraction of 0.625 s (0.5 means 50% overlap) |
| `--checkpoint` | `result/deep_learning/models/best_mosquito_cnn.pt` | Trained CNN from Script 05 |
| `--output-dir` / `--run-name` | timestamped folder | Where results are written |
| `--device` | `auto` | `auto`, `cpu`, or `cuda` |
| `--batch-size` | `256` | Windows per forward pass |
| `--save-windows` | off | Also write per-window predictions |

- Preprocessing and the network are **imported from `05_deep_learning.py`**,
  so inference always matches training. The script refuses to run if the
  checkpoint's audio settings differ from it.
- In `center` mode, the script reproduces Script 05's saved Test
  probabilities exactly.
- Unreadable files are recorded with `status = error`, and the run continues.
- Join `predictions.csv` to your own site/date metadata on the `file` column
  to build maps and trends (steps 5–6).

</details>

---

## 🚀 Getting started

### 1. Environment

Requires Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy soundfile scikit-learn \
  matplotlib seaborn librosa tqdm joblib lightgbm
```

For the neural-network experiments, install PyTorch for your OS and CPU/GPU
([pytorch.org](https://pytorch.org/get-started/locally/)), then Transformers:

```bash
python -m pip install torch transformers
```

> ℹ️ The AST script downloads a pretrained model from Hugging Face on its first
> run, so it needs network access. There is no lockfile yet; record package
> versions for every reported experiment.

### 2. Data

> 📦 The dataset is **not** tracked in this repository. Obtain the
> **BioDCASE 2026 development data** separately and follow its license and
> usage terms.

Place it at the repository root with this layout:

```text
Development_data/
└── Development_data/
    ├── metadata/
    │   ├── Training_ids.txt
    │   ├── Validation_ids.txt
    │   ├── Test_ids.txt
    │   └── TrainVal_ids.txt      # optional, used by the inspection script
    └── raw_audio/
        └── *.wav
```

Keep the official metadata and audio filenames unchanged, and do not move the
dataset inside `Malaria-vector/`. The scripts resolve paths relative to the
repository.

---

## 🧪 Pipeline

Run every command from the repository root.

```bash
# ── Data understanding ─────────────────────────────
python Malaria-vector/Script/01_dataset_inspection.py
python Malaria-vector/Script/02_split_domain_audit.py
python Malaria-vector/Script/03_feature_extraction.py

# ── Model training ─────────────────────────────────
python Malaria-vector/Script/04_machine_learning.py   # LightGBM
python Malaria-vector/Script/05_deep_learning.py      # CNN (also writes the manifest)
python Malaria-vector/Script/06_pretrained_AST.py     # AST (needs Script 05's manifest)

# ── Model selection ────────────────────────────────
python Malaria-vector/Script/07_model_comparison.py

# ── Surveillance: predict on new recordings ────────
python Malaria-vector/Script/08_predict.py --input path/to/new_recordings
```

```mermaid
flowchart LR
    A["01 · Inspect"] --> B["02 · Split/domain audit"]
    A --> C["03 · Audio preprocessing"]
    C --> E["05 · CNN + manifest"]
    D["04 · LightGBM"] --> G["07 · Compare & select"]
    E --> F["06 · Pretrained AST"]
    E --> G
    F --> G
    G --> H["08 · Predict new recordings"]
```

| # | Script | Purpose |
|:-:|---|---|
| 01 | `01_dataset_inspection.py` | Inventory recordings and metadata; inspect species, domain, and split distributions; check data integrity. |
| 02 | `02_split_domain_audit.py` | Audit official split coverage and species/genus representation across recording domains. |
| 03 | `03_feature_extraction.py` | Assess audio quality; produce audio-level preprocessing outputs and a manifest. |
| 04 | `04_machine_learning.py` | Extract engineered acoustic features; train and evaluate LightGBM classifiers. |
| 05 | `05_deep_learning.py` | Train and evaluate the custom CNN on log-mel spectrograms; write the dataset manifest. |
| 06 | `06_pretrained_AST.py` | Fine-tune a pretrained Audio Spectrogram Transformer for genus classification. |
| 07 | `07_model_comparison.py` | Consolidate model outputs, independently re-audit Test predictions, and support model selection. |
| 08 | `08_predict.py` | **Use the selected CNN** to predict genus and flag malaria vectors in new, unlabelled recordings. |

> ⏱️ Several stages process a large audio collection (≈271k recordings) and
> can need substantial time, memory, and storage. Review the configuration
> block at the top of each script before a full run.

### Slurm / HPC

```bash
sbatch run_deep_learning.sbatch
sbatch run_pretrained_AST.sbatch
```

These are examples written for one specific cluster. Adjust the partition,
resources, output paths, and Python interpreter before submitting. AST uses
CUDA when available and falls back to CPU.

---

## 🗂️ Repository layout

```text
.
├── Development_data/              # BioDCASE data (not tracked)
├── Malaria-vector/
│   ├── Script/                    # 01–07 research pipeline, 08 prediction
│   ├── data/                      # processed data & caches (generated, ignored)
│   └── result/                    # models, predictions, metrics, figures (generated, ignored)
│       ├── classical_ml/
│       ├── deep_learning/
│       ├── pretrained_ast/
│       ├── model_comparison/
│       └── predictions/           # 08_predict.py runs

├── run_deep_learning.sbatch
└── run_pretrained_AST.sbatch
```

---

## ♻️ Reproducibility and scientific integrity

- ✅ The official **Training / Validation / Test** partitions are preserved.
- ✅ **Validation** is used for model selection and early stopping; **Test** is never used for tuning.
- ✅ Test metrics are **independently recomputed** from saved predictions.
- ✅ Original recordings are never modified; all preprocessing is derived.
- ⚠️ The official Test set is **mixed-domain**. Do not present it as a pure unseen-domain benchmark.
- 📝 Record environment, hardware, configuration, and seeds (default `42`) when reporting results.

---

## 📜 License and data use

No license is currently attached to this code. Before reuse or
redistribution, confirm the applicable license for this repository and the
separate terms governing the BioDCASE audio dataset and the pretrained AST
model.

<div align="center">

---

<sub>Built to support malaria vector surveillance through bioacoustics 🦟🔊</sub>

</div>
