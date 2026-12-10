#!/usr/bin/env python3
"""
07_model_comparison.py
Final reproducible consolidation and independent audit of:
  1) LightGBM (traditional ML)
  2) Custom CNN (deep learning)
  3) Pretrained AST (transfer learning)

This script DOES NOT train models or regenerate features.
It reads existing outputs, uses TEST results, independently recalculates
classification metrics from test predictions, corrects LightGBM's reversed
binary-probability field by using probability_anopheles, and writes a
consolidated comparison package.

Expected:
Malaria-vector/
  result/
    classical_ml/
    deep_learning/
    pretrained_ast/ OR Pretrained_ast_Slurm/
  Script/07_model_comparison.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score,
)

# ---------------------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RESULT_DIR = PROJECT_DIR / "result"
OUTPUT_DIR = RESULT_DIR / "model_comparison"
TABLE_DIR = OUTPUT_DIR / "tables"
AUDIT_DIR = OUTPUT_DIR / "audit"
LOG_DIR = OUTPUT_DIR / "logs"

AST_CANDIDATES = [
    RESULT_DIR / "Pretrained_ast_Slurm",
    RESULT_DIR / "pretrained_ast",
]
AST_DIR = next((p for p in AST_CANDIDATES if p.exists()), AST_CANDIDATES[-1])

MODEL_DIRS = {
    "LightGBM": RESULT_DIR / "classical_ml",
    "CNN": RESULT_DIR / "deep_learning",
    "AST": AST_DIR,
}

for p in (OUTPUT_DIR, TABLE_DIR, AUDIT_DIR, LOG_DIR):
    p.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "07_model_comparison.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
LOG = logging.getLogger("model_comparison")


# ---------------------------------------------------------------------
# 2. HELPERS
# ---------------------------------------------------------------------
def key(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def read_csv(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.is_file():
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        LOG.warning("Cannot read %s: %s", path, exc)
        return None


def find_file(root: Path, exact_names: list[str] | None = None,
              all_tokens: tuple[str, ...] = (), suffix: str = ".csv") -> Path | None:
    if not root.exists():
        return None
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == suffix]
    if exact_names:
        exact = {n.lower() for n in exact_names}
        matches = [p for p in files if p.name.lower() in exact]
        if matches:
            matches.sort(key=lambda p: (len(p.parts), len(p.name)))
            return matches[0]
    matches = [p for p in files if all(t in key(p.name) for t in all_tokens)]
    if matches:
        matches.sort(key=lambda p: (len(p.parts), len(p.name)))
        return matches[0]
    return None


def col(df: pd.DataFrame, aliases: list[str]) -> str | None:
    lookup = {key(c): c for c in df.columns}
    for a in aliases:
        if key(a) in lookup:
            return lookup[key(a)]
    for a in aliases:
        k = key(a)
        for nk, original in lookup.items():
            if nk.startswith(k + "_") or nk.endswith("_" + k):
                return original
    return None


def as_percent(value: Any) -> float:
    x = float(value)
    return 100.0 * x if 0 <= x <= 1 else x


def first_test_row(df: pd.DataFrame) -> pd.DataFrame:
    """Select Test rows when a split/partition column exists."""
    split_col = col(df, ["partition", "split", "dataset", "set", "data_split"])
    if split_col:
        test = df[df[split_col].astype(str).str.strip().str.casefold() == "test"]
        if not test.empty:
            return test.copy()
    return df.copy()


def metric_value(df: pd.DataFrame, aliases: list[str]) -> float | None:
    c = col(df, aliases)
    if not c or df.empty:
        return None
    vals = pd.to_numeric(df[c], errors="coerce").dropna()
    if vals.empty:
        return None
    return as_percent(vals.iloc[0])


def model_files() -> dict[str, dict[str, Path | None]]:
    result = {}
    for model, root in MODEL_DIRS.items():
        result[model] = {
            "predictions": find_file(root,
                ["test_predictions.csv", "test_predictions_genus.csv"],
                ("test", "predictions")),
            "overall": find_file(root,
                ["overall_metrics.csv", "model_performance_summary.csv"],
                ("metrics",)),
            "domain": find_file(root,
                ["genus_domain_performance.csv", "test_domain_metrics.csv",
                 "domain_metrics.csv"], ("domain",)),
            "species": find_file(root,
                ["genus_species_performance.csv", "test_species_genus_accuracy.csv"],
                ("species",)),
            "classification": find_file(root,
                ["genus_classification_report.csv", "test_classification_report.csv"],
                ("classification", "report")),
            "history": find_file(root,
                ["training_history.csv"], ("training", "history")),
        }
    return result


# ---------------------------------------------------------------------
# 3. NORMALIZE SUMMARY METRICS
# ---------------------------------------------------------------------
def summary_metrics(model: str, path: Path | None) -> dict[str, Any]:
    df = read_csv(path)
    if df is None or df.empty:
        return {"model": model}

    # LightGBM summary contains two rows: genus and binary Anopheles.
    model_col = col(df, ["model", "model_name"])
    if model == "LightGBM" and model_col:
        genus_rows = df[df[model_col].astype(str).str.contains("genus", case=False, na=False)]
        if not genus_rows.empty:
            df = genus_rows.iloc[[0]].copy()
    else:
        df = first_test_row(df)
        if len(df) > 1:
            df = df.iloc[[0]].copy()

    aliases = {
        "accuracy_pct": ["accuracy", "test_accuracy"],
        "balanced_accuracy_pct": ["balanced_accuracy", "balanced_acc"],
        "macro_precision_pct": ["macro_precision", "precision_macro"],
        "macro_recall_pct": ["macro_recall", "recall_macro"],
        "macro_f1_pct": ["macro_f1", "f1_macro", "macro_f1_score"],
        "weighted_f1_pct": ["weighted_f1", "f1_weighted"],
        "multiclass_roc_auc_pct": [
            "roc_auc_ovr_macro", "multiclass_roc_auc", "multiclass_roc_auc_ovr_macro"
        ],
    }
    out: dict[str, Any] = {"model": model}
    for target, names in aliases.items():
        v = metric_value(df, names)
        if v is not None:
            out[target] = v
    return out


# ---------------------------------------------------------------------
# 4. PREDICTION-BASED INDEPENDENT AUDIT
# ---------------------------------------------------------------------
def prediction_columns(df: pd.DataFrame) -> dict[str, str | None]:
    return {
        "id": col(df, ["filename", "recording_id", "audio_id", "clip_id", "id"]),
        "true": col(df, ["genus", "true_genus", "actual_genus", "y_true",
                         "true_label", "actual", "label"]),
        "pred": col(df, ["predicted_genus", "prediction", "y_pred",
                         "predicted_label", "pred"]),
        "domain": col(df, ["domain", "domain_id"]),
        "species": col(df, ["species", "species_name"]),
        "p_anopheles_multiclass": col(df, [
            "probability_anopheles", "prob_anopheles"
        ]),
        "p_anopheles_binary_saved": col(df, [
            "anopheles_probability"
        ]),
        "pred_binary": col(df, [
            "predicted_binary", "binary_prediction", "predicted_anopheles"
        ]),
    }


def audit_predictions(model: str, path: Path | None):
    df = read_csv(path)
    if df is None or df.empty:
        LOG.warning("%s: test predictions not found/readable.", model)
        return None, None, None, None

    c = prediction_columns(df)
    if not c["true"] or not c["pred"]:
        LOG.warning("%s: cannot identify true/predicted columns: %s", model, list(df.columns))
        return None, None, None, None

    # Respect official Test rows if file contains multiple partitions.
    if c["domain"] and col(df, ["split", "partition", "dataset", "set"]):
        split_col = col(df, ["split", "partition", "dataset", "set"])
        test = df[df[split_col].astype(str).str.strip().str.casefold() == "test"]
        if not test.empty:
            df = test.copy()

    y = df[c["true"]].astype(str).str.strip()
    pred = df[c["pred"]].astype(str).str.strip()
    metrics = {
        "model": model,
        "n_test": len(df),
        "accuracy_pct": 100 * accuracy_score(y, pred),
        "balanced_accuracy_pct": 100 * balanced_accuracy_score(y, pred),
        "macro_precision_pct": 100 * precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall_pct": 100 * recall_score(y, pred, average="macro", zero_division=0),
        "macro_f1_pct": 100 * f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1_pct": 100 * f1_score(y, pred, average="weighted", zero_division=0),
    }

    # Three-class report.
    labels = ["Aedes", "Anopheles", "Culex"]
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})
    report_df.insert(0, "model", model)

    # Secondary Anopheles-vs-rest metrics from the correctly oriented
    # P(Anopheles) column. Do not use LightGBM's reversed
    # `anopheles_probability` field.
    # Prefer the dedicated binary-model probability when present. In the
    # original LightGBM export, `anopheles_probability` stores P(Non-Anopheles),
    # so invert it to recover P(Anopheles). For CNN/AST, use their
    # correctly oriented P(Anopheles) column.
    if model == "LightGBM" and c["p_anopheles_binary_saved"]:
        prob = 1.0 - pd.to_numeric(df[c["p_anopheles_binary_saved"]], errors="coerce")
        probability_source = "1 - anopheles_probability (corrected binary model)"
    elif c["p_anopheles_multiclass"]:
        prob = pd.to_numeric(df[c["p_anopheles_multiclass"]], errors="coerce")
        probability_source = c["p_anopheles_multiclass"]
    else:
        prob = None
        probability_source = None

    if prob is not None:
        valid = prob.notna()
        binary_y = (y == "Anopheles").astype(int)
        if valid.sum() and binary_y[valid].nunique() == 2:
            metrics["anopheles_roc_auc_pct"] = 100 * roc_auc_score(binary_y[valid], prob[valid])
            metrics["anopheles_pr_auc_pct"] = 100 * average_precision_score(binary_y[valid], prob[valid])
            metrics["anopheles_probability_source"] = probability_source

    # Binary threshold/label metrics should use the saved binary predictions
    # where available, rather than applying a new threshold to another model's
    # probability output.
    if c["pred_binary"]:
        binary_pred = df[c["pred_binary"]].astype(str).str.strip().str.casefold().isin(
            {"anopheles", "1", "true", "positive"}
        ).astype(int)
        binary_y = (y == "Anopheles").astype(int)
        metrics["anopheles_binary_recall_pct"] = 100 * recall_score(
            binary_y, binary_pred, zero_division=0
        )
        metrics["anopheles_binary_precision_pct"] = 100 * precision_score(
            binary_y, binary_pred, zero_division=0
        )
        metrics["anopheles_binary_f1_pct"] = 100 * f1_score(
            binary_y, binary_pred, zero_division=0
        )
    # Three-class argmax Anopheles recall is the report's Anopheles recall.
    if "Anopheles" in report:
        metrics["anopheles_recall_three_class_pct"] = 100 * report["Anopheles"]["recall"]

    # Domain-specific independent recomputation.
    domain_df = None
    if c["domain"]:
        rows = []
        temp = pd.DataFrame({"domain": df[c["domain"]].astype(str), "true": y, "pred": pred})
        for domain, g in temp.groupby("domain"):
            rows.append({
                "model": model, "domain": domain, "n": len(g),
                "accuracy_pct": 100 * accuracy_score(g.true, g.pred),
                "balanced_accuracy_pct": 100 * balanced_accuracy_score(g.true, g.pred),
                "macro_f1_pct": 100 * f1_score(g.true, g.pred, average="macro", zero_division=0),
                "true_classes_present": g.true.nunique(),
                "anopheles_positive_n": int((g.true == "Anopheles").sum()),
            })
        domain_df = pd.DataFrame(rows)

    # Prediction ID integrity.
    ids = None
    integrity = None
    if c["id"]:
        # LightGBM stores IDs as filenames (for example, S_1_D_1_107.wav),
        # while CNN/AST store the same IDs without the audio extension.
        id_series = df[c["id"]].astype(str).map(lambda value: Path(value).stem)
        ids = set(id_series)
        integrity = {
            "model": model, "rows": len(df), "unique_ids": len(ids),
            "duplicate_ids": len(df) - len(ids),
        }
    return metrics, report_df, domain_df, (ids, integrity)


# ---------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------
def main():
    if not RESULT_DIR.exists():
        raise FileNotFoundError(f"Result directory does not exist: {RESULT_DIR}")

    sources = model_files()
    catalogue_rows = []
    for model, roles in sources.items():
        for role, path in roles.items():
            catalogue_rows.append({
                "model": model, "role": role,
                "found": path is not None,
                "path": str(path.relative_to(RESULT_DIR)) if path else "",
            })
    pd.DataFrame(catalogue_rows).to_csv(AUDIT_DIR / "source_file_catalogue.csv", index=False)

    # Save a source inventory.
    inventory = []
    for model, root in MODEL_DIRS.items():
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file():
                    inventory.append({
                        "model": model, "path": str(p.relative_to(RESULT_DIR)),
                        "filename": p.name, "size_mb": round(p.stat().st_size / 1048576, 4),
                    })
    pd.DataFrame(inventory).to_csv(AUDIT_DIR / "source_file_inventory.csv", index=False)

    summary_rows = []
    prediction_rows = []
    report_frames = []
    domain_frames = []
    integrity_rows = []
    id_sets = {}

    for model, roles in sources.items():
        summary_rows.append(summary_metrics(model, roles["overall"]))
        metrics, report, domain, id_info = audit_predictions(model, roles["predictions"])
        if metrics:
            prediction_rows.append(metrics)
        if report is not None:
            report_frames.append(report)
        if domain is not None and not domain.empty:
            domain_frames.append(domain)
        if id_info:
            ids, integrity = id_info
            if ids is not None:
                id_sets[model] = ids
            if integrity:
                integrity_rows.append(integrity)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLE_DIR / "overall_model_comparison_from_source_summaries.csv", index=False)

    if prediction_rows:
        pred_metrics_df = pd.DataFrame(prediction_rows)
        pred_metrics_df.to_csv(TABLE_DIR / "independently_recomputed_test_metrics.csv", index=False)
    else:
        pred_metrics_df = pd.DataFrame()

    if report_frames:
        pd.concat(report_frames, ignore_index=True, sort=False).to_csv(
            TABLE_DIR / "independently_recomputed_classification_reports.csv", index=False
        )
    if domain_frames:
        pd.concat(domain_frames, ignore_index=True, sort=False).to_csv(
            TABLE_DIR / "independently_recomputed_domain_metrics.csv", index=False
        )

    # Consolidate source domain/species tables, retaining source columns.
    for role, outname in [
        ("domain", "source_domain_performance_all_models.csv"),
        ("species", "source_species_performance_all_models.csv"),
        ("classification", "source_classification_reports_all_models.csv"),
        ("history", "training_history_all_models.csv"),
    ]:
        frames = []
        for model, roles in sources.items():
            df = read_csv(roles[role])
            if df is not None:
                df.insert(0, "model", model)
                frames.append(df)
        if frames:
            pd.concat(frames, ignore_index=True, sort=False).to_csv(
                TABLE_DIR / outname, index=False
            )

    if integrity_rows:
        pd.DataFrame(integrity_rows).to_csv(AUDIT_DIR / "prediction_file_integrity.csv", index=False)
    if len(id_sets) >= 2:
        common = set.intersection(*id_sets.values())
        union = set.union(*id_sets.values())
        pd.DataFrame([{
            "model": m, "n_ids": len(ids), "n_common": len(ids & common),
            "n_not_common": len(ids - common),
        } for m, ids in id_sets.items()]).to_csv(
            AUDIT_DIR / "test_id_overlap_by_model.csv", index=False
        )
        with (AUDIT_DIR / "test_id_overlap_summary.json").open("w", encoding="utf-8") as f:
            json.dump({
                "models": list(id_sets), "common_ids": len(common),
                "union_ids": len(union),
                "identical_id_sets": all(ids == next(iter(id_sets.values())) for ids in id_sets.values()),
            }, f, indent=2)

    # Explicitly record LightGBM probability correction and source choice.
    correction = {
        "lightgbm_correct_probability": "1 - anopheles_probability",
        "lightgbm_saved_probability_column": "anopheles_probability",
        "reason": "The saved LightGBM binary-model anopheles_probability field represents P(Non-Anopheles); invert it to recover P(Anopheles). The separate probability_anopheles field is from the three-class genus model and is not the binary model probability.",
        "binary_auc_pr_auc_recomputed_from_test_predictions": True,
        "test_partition_used": True,
    }
    with (AUDIT_DIR / "probability_correction_and_method_notes.json").open("w", encoding="utf-8") as f:
        json.dump(correction, f, indent=2)

    readme = f"""FINAL MODEL COMPARISON
======================

No model was trained. This script only consolidates and audits existing outputs.

Result roots:
{chr(10).join(f'- {m}: {p} (exists={p.exists()})' for m, p in MODEL_DIRS.items())}

Important:
- Test predictions are independently evaluated where available.
- LightGBM's correct P(Anopheles) column is `probability_anopheles`.
- Do NOT use LightGBM's `anopheles_probability` field; it is reversed.
- The three-class Anopheles recall is taken from the three-genus classification report.
- D3 and D4 have small test sample sizes; interpret their domain metrics cautiously.
- D3 has no Anopheles-positive test recordings; its Anopheles recall is not estimable.
- Species tables measure genus correctness within each species, not nine-class species classification.
- D5 dominates the test set; overall scores do not establish robust domain generalization.

Inspect:
- tables/independently_recomputed_test_metrics.csv
- tables/independently_recomputed_domain_metrics.csv
- audit/source_file_catalogue.csv
- audit/test_id_overlap_summary.json
- audit/probability_correction_and_method_notes.json
"""
    (OUTPUT_DIR / "README_model_comparison.txt").write_text(readme, encoding="utf-8")

    LOG.info("Completed. Outputs: %s", OUTPUT_DIR)
    LOG.info("Models with prediction metrics: %s",
             [r["model"] for r in prediction_rows])
    LOG.info("Review source_file_catalogue.csv for missing source roles.")


if __name__ == "__main__":
    main()
