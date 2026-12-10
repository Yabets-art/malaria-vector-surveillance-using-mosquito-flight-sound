#!/usr/bin/env python3
"""
08_predict.py
Surveillance inference with the selected model (custom CNN from Script 05).

Takes one .wav file or a folder of .wav files (searched recursively), and
writes one row per recording with:
  - predicted genus (Aedes / Anopheles / Culex)
  - genus probabilities
  - P(Anopheles) and a malaria-vector flag at a chosen threshold

Preprocessing and model architecture are imported directly from
05_deep_learning.py, so inference matches training exactly:
mono -> 8 kHz -> 0.625 s clips (5,000 samples) -> per-clip log-mel -> CNN.

Long recordings:
  Recordings longer than 0.625 s are split into overlapping 0.625 s windows
  (50% hop by default). Window probabilities are averaged to give the
  recording-level prediction. Use --long-audio center to reproduce the
  single centre crop used during training/evaluation instead.

Usage (from the repository root):
  python Malaria-vector/Script/08_predict.py --input path/to/recordings
  python Malaria-vector/Script/08_predict.py --input clip.wav --threshold 0.4
  python Malaria-vector/Script/08_predict.py --input recs/ --save-windows

Outputs (default: Malaria-vector/result/predictions/<run_name>/):
  predictions.csv          one row per recording
  window_predictions.csv   one row per window (only with --save-windows)
  summary.json             counts, flagged recordings, run configuration
  08_predict.log

Interpretation:
  Predictions are screening evidence. Accuracy on recordings from devices
  or environments unlike the training data can be much lower (see the
  per-domain results from Script 07). Confirm flagged Anopheles detections
  entomologically before acting on them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly


# =============================================================================
# 1. PATHS AND SHARED CODE FROM SCRIPT 05
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent                      # Malaria-vector
DEFAULT_CHECKPOINT = (
    PROJECT_DIR / "result" / "deep_learning" / "models" / "best_mosquito_cnn.pt"
)
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "result" / "predictions"
AUDIO_EXTENSIONS = {".wav"}


def load_cnn_module():
    """Import 05_deep_learning.py (its name starts with a digit)."""
    path = SCRIPT_DIR / "05_deep_learning.py"
    if not path.exists():
        raise FileNotFoundError(f"Required training script not found: {path}")
    spec = importlib.util.spec_from_file_location("cnn_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # main() is guarded, so nothing trains.
    return module


cnn = load_cnn_module()
SAMPLE_RATE: int = cnn.SAMPLE_RATE
TARGET_LENGTH: int = cnn.TARGET_LENGTH
ANOPHELES = "Anopheles"


# =============================================================================
# 2. ARGUMENTS AND LOGGING
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict mosquito genus and flag malaria vectors (Anopheles) "
                    "from flight-sound recordings using the selected CNN."
    )
    parser.add_argument("--input", "-i", required=True, type=Path,
                        help="A .wav file or a folder searched recursively for .wav files.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Trained CNN checkpoint from Script 05 (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output folder (default: result/predictions/<run-name>).")
    parser.add_argument("--run-name", default=None,
                        help="Name for this run (default: timestamp).")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="P(Anopheles) at or above which a recording is flagged "
                             "as a malaria vector. Lower it to favour recall "
                             "(default: %(default)s, the value used in evaluation).")
    parser.add_argument("--long-audio", choices=["windows", "center"], default="windows",
                        help="How to handle recordings longer than 0.625 s: average over "
                             "sliding windows, or take a single centre crop as in "
                             "training (default: %(default)s).")
    parser.add_argument("--window-hop", type=float, default=0.5,
                        help="Window hop as a fraction of the 0.625 s window "
                             "(default: %(default)s = 50%% overlap).")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Windows per forward pass (default: %(default)s).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Compute device (default: %(default)s).")
    parser.add_argument("--save-windows", action="store_true",
                        help="Also write per-window predictions.")
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    if not 0.0 < args.window_hop <= 1.0:
        parser.error("--window-hop must be in (0, 1].")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    return args


def setup_logging(log_file: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


# =============================================================================
# 3. MODEL LOADING
# =============================================================================

def resolve_device(choice: str) -> torch.device:
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available.")
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the CNN first: python Malaria-vector/Script/05_deep_learning.py"
        )

    # Local checkpoint produced by Script 05; it stores a plain config dict.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    class_names = list(checkpoint.get("class_names", cnn.CLASS_NAMES))
    if ANOPHELES not in class_names:
        raise ValueError(f"Checkpoint classes do not include {ANOPHELES}: {class_names}")

    config = checkpoint.get("config", {})
    expected = {
        "sample_rate": cnn.SAMPLE_RATE,
        "clip_seconds": cnn.CLIP_SECONDS,
        "n_mels": cnn.N_MELS,
        "n_fft": cnn.N_FFT,
        "hop_length": cnn.HOP_LENGTH,
    }
    mismatched = {k: (config[k], v) for k, v in expected.items()
                  if k in config and config[k] != v}
    if mismatched:
        raise ValueError(
            "Checkpoint preprocessing differs from 05_deep_learning.py "
            f"(checkpoint, script): {mismatched}"
        )

    model = cnn.MosquitoCNN(n_classes=len(class_names)).to(device)
    frontend = cnn.LogMelFrontend().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    frontend.load_state_dict(checkpoint["frontend_state_dict"])
    model.eval()
    frontend.eval()

    info = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "best_validation_macro_f1": _to_float(checkpoint.get("best_validation_macro_f1")),
        "class_names": class_names,
    }
    return model, frontend, class_names, info


def _to_float(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


# =============================================================================
# 4. AUDIO -> WINDOWS
# =============================================================================

def find_audio_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(f"Not a .wav file: {input_path}")
        return [input_path]
    if input_path.is_dir():
        files = sorted(p for p in input_path.rglob("*")
                       if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"No .wav files found under {input_path}")
        return files
    raise FileNotFoundError(f"Input does not exist: {input_path}")


def to_mono_8k(audio: np.ndarray, source_sr: int) -> np.ndarray:
    """Mono + resample to 8 kHz, without cropping (same steps as Script 05)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim > 2:
        audio = audio.reshape(audio.shape[0], -1).mean(axis=1)
    if source_sr != SAMPLE_RATE:
        gcd = math.gcd(int(source_sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // gcd, int(source_sr) // gcd)
    return np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_windows(audio_8k: np.ndarray, mode: str, hop_fraction: float
                 ) -> Tuple[np.ndarray, List[float]]:
    """Return [n_windows, 5000] clips and each window's start time (s).

    Every clip passes through Script 05's standardize_waveform, so padding
    and cropping are identical to training.
    """
    n = len(audio_8k)
    if n <= TARGET_LENGTH or mode == "center":
        clip = cnn.standardize_waveform(audio_8k, SAMPLE_RATE)
        start = max(0, (n - TARGET_LENGTH) // 2)
        return clip[None, :], [start / SAMPLE_RATE]

    hop = max(1, int(round(TARGET_LENGTH * hop_fraction)))
    starts = list(range(0, n - TARGET_LENGTH + 1, hop))
    if starts[-1] != n - TARGET_LENGTH:       # cover the tail of the recording
        starts.append(n - TARGET_LENGTH)
    clips = np.stack([audio_8k[s:s + TARGET_LENGTH] for s in starts])
    return clips.astype(np.float32), [s / SAMPLE_RATE for s in starts]


# =============================================================================
# 5. INFERENCE
# =============================================================================

@torch.no_grad()
def predict_windows(model, frontend, clips: np.ndarray, device: torch.device,
                    batch_size: int) -> np.ndarray:
    probs = []
    for i in range(0, len(clips), batch_size):
        wave = torch.from_numpy(clips[i:i + batch_size]).to(device)
        logits = model(frontend(wave))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def run(args: argparse.Namespace) -> None:
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / run_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir / "08_predict.log")

    start_time = time.time()
    device = resolve_device(args.device)
    logging.info("=" * 78)
    logging.info("08 PREDICT: MALARIA VECTOR SURVEILLANCE INFERENCE (CNN)")
    logging.info("Python: %s | PyTorch: %s | Device: %s",
                 platform.python_version(), torch.__version__, device)
    logging.info("=" * 78)

    model, frontend, class_names, model_info = load_model(args.checkpoint, device)
    anopheles_idx = class_names.index(ANOPHELES)
    logging.info("Model: %s (epoch %s, validation macro-F1 %s)",
                 args.checkpoint.name, model_info["epoch"],
                 model_info["best_validation_macro_f1"])

    input_path = args.input.resolve()
    files = find_audio_files(input_path)
    base_dir = input_path if input_path.is_dir() else input_path.parent
    logging.info("Recordings found: %s | long-audio mode: %s | threshold: %.3f",
                 f"{len(files):,}", args.long_audio, args.threshold)

    rows, window_rows = [], []
    for k, path in enumerate(files, start=1):
        rel = path.relative_to(base_dir).as_posix()
        row = {"file": rel, "file_id": path.stem, "status": "ok", "error": ""}
        try:
            audio, sr = sf.read(path, dtype="float32", always_2d=False)
            audio_8k = to_mono_8k(audio, sr)
            if audio_8k.size == 0:
                raise ValueError("empty audio")
            clips, starts = make_windows(audio_8k, args.long_audio, args.window_hop)
            probs = predict_windows(model, frontend, clips, device, args.batch_size)
        except Exception as exc:  # keep going; report the bad file
            logging.warning("Skipped %s: %s", rel, exc)
            row.update(status="error", error=str(exc))
            rows.append(row)
            continue

        mean_probs = probs.mean(axis=0)
        pred_idx = int(mean_probs.argmax())
        p_anoph = float(mean_probs[anopheles_idx])
        window_flags = probs[:, anopheles_idx] >= args.threshold

        row.update({
            "source_sample_rate": int(sr),
            "duration_s": round(len(audio_8k) / SAMPLE_RATE, 4),
            "n_windows": len(clips),
            "predicted_genus": class_names[pred_idx],
            "confidence": float(mean_probs[pred_idx]),
            **{f"prob_{c.lower()}": float(mean_probs[j])
               for j, c in enumerate(class_names)},
            "anopheles_probability": p_anoph,
            "malaria_vector_flag": bool(p_anoph >= args.threshold),
            "anopheles_window_fraction": float(window_flags.mean()),
        })
        rows.append(row)

        if args.save_windows:
            for w, (start_s, p) in enumerate(zip(starts, probs)):
                window_rows.append({
                    "file": rel,
                    "window": w,
                    "start_s": round(start_s, 4),
                    "end_s": round(start_s + TARGET_LENGTH / SAMPLE_RATE, 4),
                    "predicted_genus": class_names[int(p.argmax())],
                    **{f"prob_{c.lower()}": float(p[j])
                       for j, c in enumerate(class_names)},
                    "malaria_vector_flag": bool(p[anopheles_idx] >= args.threshold),
                })

        if k % 500 == 0 or k == len(files):
            logging.info("Processed %s / %s", f"{k:,}", f"{len(files):,}")

    # ------------------------------------------------------------------ outputs
    pred_df = pd.DataFrame(rows)
    pred_path = output_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    if args.save_windows:
        pd.DataFrame(window_rows).to_csv(output_dir / "window_predictions.csv", index=False)

    ok = pred_df[pred_df["status"] == "ok"]
    n_flagged = int(ok["malaria_vector_flag"].sum()) if len(ok) else 0
    summary = {
        "run_name": run_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "input": str(input_path),
        "model": model_info,
        "settings": {
            "threshold": args.threshold,
            "long_audio": args.long_audio,
            "window_hop_fraction": args.window_hop,
            "window_seconds": cnn.CLIP_SECONDS,
            "sample_rate": SAMPLE_RATE,
            "device": str(device),
        },
        "recordings_total": len(pred_df),
        "recordings_predicted": len(ok),
        "recordings_failed": int((pred_df["status"] == "error").sum()),
        "predicted_genus_counts": (
            ok["predicted_genus"].value_counts().reindex(class_names, fill_value=0)
            .astype(int).to_dict() if len(ok) else {c: 0 for c in class_names}
        ),
        "malaria_vector_flagged": n_flagged,
        "malaria_vector_flagged_pct": round(100 * n_flagged / len(ok), 2) if len(ok) else 0.0,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "caution": ("Screening output. Performance may drop on devices/environments "
                    "unlike the training data; confirm Anopheles detections."),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logging.info("-" * 78)
    logging.info("Predicted: %s | failed: %s",
                 f"{summary['recordings_predicted']:,}", summary["recordings_failed"])
    logging.info("Genus counts: %s", summary["predicted_genus_counts"])
    logging.info("Malaria-vector flagged (P(Anopheles) >= %.2f): %s (%.2f%%)",
                 args.threshold, f"{n_flagged:,}", summary["malaria_vector_flagged_pct"])
    logging.info("Predictions: %s", pred_path)
    logging.info("Done in %.1f s", summary["elapsed_seconds"])


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
