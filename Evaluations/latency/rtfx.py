"""
Inference speed of the whole pipeline, per front end: latency and inverse real-time factor (RTFx).

Every utterance goes through what transcribe() does, with no cached features:
    level calibration (optional, CALIBRATE_LEVEL) → front end (extract) → post + normalization
    → model + greedy CTC decoding
Each stage is timed on its own, so the front end's share of the total is visible.

    RTFx = seconds of audio / seconds of processing      (higher is faster; 100 = 1 h of audio in 36 s)

Measured at each batch size in BATCH_SIZES: batch size 1 gives the latency of one utterance
(median and 90th percentile), larger batches give throughput. A WER sanity check per run must match
the model's cached test score, which shows the uncached pipeline is the one that was evaluated.

Fair timing:
    * Audio is decoded into memory before any clock starts (disk and FLAC decoding are not timed).
    * CARFAC (JAX) compiles once per input shape (batch size × whole seconds of padded audio). Every
      shape the run will need is compiled first and reported separately as compile time.
    * WARMUP_BATCHES untimed batches per model and batch size (CUDA kernels, allocator).
    * The GPU is synchronized before a clock stops (torch.cuda.synchronize; CARFAC's output is
      copied to the host inside extract_batch, which waits for JAX).
    * Ask Slurm for one fixed GPU type, so the numbers are comparable (e.g. --gres=gpu:a100:1).
      DEVICE = "cpu" runs everything on the CPU, JAX included (deployment angle).

Set the globals below and press Run in VS Code, or submit Evaluations/latency/rtfx.sbatch
(GPU run; its header shows the CPU run too).

Outputs in results/latency/<NAME>_<device>/:
    summary.csv     one row per front end and batch size: RTFx (total, front end, model), latency, WER
    timings.csv     one row per batch: audio seconds and the time of each stage
    tables.tex      the summary as a LaTeX table
    env.txt         GPU / CPU, library versions and settings, for the methods section

Author: Eric Oliveira
Date: 11/25/2026 

* Written with the help of Claude *

"""

import os
import sys
from pathlib import Path

# =============================================================================
# SETTINGS
# =============================================================================

# Workspace root (holds models/ and results/): $ASRLIB_ROOT, else the folder you launch from
ROOT = Path(os.environ.get("ASRLIB_ROOT", Path().resolve()))

# Trained models by config hash, with their label 
MODELS = {
    "984ff9": "CARFAC",
    "4e680e": "Log-mel",
    "1376d5": "MFCC",
}

# Output folder: results/latency/<NAME>_<device>/
NAME = "conformer_360h"

SPLIT = "test"

# Utterances timed; None = the whole split (test-clean: 2620 utterances, 5.4 h)
MAX_UTTS = None

# Batch sizes to measure: 1 = latency per utterance, larger = throughput
BATCH_SIZES = (1, 16)

# "cuda" or "cpu"; None = cuda if available. "cpu" also keeps JAX (CARFAC) on the CPU.
# $RTFX_DEVICE overrides it (the sbatch file uses that for the CPU run)
DEVICE = "cuda" #os.environ.get("RTFX_DEVICE") or None

# Run torchaudio's log-mel / MFCC on the GPU too. False = as asrlib does (on the CPU)
TORCHAUDIO_ON_GPU = False

# Scale each utterance to the training level (65 dB SPL) first, as transcribe() does. False = feed the
# audio at its recorded level: no whole-utterance RMS needed (streaming-friendly), but the WER changes,
# CARFAC's most (it is level-sensitive); the WER check then reports the difference instead of a match.
# Output goes to a separate folder (<NAME>_<device>_nocal)
CALIBRATE_LEVEL = True

# CPU threads for PyTorch (match --cpus-per-task, so CPU numbers are reproducible)
CPU_THREADS = 8

# Untimed batches per model and batch size, before timing starts
WARMUP_BATCHES = 5

# Folders searched for <name>_meta.json, in order
SEARCH_DIRS = ["models", "Backup_Models"]


# =============================================================================
# Imports (after the settings: JAX must see JAX_PLATFORMS before it is imported)
# =============================================================================

if DEVICE == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
# JAX takes GPU memory only as needed, leaving the rest to PyTorch
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from asrlib import ASR
from asrlib.conditions import set_level
from asrlib.constants import HOP_LENGTH, SAMPLE_RATE
from asrlib.frontends import CARFAC
from asrlib.metrics import error_rate

# Print immediately, line by line, even into a Slurm log
sys.stdout.reconfigure(line_buffering=True)


# =============================================================================
# Helpers
# =============================================================================

def find_pt(config_hash: str) -> Path:
    """The .pt of the model with this config hash (the first copy found)."""
    for folder in SEARCH_DIRS:
        for meta in sorted((ROOT / folder).rglob(f"*_{config_hash}_meta.json")):
            pt = meta.with_name(meta.name.replace("_meta.json", ".pt"))
            if pt.exists():
                return pt
    sys.exit(f"No .pt for config hash {config_hash} in {SEARCH_DIRS}")


def cached_wer(pt: Path) -> float | None:
    """The model's own test-clean WER from its meta, for the sanity check."""
    meta = json.loads(pt.with_name(pt.stem + "_meta.json").read_text())
    entry = meta.get("evaluations", {}).get(f"{SPLIT}/clean")
    return entry["wer"] if entry else None


def sync(device: torch.device) -> None:
    """Wait for queued GPU work, so a clock measures work done, not work launched."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def plan(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Utterance indices per batch: corpus order at batch size 1, sorted by length otherwise
    (as transcribe() does, so padding stays small)."""
    order = list(range(len(lengths))) if batch_size == 1 else sorted(range(len(lengths)), key=lengths.__getitem__)
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def carfac_shapes(batches: list[list[int]], lengths: list[int], chunk: int) -> set[tuple[int, int]]:
    """Every (batch size, padded samples) CARFAC will compile for: extract_batch pads to whole seconds."""
    return {(len(b), -(-(max(lengths[i] for i in b) + HOP_LENGTH) // chunk) * chunk) for b in batches}


def compile_carfac(fe: CARFAC, shapes: set[tuple[int, int]]) -> float:
    """Compile CARFAC for every shape up front; returns the seconds it took."""
    t0 = time.perf_counter()
    for shape in sorted(shapes):
        np.asarray(fe._batched(fe._jnp.zeros(shape, fe._jnp.float32)))      # Blocks until compiled and run
    return time.perf_counter() - t0


def run_batch(asr: ASR, waves: list[torch.Tensor], gpu_frontend: bool) -> tuple[list[str], dict]:
    """One batch through the whole pipeline; returns the texts and the seconds per stage."""
    dev = asr.device
    t = {}

    # 1. Level calibration to the training level (what transcribe() does first), unless switched off
    t0 = time.perf_counter()
    if CALIBRATE_LEVEL:
        waves = [set_level(w, asr.featurizer.train_level_db_spl) for w in waves]
    t["level"] = time.perf_counter() - t0

    # 2. Front end: CARFAC runs the batch at once (JAX); torchaudio front ends one utterance at a time
    t0 = time.perf_counter()
    if gpu_frontend:
        waves = [w.to(dev, non_blocking=True) for w in waves]
    raws = asr.frontend.extract_batch(waves)
    sync(dev)
    t["frontend"] = time.perf_counter() - t0

    # 3. Post (log / identity) and global normalization, per utterance
    t0 = time.perf_counter()
    feats = [asr.featurizer.from_raw(r) for r in raws]
    sync(dev)
    t["post"] = time.perf_counter() - t0

    # 4. Pad, move to the device, encoder + CTC, greedy decoding back to text
    t0 = time.perf_counter()
    batch = pad_sequence(feats, batch_first=True).to(dev, non_blocking=True)
    lens = torch.tensor([f.shape[0] for f in feats], device=dev)
    texts = [asr.tokenizer.decode(ids) for ids in asr.model.decode(batch, lens)]   # decode() copies to the CPU
    t["model"] = time.perf_counter() - t0

    t["total"] = sum(t.values())
    return texts, t


# =============================================================================
# Run
# =============================================================================

@torch.inference_mode()
def main():
    torch.set_num_threads(CPU_THREADS)
    device = torch.device(DEVICE or ("cuda" if torch.cuda.is_available() else "cpu"))
    tag = "gpu" if device.type == "cuda" else "cpu"
    out = ROOT / "results" / "latency" / (f"{NAME}_{tag}" + ("" if CALIBRATE_LEVEL else "_nocal"))
    out.mkdir(parents=True, exist_ok=True)

    # Models first (cheap), then the audio once, shared by all models
    pts = {label: find_pt(h) for h, label in MODELS.items()}
    first = ASR.load(next(iter(pts.values())), root=ROOT, device=device)
    corpus = first.corpus(SPLIT)
    n = len(corpus) if MAX_UTTS is None else min(MAX_UTTS, len(corpus))
    print(f"Decoding {n} {SPLIT} utterances into memory...")
    utts = [corpus[i] for i in range(n)]
    waves = [u.wave.float().contiguous() for u in utts]
    lengths = [len(w) for w in waves]
    del first
    print(f"  {sum(lengths) / SAMPLE_RATE / 3600:.2f} h of audio, {min(lengths) / SAMPLE_RATE:.1f}–"
          f"{max(lengths) / SAMPLE_RATE:.1f} s per utterance\n")

    rows, summary = [], []
    for h, label in MODELS.items():
        asr = ASR.load(pts[label], root=ROOT, device=device)
        asr.model.eval()
        refs = [asr.tokenizer.normalize(u.text) for u in utts]
        is_carfac = isinstance(asr.frontend, CARFAC)

        # torchaudio front ends on the GPU: move their transforms and the normalization statistics
        gpu_frontend = TORCHAUDIO_ON_GPU and device.type == "cuda" and not is_carfac
        if gpu_frontend:
            for attr in ("melspec", "mfcc"):
                if hasattr(asr.frontend, attr):
                    setattr(asr.frontend, attr, getattr(asr.frontend, attr).to(device))
        if asr.normalizer.mean is not None:
            target = device if gpu_frontend else torch.device("cpu")
            asr.normalizer.mean, asr.normalizer.std = asr.normalizer.mean.to(target), asr.normalizer.std.to(target)

        for bs in BATCH_SIZES:
            batches = plan(lengths, bs)

            # CARFAC: compile every shape this run needs, before any clock
            compile_s = 0.0
            if is_carfac:
                shapes = carfac_shapes(batches, lengths, asr.frontend.CHUNK)
                print(f"{label} ({h}), batch {bs}: compiling CARFAC for {len(shapes)} shapes...")
                compile_s = compile_carfac(asr.frontend, shapes)

            # Warm-up: untimed
            for b in batches[:WARMUP_BATCHES]:
                run_batch(asr, [waves[i] for i in b], gpu_frontend)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            # Timed run over every utterance
            hyps = [""] * n
            for k, b in enumerate(batches):
                texts, t = run_batch(asr, [waves[i] for i in b], gpu_frontend)
                for i, text in zip(b, texts):
                    hyps[i] = text
                audio_s = sum(lengths[i] for i in b) / SAMPLE_RATE
                rows.append({"frontend": label, "config_hash": h, "batch_size": bs, "batch": k,
                             "n_utts": len(b), "audio_s": audio_s, **{f"{s}_s": v for s, v in t.items()}})

            # Summary for this model and batch size
            df = pd.DataFrame([r for r in rows if r["config_hash"] == h and r["batch_size"] == bs])
            audio = df.audio_s.sum()
            wer = error_rate(hyps, refs)
            ref_wer = cached_wer(pts[label])
            s = {"frontend": label, "config_hash": h, "batch_size": bs, "n_utts": n, "audio_h": audio / 3600,
                 "rtfx_total": audio / df.total_s.sum(),
                 "rtfx_frontend": audio / df.frontend_s.sum(),
                 "rtfx_model": audio / df.model_s.sum(),
                 "frontend_share": df.frontend_s.sum() / df.total_s.sum(),
                 "latency_median_ms": 1000 * df.total_s.median() if bs == 1 else np.nan,
                 "latency_p90_ms": 1000 * df.total_s.quantile(0.9) if bs == 1 else np.nan,
                 "carfac_compile_s": compile_s if is_carfac else np.nan,
                 "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else np.nan,
                 "calibrate_level": CALIBRATE_LEVEL, "wer": wer, "wer_cached": ref_wer}
            summary.append(s)
            if ref_wer is None:
                check = ""
            elif not CALIBRATE_LEVEL:
                check = f" (cached, calibrated: {ref_wer:.2%}; {100 * (wer - ref_wer):+.2f} points without calibration)"
            elif abs(wer - ref_wer) < 0.002:
                check = " ✓ matches cached"
            else:
                check = f" ✗ cached {ref_wer:.2%}: check the pipeline"
            print(f"{label:8s} batch {bs:3d}: RTFx {s['rtfx_total']:8.1f} (front end {s['rtfx_frontend']:8.1f}, "
                  f"model {s['rtfx_model']:8.1f}; front end {s['frontend_share']:.0%} of the time)"
                  + (f", latency {s['latency_median_ms']:.0f} ms median / {s['latency_p90_ms']:.0f} ms p90"
                     if bs == 1 else "") + f"; WER {wer:.2%}{check}")

            # Save as we go, so a job that dies keeps what it finished
            pd.DataFrame(rows).to_csv(out / "timings.csv", index=False)
            pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)

        del asr
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print()

    write_table(pd.DataFrame(summary), out, tag)
    write_env(out, device)
    print(f"Saved to {out}")


def write_table(df: pd.DataFrame, out: Path, tag: str) -> None:
    """RTFx per front end (rows) and batch size, plus batch-1 latency."""
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             rf"\caption{{Inference speed on {SPLIT}-clean ({tag.upper()}"
             + ("" if CALIBRATE_LEVEL else ", no level calibration")
             + r"), whole pipeline without cached features. "
             r"RTFx = audio duration / processing time (higher is faster). Latency per utterance at batch size 1.}",
             r"\label{tab:rtfx}",
             r"\begin{tabular}{l r r r r r}", r"\toprule",
             r"Front end & Batch & RTFx & RTFx front end & Front-end share & Latency median / p90 (ms) \\",
             r"\midrule"]
    for _, r in df.iterrows():
        lat = f"{r.latency_median_ms:.0f} / {r.latency_p90_ms:.0f}" if r.batch_size == 1 else "--"
        lines.append(f"{r.frontend} & {r.batch_size} & {r.rtfx_total:.1f} & {r.rtfx_frontend:.1f} & "
                     f"{100 * r.frontend_share:.0f}\\,\\% & {lat} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "tables.tex").write_text("\n".join(lines))


def write_env(out: Path, device: torch.device) -> None:
    """Hardware, versions and settings: the numbers mean nothing without them."""
    import jax
    import torchaudio
    lines = [f"device        {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""),
             f"cpu           {platform.processor() or platform.machine()}, {os.cpu_count()} cores visible, "
             f"torch threads {CPU_THREADS}",
             f"jax devices   {jax.devices()}",
             f"versions      python {platform.python_version()}, torch {torch.__version__}, "
             f"torchaudio {torchaudio.__version__}, jax {jax.__version__}",
             f"settings      split {SPLIT}, utterances {MAX_UTTS or 'all'}, batch sizes {BATCH_SIZES}, "
             f"warm-up batches {WARMUP_BATCHES}, torchaudio on GPU {TORCHAUDIO_ON_GPU}, "
             f"level calibration {CALIBRATE_LEVEL}",
             f"models        {MODELS}",
             f"slurm job     {os.environ.get('SLURM_JOB_ID', '-')} on {platform.node()}"]
    (out / "env.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()