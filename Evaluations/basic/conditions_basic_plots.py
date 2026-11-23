"""
One figure for the thesis: error rate vs SNR (one noise, high SNR on the left) and/or vs speech level,
one line per front end, chosen by config hash.

Set the globals below and press Run in VS Code (or `python frontend_figure.py`). Needs no GPU: it finds
each model's meta by config hash in models/ and Backup_Models/ (subfolders included) and reads the
per-utterance results that benchmark_model.py wrote to results/<name>/per_utt/.

Output: results/figures/<NAME>_<metric>.png / .pdf (e.g. transformer_ctc_100h_wer.pdf);
with one panel, <NAME>_<metric>_snr or _level

For tables, every noise and the missing-condition report, use frontend_conditions.py.

Author: Eric Oliveira
Date: 11/22/2026

* Written with the help of Claude *

"""

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # Draw to files: works on Quest without a display
import matplotlib.pyplot as plt
import pandas as pd


# =============================================================================
# SETTINGS
# =============================================================================

# Workspace root (holds models/ and results/): $ASRLIB_ROOT, else the folder you launch from
ROOT = Path(os.environ.get("ASRLIB_ROOT", Path().resolve()))

# Models by config hash, with their legend label (order = legend order)
MODELS = {
    "0b1a55": "CARFAC",
    "44568e": "Log-mel",
    "9c4af7": "MFCC",
}

# File name: results/figures/<NAME>_<METRIC>.png
NAME = "conformer_ctc_100h"

# Error rate to plot: "wer", "cer", "per" or "wpfer" (PER and WPFER need g2p_en and panphon
# if the CSVs predate them)
METRIC = "wer"

# Panels, left to right: "snr", "level", or both
PANELS = ("snr", "level")

# Noise in the SNR panel
NOISE = "white"

SPLIT = "test"

# SNRs and levels to show; None = every one scored
SNRS = None                                # e.g. (40, 30, 20, 10, 5, 0, -5, -10)
LEVELS = None                              # e.g. (35, 45, 55, 65, 75, 85, 95)

# Training level (the speech level of every noisy condition), or the multi-level range (shaded)
TRAIN_LEVEL_DB = 65
TRAIN_LEVEL_RANGE = None                   # e.g. (45, 85)

# Dashed line per front end at its clean score, in the SNR panel
SHOW_CLEAN = True

# y-axis limits in %; None = from 0 to a little above the highest point
YLIM = None                                # e.g. (0, 100)

# Folders searched for <name>_meta.json, in order
SEARCH_DIRS = ["models", "Backup_Models"]


# =============================================================================
# Helpers
# =============================================================================

# Per-utterance columns: errors and reference length for each metric (corpus rate = Σ errors / Σ length)
COLUMNS = {"wer": ("w_err", "w_ref"), "cer": ("c_err", "c_ref"), "per": ("p_err", "p_ref"),
           "wpfer": ("pf_err", "p_ref")}

NOISE_NAMES = {"white": "White noise", "car": "Car", "cafeteria": "Cafeteria", "office": "Office",
               "kitchen": "Kitchen", "babble": "Babble"}


def load(config_hash: str) -> dict:
    """The meta of the model with this config hash (the first copy found)."""
    for folder in SEARCH_DIRS:
        hits = sorted((ROOT / folder).rglob(f"*_{config_hash}_meta.json"))
        if hits:
            print(f"  {config_hash}: {hits[0].relative_to(ROOT)}")
            return json.loads(hits[0].read_text())
    sys.exit(f"No model with config hash {config_hash} in {SEARCH_DIRS}")


def score(path: Path) -> float:
    """Corpus-level METRIC (%) from one per-utterance CSV."""
    err, ref = COLUMNS[METRIC]
    df = pd.read_csv(path, dtype={"utt_id": str, "ref": str, "hyp": str}, keep_default_na=False)
    if err not in df.columns or ref not in df.columns or (df[err] == "").any():
        # Older CSVs: recompute the missing columns from ref and hyp
        from asrlib.metrics import add_error_columns
        df = add_error_columns(df)
    return 100 * pd.to_numeric(df[err]).sum() / pd.to_numeric(df[ref]).sum()


def scores(meta: dict) -> tuple[dict, dict]:
    """({SNR: %} for NOISE, {level: %} for clean speech) of one model."""
    snr, level = {}, {}
    for path in sorted((ROOT / "results" / meta["name"] / "per_utt").glob(f"{SPLIT}__*.csv")):
        cond = path.stem.split("__", 1)[1]
        if cond == "clean":
            level[TRAIN_LEVEL_DB] = score(path)
        elif m := re.fullmatch(r"clean@(-?\d+(?:\.\d+)?)dBSPL", cond):
            level[float(m.group(1))] = score(path)
        elif m := re.fullmatch(rf"{NOISE}@(-?\d+(?:\.\d+)?)dB", cond):
            snr[float(m.group(1))] = score(path)
    if SNRS is not None:
        snr = {s: v for s, v in snr.items() if s in SNRS}
    if LEVELS is not None:
        level = {lv: v for lv, v in level.items() if lv in LEVELS}
    return snr, level


# =============================================================================
# Run
# =============================================================================

def main():
    data = {label: scores(load(h)) for h, label in MODELS.items()}
    colors = {label: f"C{i}" for i, label in enumerate(data)}
    for label, (snr, level) in data.items():
        print(f"  {label:10s} {len(snr)} SNRs ({NOISE}), {len(level)} levels")

    panels = [p for p in PANELS if any(d[0 if p == "snr" else 1] for d in data.values())]
    if not panels:
        sys.exit(f"No {SPLIT} scores for {NOISE} or levels: run benchmark_model.py first")
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), sharey=True, squeeze=False)
    top = 0

    for ax, panel in zip(axes[0], panels):
        for label, (snr, level) in data.items():
            points = snr if panel == "snr" else level
            if not points:
                continue
            x = sorted(points)
            ax.plot(x, [points[k] for k in x], marker="o", ms=4, color=colors[label], label=label)
            top = max(top, *points.values())
            # Clean score (training level) as a dashed reference in the SNR panel
            if panel == "snr" and SHOW_CLEAN and TRAIN_LEVEL_DB in level:
                ax.axhline(level[TRAIN_LEVEL_DB], color=colors[label], ls="--", lw=1, alpha=0.6)

        if panel == "snr":
            ax.set_xticks(sorted({s for d in data.values() for s in d[0]}))
            ax.invert_xaxis()            # High SNR (easy) on the left
            ax.set_xlabel("SNR (dB)")
            ax.set_title(f"{NOISE_NAMES.get(NOISE, NOISE)} at {TRAIN_LEVEL_DB} dB SPL"
                         + (" (dashed: clean)" if SHOW_CLEAN else ""), fontsize=10)
        else:
            if TRAIN_LEVEL_RANGE:
                ax.axvspan(*TRAIN_LEVEL_RANGE, color="gray", alpha=0.12, lw=0)
                trained = f"{TRAIN_LEVEL_RANGE[0]:g}–{TRAIN_LEVEL_RANGE[1]:g}"
            else:
                ax.axvline(TRAIN_LEVEL_DB, color="gray", lw=0.8, ls=":")
                trained = f"{TRAIN_LEVEL_DB:g}"
            ax.set_xticks(sorted({lv for d in data.values() for lv in d[1]}))
            ax.set_xlabel("Speech level (dB SPL)")
            ax.set_title(f"Clean speech (trained at {trained} dB SPL)", fontsize=10)
        ax.set_ylabel(f"{METRIC.upper()} (%)")
        ax.grid(alpha=0.3)

    axes[0][0].set_ylim(*(YLIM or (0, top * 1.05)))
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()

    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    # One panel only: its name goes in the file name, so it doesn't overwrite the two-panel figure
    stem = f"{NAME}_{METRIC}" + (f"_{panels[0]}" if len(panels) == 1 else "")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200)
    print(f"\nSaved {out / stem}.png / .pdf")


if __name__ == "__main__":
    main()