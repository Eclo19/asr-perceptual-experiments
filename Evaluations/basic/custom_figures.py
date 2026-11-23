"""
Thesis figures: error rate vs SNR (any noise) or vs speech level, one line per front end, 1, 2, 4 or 6 panels.

Set the globals below and press Run in VS Code (or `python frontend_figure.py`). Needs no GPU: it finds
each model's meta by config hash in models/ and Backup_Models/ (subfolders included) and reads the
per-utterance results that benchmark_model.py wrote to results/<name>/per_utt/.

Each entry of PANELS is one panel (laid out 1×1, 1×2, 2×2 or 2×3, left to right, top to bottom):
    {"x": "snr", "noise": "babble", "metric": "wer"}      # WER vs SNR in babble (high SNR on the left)
    {"x": "level", "metric": "cer"}                       # CER vs speech level, clean speech
Optional keys: "title", "snrs", "levels", "ylim", "show_clean" (SNR panels). Metrics: wer, cer, per, wpfer.

Each front end keeps one color in every panel and every figure (FRONTEND_COLORS).

Output: results/figures/<NAME>.png / .pdf

For tables, every noise and the missing-condition report, use frontend_conditions.py.

Author: Eric Oliveira
Date: 11/22/2026 (panels as a list, 1/2/4/6 layouts, fixed colors: 11/23/2026)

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
    "984ff9": "CARFAC",
    "4e680e": "Log-mel",
    "1376d5": "MFCC",
}

# File name: results/figures/<NAME>.png / .pdf
NAME = "conformer_ctc_360h_babble_white"

# One dict per panel; 1, 2, 4 or 6 panels
PANELS = [
    {"x": "snr", "noise": "white", "metric": "per"},
    {"x": "snr", "noise": "white", "metric": "wpfer"},
    {"x": "snr", "noise": "babble", "metric": "per"},
    {"x": "snr", "noise": "babble", "metric": "wpfer"},
]

# Defaults for every panel (a panel's own "snrs" / "levels" / "show_clean" override these)
SNRS = None                                # e.g. (40, 30, 20, 10, 5, 0, -5, -10); None = every one scored
LEVELS = None                              # e.g. (35, 45, 55, 65, 75, 85, 95)
SHOW_CLEAN = True                          # Dashed line per front end at its clean score (SNR panels)

# Same y-axis range for every panel with the same metric (a panel's "ylim" still wins)
SHARE_Y = True

# (a), (b), ... before each panel title (multi-panel figures only)
PANEL_LETTERS = True

SPLIT = "test"

# Training level (the speech level of every noisy condition), or the multi-level range (shaded)
TRAIN_LEVEL_DB = 65
TRAIN_LEVEL_RANGE = None                   # e.g. (45, 85)

# One color per front end, in every figure. Matched to a label by name (case-insensitive,
# so "CARFAC (xs)" is still CARFAC); labels that match none get the next unused color
FRONTEND_COLORS = {"carfac": "#1f77b4", "log-mel": "#ff7f0e", "logmel": "#ff7f0e", "mfcc": "#2ca02c"}

# Size of one panel in inches (width, height)
PANEL_SIZE = (4.4, 3.3)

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

LAYOUTS = {1: (1, 1), 2: (1, 2), 4: (2, 2), 6: (2, 3)}

# Per-utterance tables already read, by path (each CSV is read once, whatever the metrics)
_tables: dict[Path, pd.DataFrame] = {}


def load(config_hash: str) -> dict:
    """The meta of the model with this config hash (the first copy found)."""
    for folder in SEARCH_DIRS:
        hits = sorted((ROOT / folder).rglob(f"*_{config_hash}_meta.json"))
        if hits:
            print(f"  {config_hash}: {hits[0].relative_to(ROOT)}")
            return json.loads(hits[0].read_text())
    sys.exit(f"No model with config hash {config_hash} in {SEARCH_DIRS}")


def score(path: Path, metric: str) -> float:
    """Corpus-level metric (%) from one per-utterance CSV."""
    err, ref = COLUMNS[metric]
    if path not in _tables:
        _tables[path] = pd.read_csv(path, dtype={"utt_id": str, "ref": str, "hyp": str}, keep_default_na=False)
    df = _tables[path]
    if err not in df.columns or ref not in df.columns or (df[err] == "").any():
        # Older CSVs: recompute the missing columns from ref and hyp (PER / WPFER need g2p_en, panphon)
        from asrlib.metrics import add_error_columns
        df = _tables[path] = add_error_columns(df)
    return 100 * pd.to_numeric(df[err]).sum() / pd.to_numeric(df[ref]).sum()


def conditions(meta: dict) -> dict[str, Path]:
    """{condition name: per-utterance CSV} for SPLIT."""
    folder = ROOT / "results" / meta["name"] / "per_utt"
    return {p.stem.split("__", 1)[1]: p for p in sorted(folder.glob(f"{SPLIT}__*.csv"))}


def curve(conds: dict[str, Path], panel: dict) -> dict[float, float]:
    """{x: metric %} of one model for one panel: SNRs of one noise, or levels of clean speech."""
    out = {}
    for cond, path in conds.items():
        if panel["x"] == "snr":
            m = re.fullmatch(rf"{re.escape(panel['noise'])}@(-?\d+(?:\.\d+)?)dB", cond)
        elif cond == "clean":
            out[float(TRAIN_LEVEL_DB)] = score(path, panel["metric"])
            continue
        else:
            m = re.fullmatch(r"clean@(-?\d+(?:\.\d+)?)dBSPL", cond)
        if m:
            out[float(m.group(1))] = score(path, panel["metric"])
    keep = panel.get("snrs", SNRS) if panel["x"] == "snr" else panel.get("levels", LEVELS)
    return {k: v for k, v in out.items() if keep is None or k in keep}


def colors_for(labels: list[str]) -> dict[str, str]:
    """A fixed color per front end; unmatched labels get the next unused default color."""
    out, spare = {}, [c for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]
                      if c not in FRONTEND_COLORS.values()]
    for label in labels:
        key = next((k for k in sorted(FRONTEND_COLORS, key=len, reverse=True) if k in label.lower()), None)
        out[label] = FRONTEND_COLORS[key] if key else spare.pop(0)
    return out


def check(panels: list[dict]) -> None:
    """Catch typos in PANELS before reading anything."""
    if len(panels) not in LAYOUTS:
        sys.exit(f"PANELS has {len(panels)} entries: use 1, 2, 4 or 6")
    for i, p in enumerate(panels):
        if p.get("x") not in ("snr", "level"):
            sys.exit(f"Panel {i + 1}: 'x' must be 'snr' or 'level', not {p.get('x')!r}")
        if p.get("metric") not in COLUMNS:
            sys.exit(f"Panel {i + 1}: 'metric' must be one of {list(COLUMNS)}, not {p.get('metric')!r}")
        if p["x"] == "snr" and not p.get("noise"):
            sys.exit(f"Panel {i + 1}: an SNR panel needs a 'noise' (e.g. 'white', 'babble')")


def default_title(p: dict) -> str:
    if p["x"] == "snr":
        return f"{NOISE_NAMES.get(p['noise'], p['noise'])}, {p['metric'].upper()}"
    trained = (f"{TRAIN_LEVEL_RANGE[0]:g}–{TRAIN_LEVEL_RANGE[1]:g}" if TRAIN_LEVEL_RANGE
               else f"{TRAIN_LEVEL_DB:g}")
    return f"Speech level, {p['metric'].upper()} (trained at {trained} dB SPL)"


# =============================================================================
# Run
# =============================================================================

def main():
    check(PANELS)
    metas = {label: load(h) for h, label in MODELS.items()}
    conds = {label: conditions(m) for label, m in metas.items()}
    colors = colors_for(list(MODELS.values()))

    rows, cols = LAYOUTS[len(PANELS)]
    fig, axes = plt.subplots(rows, cols, figsize=(PANEL_SIZE[0] * cols, PANEL_SIZE[1] * rows + 0.35),
                             squeeze=False, constrained_layout=True)
    tops: dict[str, float] = {}                 # Highest point per metric, for SHARE_Y

    for i, (ax, p) in enumerate(zip(axes.flat, PANELS)):
        xs_all = set()
        for label in MODELS.values():
            points = curve(conds[label], p)
            if not points:
                print(f"  {label}: nothing for panel {i + 1} ({default_title(p)})")
                continue
            x = sorted(points)
            xs_all |= set(x)
            ax.plot(x, [points[k] for k in x], marker="o", ms=4, color=colors[label], label=label)
            tops[p["metric"]] = max(tops.get(p["metric"], 0), *points.values())

            # Clean score at the training level as a dashed reference
            if p["x"] == "snr" and p.get("show_clean", SHOW_CLEAN) and "clean" in conds[label]:
                clean = score(conds[label]["clean"], p["metric"])
                ax.axhline(clean, color=colors[label], ls="--", lw=1, alpha=0.6)
                tops[p["metric"]] = max(tops[p["metric"]], clean)

        if p["x"] == "snr":
            ax.invert_xaxis()                   # High SNR (easy) on the left
            ax.set_xlabel("SNR (dB)")
        else:
            if TRAIN_LEVEL_RANGE:
                ax.axvspan(*TRAIN_LEVEL_RANGE, color="gray", alpha=0.12, lw=0)
            else:
                ax.axvline(TRAIN_LEVEL_DB, color="gray", lw=0.8, ls=":")
            ax.set_xlabel("Speech level (dB SPL)")
        ax.set_xticks(sorted(xs_all))
        ax.set_ylabel(f"{p['metric'].upper()} (%)")
        title = p.get("title", default_title(p))
        if PANEL_LETTERS and len(PANELS) > 1:
            title = f"({chr(97 + i)}) {title}"
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # y-limits: the panel's own, else shared per metric, else 0 to its own highest point
    for ax, p in zip(axes.flat, PANELS):
        if "ylim" in p:
            ax.set_ylim(*p["ylim"])
        elif SHARE_Y and p["metric"] in tops:
            ax.set_ylim(0, tops[p["metric"]] * 1.05)
        else:
            ax.set_ylim(bottom=0)

    # One legend for the whole figure, above the panels; solid = noisy, dashed = clean
    handles = [plt.Line2D([], [], color=colors[l], marker="o", ms=4, label=l) for l in MODELS.values()]
    if SHOW_CLEAN and any(p["x"] == "snr" for p in PANELS):
        handles.append(plt.Line2D([], [], color="gray", ls="--", lw=1, label=f"clean ({TRAIN_LEVEL_DB} dB SPL)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False, fontsize=9)

    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{NAME}.{ext}", dpi=200)
    print(f"\nSaved {out / NAME}.png / .pdf")


if __name__ == "__main__":
    main()