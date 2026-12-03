"""
Model-size experiment (H6): does CARFAC help more when the model is smaller?

For every size (xs, s, m, l) and front end, reads the per-utterance results that benchmark_model.py
wrote to results/<name>/per_utt/ (or another folder in RESULTS_DIRS), and compares the front ends on the SAME test utterances with a
paired bootstrap (utterances resampled with replacement, the same draws for every model):

    Δ          = WER(CARFAC) − WER(baseline)                  points; negative = CARFAC better
    relative Δ = Δ / WER(baseline)                            fair across sizes (WER falls as models grow)
    ΔΔ         = Δ(small model) − Δ(large model)              the test of H6: negative = CARFAC's
                                                              advantage is larger for the small model

Set the globals below and press Run in VS Code (or `python size_figure.py`). Needs no GPU.

Outputs in results/size_experiments/<NAME>/:
    wer_vs_size.png / .pdf     WER vs parameters, one line per front end, one panel per condition
    delta_vs_size.png / .pdf   Δ (or relative Δ) vs parameters with 95% intervals, one line per
                               condition, one panel per baseline (log-mel, MFCC)
    deltas.csv                 Δ and relative Δ with 95% intervals and P(Δ < 0), per size, baseline, condition
    interaction.csv            ΔΔ for every (smaller, larger) pair of sizes, with 95% interval and p
    wer.csv                    every WER used, one row per size, front end and condition
    tables.tex                 WER table (rows: condition × front end, columns: sizes; needs
                               \\usepackage{multirow}) and the Δ / ΔΔ table

Author: Eric Oliveira
Date: 11/26/2026 (WER table transposed: 11/27/2026)

* Written with the help of Claude *

"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # Draw to files: works on Quest without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# SETTINGS
# =============================================================================

# Workspace root (holds models/, Backup_Models/ and results/): $ASRLIB_ROOT, else the folder you launch from
ROOT = Path(os.environ.get("ASRLIB_ROOT", Path().resolve()))

# Models by size: size label → {front-end label: config hash}. Order = small to large
SIZES = {
    "xs": {"CARFAC": "4fdd75", "Log-mel": "6c120a", "MFCC": "181119"},
    "s":  {"CARFAC": "2f41a2", "Log-mel": "9c3c2f", "MFCC": "5f3961"},
    "m":  {"CARFAC": "0b1a55", "Log-mel": "44568e", "MFCC": "9c4af7"},
    "l":  {"CARFAC": "329065", "Log-mel": "fe777a", "MFCC": "5d1257"},   # CARFAC: retrained, LR 3e-4, seed 31
}

# The front end being tested, and the ones it is compared with
CANDIDATE = "CARFAC"
BASELINES = ("Log-mel", "MFCC")

# Conditions (as named in per_utt/: "clean", "white@10dB", "babble@5dB", "clean@45dBSPL", ...)
CONDITIONS = ("clean", "white@10dB", "white@5dB", "babble@20dB", "babble@10dB")

# Display names for the conditions (legend, panel titles, tables)
CONDITION_NAMES = {"clean": "Clean", "white@10dB": "White 10 dB", "white@5dB": "White 5 dB",
                   "babble@5dB": "Babble 5 dB", "car@0dB": "Car 0 dB"}

# "wer" or "cer"
METRIC = "wer"

# Plot Δ in WER points (False) or relative to the baseline's WER (True). Both are in the CSVs
RELATIVE = False

# Pairs of sizes for ΔΔ = Δ(small) − Δ(large); None = every pair (smaller, larger)
INTERACTION_PAIRS = None                   # e.g. [("xs", "l"), ("s", "l"), ("xs", "m")]

# Paired bootstrap
N_BOOT = 2000
SEED = 0

SPLIT = "test"

# Output folder: results/size_experiments/<NAME>/
NAME = "conformer_100h_3"

# One color per front end, as in frontend_figure.py
FRONTEND_COLORS = {"CARFAC": "#1f77b4", "Log-mel": "#ff7f0e", "MFCC": "#2ca02c"}

# Folders searched for <name>_meta.json, in order
SEARCH_DIRS = ["models", "Backup_Models"]

# Folders searched for <name>/per_utt/, in order (relative to ROOT)
RESULTS_DIRS = ["results", "results/Old_models", "Backup_Models/size_experiments/large", 
                "Backup_Models/size_experiments/m/conformer_ctc_100h", 
                "Backup_Models/size_experiments/s", 
                "Backup_Models/size_experiments/xs"
                ]


# =============================================================================
# Loading
# =============================================================================

# Per-utterance columns: errors and reference length
COLUMNS = {"wer": ("w_err", "w_ref"), "cer": ("c_err", "c_ref")}


def load_meta(config_hash: str) -> dict:
    """The meta of the model with this config hash (the first copy found)."""
    for folder in SEARCH_DIRS:
        hits = sorted((ROOT / folder).rglob(f"*_{config_hash}_meta.json"))
        if hits:
            meta = json.loads(hits[0].read_text())
            meta["_meta_path"] = str(hits[0])
            return meta
    sys.exit(f"No model with config hash {config_hash} in {SEARCH_DIRS}")


def load_errors(meta: dict, condition: str) -> pd.DataFrame | None:
    """Per-utterance (errors, reference length) for one condition, indexed by utterance id; None if not scored."""
    paths = [ROOT / d / meta["name"] / "per_utt" / f"{SPLIT}__{condition}.csv" for d in RESULTS_DIRS]
    path = next((q for q in paths if q.exists()), None)
    if path is None:
        return None
    err, ref = COLUMNS[METRIC]
    df = pd.read_csv(path, dtype={"utt_id": str}, keep_default_na=False, usecols=["utt_id", err, ref])
    return df.set_index("utt_id").astype(float).rename(columns={err: "err", ref: "ref"})


def load_all() -> tuple[dict, dict, list[str]]:
    """({(size, fe): meta}, {(size, fe, condition): errors}, conditions scored for every model)."""
    metas = {(size, fe): load_meta(h) for size, models in SIZES.items() for fe, h in models.items()}
    errors, usable = {}, []
    for cond in CONDITIONS:
        tables = {key: load_errors(meta, cond) for key, meta in metas.items()}
        missing = [f"{s}/{fe}" for (s, fe), t in tables.items() if t is None]
        if missing:
            print(f"  {cond}: not scored for {missing}; left out (run benchmark_model.py on them)")
            # Show where it looked, for the first missing model
            s0, fe0 = missing[0].split("/", 1)
            print(f"    e.g. looked for {metas[(s0, fe0)]['name']}/per_utt/{SPLIT}__{cond}.csv in "
                  f"{[str(ROOT / d) for d in RESULTS_DIRS]}")
            continue

        # Same utterances for every model, in the same order, so the bootstrap draws are paired
        common = sorted(set.intersection(*(set(t.index) for t in tables.values())))
        if any(len(t) != len(common) for t in tables.values()):
            print(f"  {cond}: models scored on different utterances; using the {len(common)} they share")
        for key, t in tables.items():
            errors[(*key, cond)] = t.loc[common]
        usable.append(cond)
    return metas, errors, usable


# =============================================================================
# Paired bootstrap
# =============================================================================

def bootstrap_wers(errors: dict, conditions: list[str]) -> tuple[dict, dict]:
    """Point WER and B bootstrap WERs per (size, fe, condition). Every model of a condition uses the
    same resampled utterances, so differences between models (and between sizes) are paired."""
    rng = np.random.default_rng(SEED)
    point, boot = {}, {}
    for cond in conditions:
        keys = [k for k in errors if k[2] == cond]
        n = len(errors[keys[0]])
        idx = rng.integers(0, n, size=(N_BOOT, n))                     # Shared draws for this condition
        for key in keys:
            e, r = errors[key]["err"].to_numpy(), errors[key]["ref"].to_numpy()
            point[key] = e.sum() / r.sum()
            boot[key] = e[idx].sum(axis=1) / r[idx].sum(axis=1)       # (N_BOOT,)
    return point, boot


def summarize(diff_point: float, diff_boot: np.ndarray) -> dict:
    """95% percentile interval, P(diff < 0) and a two-sided bootstrap p-value for diff = 0."""
    lo, hi = np.percentile(diff_boot, [2.5, 97.5])
    p_neg = float((diff_boot < 0).mean())
    return {"value": diff_point, "lo": lo, "hi": hi, "p_below_0": p_neg,
            "p_two_sided": min(1.0, 2 * min(p_neg, 1 - p_neg))}


def deltas(point: dict, boot: dict, conditions: list[str]) -> pd.DataFrame:
    """Δ and relative Δ (candidate − baseline) per size, baseline and condition."""
    rows = []
    for cond in conditions:
        for size in SIZES:
            c_pt, c_bs = point[(size, CANDIDATE, cond)], boot[(size, CANDIDATE, cond)]
            for base in BASELINES:
                b_pt, b_bs = point[(size, base, cond)], boot[(size, base, cond)]
                d = summarize(c_pt - b_pt, c_bs - b_bs)
                r = summarize((c_pt - b_pt) / b_pt, (c_bs - b_bs) / b_bs)
                rows.append({"size": size, "baseline": base, "condition": cond,
                             "candidate_wer": c_pt, "baseline_wer": b_pt,
                             "delta": d["value"], "delta_lo": d["lo"], "delta_hi": d["hi"],
                             "p_delta_below_0": d["p_below_0"],
                             "rel_delta": r["value"], "rel_delta_lo": r["lo"], "rel_delta_hi": r["hi"]})
    return pd.DataFrame(rows)


def interactions(point: dict, boot: dict, conditions: list[str]) -> pd.DataFrame:
    """ΔΔ = Δ(smaller) − Δ(larger) per pair of sizes: negative = CARFAC's edge grows as the model shrinks."""
    names = list(SIZES)
    pairs = INTERACTION_PAIRS or [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    rows = []
    for cond in conditions:
        for base in BASELINES:
            def delta(size, rel):
                c_pt, c_bs = point[(size, CANDIDATE, cond)], boot[(size, CANDIDATE, cond)]
                b_pt, b_bs = point[(size, base, cond)], boot[(size, base, cond)]
                if rel:
                    return (c_pt - b_pt) / b_pt, (c_bs - b_bs) / b_bs
                return c_pt - b_pt, c_bs - b_bs
            for small, large in pairs:
                row = {"condition": cond, "baseline": base, "smaller": small, "larger": large}
                for rel, tag in ((False, "dd"), (True, "rel_dd")):
                    (s_pt, s_bs), (l_pt, l_bs) = delta(small, rel), delta(large, rel)
                    st = summarize(s_pt - l_pt, s_bs - l_bs)
                    row.update({tag: st["value"], f"{tag}_lo": st["lo"], f"{tag}_hi": st["hi"],
                                f"{tag}_p": st["p_two_sided"]})
                rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Figures and tables
# =============================================================================

def params_m(metas: dict, size: str) -> float:
    """Model parameters in millions (the candidate's; front ends differ only in the stem)."""
    return metas[(size, CANDIDATE)]["model"]["n_params"] / 1e6


def plot_wer(point: dict, boot: dict, metas: dict, conditions: list[str], out: Path) -> None:
    """WER vs parameters, one line per front end (95% bootstrap bars), one panel per condition."""
    fig, axes = plt.subplots(1, len(conditions), figsize=(4.2 * len(conditions), 3.6), squeeze=False)
    x = [params_m(metas, s) for s in SIZES]
    for ax, cond in zip(axes[0], conditions):
        for fe in (CANDIDATE, *BASELINES):
            y = np.array([point[(s, fe, cond)] for s in SIZES]) * 100
            lo = np.array([np.percentile(boot[(s, fe, cond)], 2.5) for s in SIZES]) * 100
            hi = np.array([np.percentile(boot[(s, fe, cond)], 97.5) for s in SIZES]) * 100
            ax.errorbar(x, y, yerr=[y - lo, hi - y], marker="o", ms=4, capsize=3,
                        color=FRONTEND_COLORS.get(fe), label=fe)
        style_size_axis(ax, x)
        ax.set(ylabel=f"{METRIC.upper()} (%)", title=CONDITION_NAMES.get(cond, cond))
        ax.set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, fontsize=8)
    save(fig, out, "wer_vs_size")


def plot_delta(d: pd.DataFrame, metas: dict, conditions: list[str], out: Path) -> None:
    """Δ (or relative Δ) vs parameters, one line per condition, one panel per baseline; 0 = no difference."""
    col, unit = ("rel_delta", "relative Δ (%)") if RELATIVE else ("delta", f"Δ {METRIC.upper()} (points)")
    fig, axes = plt.subplots(1, len(BASELINES), figsize=(5.0 * len(BASELINES), 3.8), squeeze=False, sharey=True)
    x = np.array([params_m(metas, s) for s in SIZES])
    for ax, base in zip(axes[0], BASELINES):
        for i, cond in enumerate(conditions):
            part = d[(d.baseline == base) & (d.condition == cond)].set_index("size").loc[list(SIZES)]
            y, lo, hi = (part[c].to_numpy() * 100 for c in (col, f"{col}_lo", f"{col}_hi"))
            # Small horizontal offsets so the error bars of different conditions don't overlap
            xs = x * (1 + 0.03 * (i - (len(conditions) - 1) / 2))
            ax.errorbar(xs, y, yerr=[y - lo, hi - y], marker="o", ms=4, capsize=3, color=f"C{i + 3}",
                        label=CONDITION_NAMES.get(cond, cond))
        ax.axhline(0, color="gray", lw=0.8)
        style_size_axis(ax, x)
        ax.set(ylabel=unit, title=f"{CANDIDATE} − {base}  (below 0: {CANDIDATE} better)")
    axes[0][0].legend(frameon=False, fontsize=8)
    save(fig, out, "delta_vs_size")


def style_size_axis(ax, x) -> None:
    """Log-scaled parameter axis, ticks at the model sizes, labelled with size name and millions."""
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{s}\n{v:.1f} M" for s, v in zip(SIZES, x)])
    ax.minorticks_off()
    ax.set_xlabel("Model size (parameters)")
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, out: Path, stem: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  saved {stem}.png / .pdf")


def write_tables(point: dict, d: pd.DataFrame, dd: pd.DataFrame, metas: dict, conditions: list[str],
                 out: Path) -> None:
    """WER table (best per row in bold) and Δ / ΔΔ table, for LaTeX (booktabs)."""
    # Rows: condition blocks with one row per front end; columns: model sizes (fits a page width)
    fes = (CANDIDATE, *BASELINES)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             rf"\caption{{{METRIC.upper()} (\%) on {SPLIT}-clean by front end and model size "
             r"(Conformer-CTC, train.100, one seed). Best front end per condition and size in bold.}",
             r"\label{tab:size_wer}",
             r"\begin{tabular}{l l " + "r" * len(SIZES) + "}", r"\toprule",
             "Condition & Front end & " + " & ".join(SIZES) + r" \\",
             " & & " + " & ".join(f"{params_m(metas, s):.1f}\\,M" for s in SIZES) + r" \\",
             r"\midrule"]
    for k, cond in enumerate(conditions):
        best = {s: min(point[(s, fe, cond)] for fe in fes) for s in SIZES}
        for i, fe in enumerate(fes):
            cells = []
            for s in SIZES:
                v = point[(s, fe, cond)]
                cells.append(rf"\textbf{{{100 * v:.2f}}}" if abs(v - best[s]) < 1e-12 else f"{100 * v:.2f}")
            # Condition name once per block, vertically centred
            name = rf"\multirow{{{len(fes)}}}{{*}}{{{CONDITION_NAMES.get(cond, cond)}}}" if i == 0 else ""
            lines.append(f"{name} & {fe} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if k < len(conditions) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", ""]

    # Δ per size and ΔΔ smallest vs largest, per condition and baseline
    small, large = list(SIZES)[0], list(SIZES)[-1]
    lines += [r"\begin{table}[t]", r"\centering", r"\small",
              rf"\caption{{{CANDIDATE} minus baseline {METRIC.upper()} ($\Delta$, points, 95\,\% paired bootstrap "
              rf"interval) per model size, and $\Delta\Delta = \Delta_{{\mathrm{{{small}}}}} - "
              rf"\Delta_{{\mathrm{{{large}}}}}$ (negative: {CANDIDATE}'s advantage grows as the model shrinks).}}",
              r"\label{tab:size_delta}",
              r"\begin{tabular}{l l " + "r" * len(SIZES) + " r}", r"\toprule",
              "Baseline & Condition & " + " & ".join(SIZES) + rf" & $\Delta\Delta$ ({small}$-${large}) \\",
              r"\midrule"]
    for base in BASELINES:
        for cond in conditions:
            part = d[(d.baseline == base) & (d.condition == cond)].set_index("size")
            cells = [f"{100 * part.loc[s, 'delta']:+.2f}" for s in SIZES]
            row = dd[(dd.baseline == base) & (dd.condition == cond) & (dd.smaller == small) & (dd.larger == large)]
            if len(row):
                r = row.iloc[0]
                cells.append(f"{100 * r.dd:+.2f} [{100 * r.dd_lo:+.2f}, {100 * r.dd_hi:+.2f}]")
            else:
                cells.append("--")
            lines.append(f"{base} & {CONDITION_NAMES.get(cond, cond)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if base != BASELINES[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    (out / "tables.tex").write_text("\n".join(lines))
    print("  saved tables.tex")


# =============================================================================
# Run
# =============================================================================

def main():
    out = ROOT / "results" / "size_experiments" / NAME
    out.mkdir(parents=True, exist_ok=True)

    # Front-end labels must match the ones in SIZES exactly (case included)
    labels = set.intersection(*(set(models) for models in SIZES.values()))
    unknown = [fe for fe in (CANDIDATE, *BASELINES) if fe not in labels]
    if unknown:
        sys.exit(f"CANDIDATE / BASELINES {unknown} are not front-end labels in SIZES; use one of {sorted(labels)}")

    print(f"Workspace (ROOT): {ROOT}" + ("  (from $ASRLIB_ROOT)" if os.environ.get("ASRLIB_ROOT") else "  (current folder)"))
    print("Loading per-utterance results...")
    metas, errors, conditions = load_all()
    for (size, fe), meta in metas.items():
        print(f"  {size:3s} {fe:8s} {meta['name']}\n      meta: {meta['_meta_path']}")
    if not conditions:
        sys.exit("No condition is scored for every model: run benchmark_model.py on the folder first")
    for size in SIZES:
        print(f"  {size:3s} {params_m(metas, size):5.1f} M  " +
              "  ".join(f"{fe} {metas[(size, fe)]['config_hash']}" for fe in SIZES[size]))

    print(f"\nPaired bootstrap ({N_BOOT} resamples, {len(next(iter(errors.values())))} utterances)...")
    point, boot = bootstrap_wers(errors, conditions)
    d = deltas(point, boot, conditions)
    dd = interactions(point, boot, conditions)

    # What the numbers say, in the terminal
    for base in BASELINES:
        print(f"\n{CANDIDATE} − {base}, {METRIC.upper()} points [95% interval]  (negative = {CANDIDATE} better)")
        for cond in conditions:
            part = d[(d.baseline == base) & (d.condition == cond)].set_index("size")
            print(f"  {CONDITION_NAMES.get(cond, cond):14s} " + "   ".join(
                f"{s} {100 * part.loc[s, 'delta']:+6.2f} [{100 * part.loc[s, 'delta_lo']:+.2f}, "
                f"{100 * part.loc[s, 'delta_hi']:+.2f}]" for s in SIZES))
        small, large = list(SIZES)[0], list(SIZES)[-1]
        print(f"  ΔΔ = Δ({small}) − Δ({large}): negative = advantage grows as the model shrinks")
        for cond in conditions:
            r = dd[(dd.baseline == base) & (dd.condition == cond) & (dd.smaller == small) & (dd.larger == large)]
            if len(r):
                r = r.iloc[0]
                print(f"  {CONDITION_NAMES.get(cond, cond):14s} ΔΔ {100 * r.dd:+6.2f} [{100 * r.dd_lo:+.2f}, "
                      f"{100 * r.dd_hi:+.2f}]  p {r.dd_p:.3f}   relative ΔΔ {100 * r.rel_dd:+6.1f}% "
                      f"[{100 * r.rel_dd_lo:+.1f}, {100 * r.rel_dd_hi:+.1f}]  p {r.rel_dd_p:.3f}")

    # Files
    print(f"\nSaving to {out}")
    pd.DataFrame([{"size": s, "frontend": fe, "condition": c, "config_hash": metas[(s, fe)]["config_hash"],
                   "n_params": metas[(s, fe)]["model"]["n_params"], METRIC: point[(s, fe, c)]}
                  for (s, fe, c) in point]).to_csv(out / "wer.csv", index=False)
    d.to_csv(out / "deltas.csv", index=False)
    dd.to_csv(out / "interaction.csv", index=False)
    plot_wer(point, boot, metas, conditions, out)
    plot_delta(d, metas, conditions, out)
    write_tables(point, d, dd, metas, conditions, out)


if __name__ == "__main__":
    main()