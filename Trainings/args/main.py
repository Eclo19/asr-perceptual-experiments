"""
Train one ASR system, configured from the command line: front end, data, model, recipe, levels.

Every option defaults to the train.100 Conformer-CTC setup used so far (Trainings/basic/main.py and
the ablations), so a run only names what it changes:

    python Trainings/args/main.py --frontend carfac                    # CARFAC, train.100, clean
    python Trainings/args/main.py --frontend logmel --recipe train360  # Log-mel, train.360 recipe
    python Trainings/args/main.py --frontend logmel --recipe train960  # Log-mel, full 960 h
    python Trainings/args/main.py --frontend mfcc --level-range 45 85 --variants 3 --mix sample
    python Trainings/args/main.py --frontend carfac --dry-run          # Print hashes, don't train
    python Trainings/args/main.py --frontend carfac --size xs          # Smaller Conformer (capacity sweep)
    python Trainings/args/main.py --frontend carfac --corpus mls_portuguese --recipe mls9h   # Portuguese, 9 h

With the defaults, the configs are identical to the earlier train.100 models (same hashes):
CARFAC 0b1a55, log-mel 44568e, MFCC 9c4af7 (controlled a8c0bf).

Launch from the repo root (the workspace is the folder you launch from, or --root / $ASRLIB_ROOT).
On Quest, submit with Trainings/args/main.sbatch, which passes its arguments on to this script.
If the job dies, submit the same command again: it resumes from the last finished epoch.

Author: Eric Oliveira
Date: 11/19/2026 (--size: 11/22/2026; train960: 11/23/2026; size l: 11/25/2026; --corpus mls_*: 12/02/2026; --val-split: 12/02/2026)

* Written with the help of Claude *

"""

import argparse
import math
import os
import sys
from pathlib import Path

from asrlib import (ASR, ASRConfig, CLEAN, CarfacConfig, Condition, DataConfig, LogMelConfig, MFCCConfig,
                    ModelConfig, TrainConfig)

# Print immediately, line by line, even into a Slurm log
sys.stdout.reconfigure(line_buffering=True)


# =============================================================================
# Defaults: the front ends, model and recipes used so far
# =============================================================================

# CARFAC reference design (Table "Reference CARFAC configuration")
CAR_PARAMS = {
    "velocity_scale": 0.1,                   # Fast compression strength
    "v_offset": 0.04,                        # Offset gives a quadratic part
    "min_zeta": 0.10,                        # Damping at low levels (sharp tuning)
    "max_zeta": 0.35,                        # Damping at high levels (broad tuning)
    "first_pole_theta": 0.95 * math.pi,      # Highest pole: 0.95π → 7.6 kHz at 16 kHz
    "zero_ratio": math.sqrt(2),              # How far each zero sits above its pole
    "high_f_damping_compression": 0.5,       # 0 to 1 to compress zeta
    "erb_per_step": 0.42,                    # Channel spacing: 0.42 → 80 channels
    "min_pole_hz": 30,
    "erb_break_freq": 165.3,                 # Greenwood map's break frequency
    "erb_q": 1000 / (24.7 * 4.37),           # Glasberg and Moore's high-cf ratio
    "ac_corner_hz": 20,                      # AC coupling corner
    "high_f_factor": 0.0,
}

# AGC decimation (6, 2, 2, 2): the 3-tap smoother the JAX port needs (default (8, 2, 2, 2) is refused)
AGC_PARAMS = {"decimation": (6, 2, 2, 2)}

# Recipes: one per training set. --peak-lr, --warmup, --epochs, ... override single values
RECIPES = {
    # Every train.100 Conformer-CTC so far
    "train100": dict(split="train.100", peak_lr=5e-4, warmup_steps=10_000, masks=2, early_stop=None),
    # train.360: longer warmup and lower peak (the 5e-4 / 10k recipe didn't converge for CARFAC), more masks
    "train360": dict(split="train.360", peak_lr=4e-4, warmup_steps=30_000, masks=4, early_stop=10),
    # Full LibriSpeech (train.100 + train.360 + train.500 "other"): the train360 recipe, only the data changes
    "train960": dict(split="train.960", peak_lr=4e-4, warmup_steps=30_000, masks=4, early_stop=10),

    # Longer runs selected on dev-other (360 h vs 960 h, same recipe so only the data differs). Lessons from
    # the first 960 h run (50 epochs, peak 3e-4, warmup 40k, selected on dev-clean: no better than 360 h):
    #   * 150 epochs, so the cosine schedule ends late; most of the gain came while the LR annealed
    #   * no early stopping: with a cosine schedule it can stop before the annealing phase
    #   * peak 4e-4 / warmup 30k: the highest LR CARFAC has trained reliably at this scale (H5)
    #   * model selection on dev-other, where train-other-500 can make a difference
    "train360_long": dict(split="train.360", peak_lr=4e-4, warmup_steps=30_000, masks=4, early_stop=None,
                          epochs=150, val_split="validation.other"),
    "train960_long": dict(split="train.960", peak_lr=4e-4, warmup_steps=30_000, masks=4, early_stop=None,
                          epochs=150, val_split="validation.other"),

    # Multilingual LibriSpeech (--corpus mls_portuguese / mls_polish)
    # ≈ 100 h: the train100 recipe unchanged, on a fixed 100 h subset of the language's training set
    "mls100h": dict(split="train.100h", peak_lr=5e-4, warmup_steps=10_000, masks=2, early_stop=None),
    # 9 h (official subset), ≈ 100 steps per epoch. The first version (peak 5e-4, warmup 2k, early stop 20)
    # diverged: log-mel started to learn, then collapsed to blank output once the LR passed ≈ 3.5e-4, and
    # early stopping ended it while the near-empty output still "improved" the WER. Now: peak 2e-4, a 4k-step
    # warmup (≈ 40 epochs), 300 epochs (≈ 2 h), no early stop; the best dev epoch is kept as always
    "mls9h": dict(split="train.9h", peak_lr=2e-4, warmup_steps=4_000, masks=2, early_stop=None, epochs=300),
}

# Corpus → character tokenizer (the alphabet of its language)
CORPUS_TOKENIZERS = {"librispeech": "char", "mls_portuguese": "char_pt", "mls_polish": "char_pl"}

# Conformer sizes for the capacity sweep (H6): width and depth shrink together, d_ff = 4 × d_model,
# 4 heads, same stem and recipe. Parameters with log-mel (80 features); MFCC has ~20k fewer
CONFORMER_SIZES = {
    "xs": dict(d_model=144, n_layers=6, d_ff=576),      # ≈ 3.0 M
    "s":  dict(d_model=176, n_layers=8, d_ff=704),      # ≈ 5.9 M
    "m":  dict(d_model=256, n_layers=12, d_ff=1024),    # ≈ 18.5 M: every Conformer so far
    "l":  dict(d_model=320, n_layers=16, d_ff=1280),    # ≈ 38.4 M
}

# Dev-clean conditions scored after training (the full sweep is Evaluations/basic/benchmark_model.py)
DEV_CONDITIONS = (CLEAN, Condition("white", 10), Condition("white", 5))


# =============================================================================
# Options
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train one ASR system",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    fe = p.add_argument_group("front end and model")
    fe.add_argument("--frontend", choices=("logmel", "mfcc", "carfac"), default="logmel")
    fe.add_argument("--arch", choices=("conformer_ctc", "conformer_ctc_conv2d", "transformer_ctc",
                                       "transformer_ctc_conv1d"), default="conformer_ctc")
    fe.add_argument("--size", choices=tuple(CONFORMER_SIZES), default="m",
                    help="Conformer size (capacity sweep); m = every Conformer so far")

    dat = p.add_argument_group("data")
    dat.add_argument("--corpus", choices=tuple(CORPUS_TOKENIZERS), default="librispeech",
                     help="mls_*: Multilingual LibriSpeech; use with --recipe mls100h or mls9h")
    dat.add_argument("--val-split", default=None,
                     help="model selection and early stopping: validation (dev-clean), or validation.other "
                          "(dev-other, LibriSpeech only); default from the recipe, else validation")

    rec = p.add_argument_group("recipe (defaults come from --recipe; set any of these to override)")
    rec.add_argument("--recipe", choices=tuple(RECIPES), default="train100")
    rec.add_argument("--shards", type=int, default=None, help="train.100/360 shards to use; default all (not for train960)")
    rec.add_argument("--epochs", type=int, default=None, help="default from the recipe (100 unless it says otherwise)")
    rec.add_argument("--peak-lr", type=float, default=None)
    rec.add_argument("--warmup", type=int, default=None, help="warmup steps")
    rec.add_argument("--masks", type=int, default=None, help="SpecAugment frequency and time masks (each)")
    rec.add_argument("--early-stop", type=int, default=None, help="patience in epochs; default from the recipe")
    rec.add_argument("--seed", type=int, default=30)
    rec.add_argument("--norm", choices=("global", "utt_cmvn"), default="global")

    lvl = p.add_argument_group("training conditions")
    lvl.add_argument("--level-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                     help="clean speech at a random level from LOW to HIGH dB SPL per utterance "
                          "(default: every utterance at 65 dB SPL)")
    lvl.add_argument("--variants", type=int, default=0, help="draws per utterance (each cached for CARFAC)")
    lvl.add_argument("--mix", choices=("concat", "sample"), default="concat",
                     help="sample: one draw per utterance per epoch (epoch length as clean)")

    run = p.add_argument_group("run")
    run.add_argument("--root", default=os.environ.get("ASRLIB_ROOT", str(Path().resolve())),
                     help="workspace folder (default: $ASRLIB_ROOT, else the current folder)")
    run.add_argument("--device", default=None, help="cuda / cpu (default: best available)")
    run.add_argument("--workers", type=int, default=6, help="DataLoader workers (match --cpus-per-task - 2)")
    run.add_argument("--prepare", action="store_true", help="only download the data, then exit (login node)")
    run.add_argument("--dry-run", action="store_true", help="print the config and hashes, then exit")
    return p


def build_config(a: argparse.Namespace) -> ASRConfig:
    recipe = RECIPES[a.recipe]

    if a.frontend == "logmel":
        frontend = LogMelConfig(n_mels=80)
    elif a.frontend == "mfcc":
        frontend = MFCCConfig()
    else:
        frontend = CarfacConfig(car_params=CAR_PARAMS, agc_params=AGC_PARAMS, ihc_params={},
                                open_loop=False, post="log", pooling="hann25")

    if a.arch.startswith("conformer"):
        model = ModelConfig(arch=a.arch, n_heads=4, dropout=0.1, **CONFORMER_SIZES[a.size])
    elif a.size != "m":
        sys.exit("--size is only defined for the Conformer")
    else:
        model = ModelConfig(arch=a.arch, d_model=384, n_heads=6, n_layers=6, d_ff=1536, dropout=0.1,
                            subsample_channels=128, subsample_factor=4)

    # MLS recipes only with an MLS corpus, LibriSpeech recipes only with LibriSpeech
    if a.recipe.startswith("mls") != a.corpus.startswith("mls"):
        sys.exit(f"--recipe {a.recipe} doesn't go with --corpus {a.corpus} (mls recipes need an mls corpus)")

    data = DataConfig(corpus=a.corpus, train_split=recipe["split"], n_train_shards=a.shards,
                      val_split=a.val_split or recipe.get("val_split", "validation"), test_split="test",
                      source="auto", max_train_seconds=None)

    # Clean at 65 dB SPL, or clean at a random level per utterance
    conditions = (Condition(level_range=tuple(a.level_range)),) if a.level_range else (CLEAN,)
    masks = a.masks if a.masks is not None else recipe["masks"]
    train = TrainConfig(
        epochs=a.epochs if a.epochs is not None else recipe.get("epochs", 100),
        peak_lr=a.peak_lr if a.peak_lr is not None else recipe["peak_lr"],
        warmup_steps=a.warmup if a.warmup is not None else recipe["warmup_steps"],
        weight_decay=0.01,
        max_frames_per_batch=35_000,
        grad_clip=1.0,
        amp="auto",
        specaugment={"freq_masks": masks, "freq_width": 27, "time_masks": masks, "time_width": 50,
                     "scale_freq_to_n_feats": True},
        train_conditions=conditions,
        n_noisy_variants=a.variants,
        early_stop_patience=a.early_stop if a.early_stop is not None else recipe["early_stop"],
        num_workers=a.workers,
        mix=a.mix,
    )
    return ASRConfig(frontend=frontend, model=model, data=data, train=train, norm=a.norm,
                     tokenizer=CORPUS_TOKENIZERS[a.corpus], seed=a.seed)


# =============================================================================
# Run
# =============================================================================

def report_alphabet(texts: list[str], tokenizer) -> None:
    """Characters in the transcripts that the tokenizer doesn't have (they become spaces): if any
    are frequent, add them to the tokenizer's alphabet before training."""
    import unicodedata
    from collections import Counter

    known = set(tokenizer.vocab)
    unknown = Counter(c for t in texts for c in unicodedata.normalize("NFC", t.lower())
                      if c not in known and not c.isspace())
    n_chars = sum(len(t) for t in texts)
    if not unknown:
        print(f"  {'':12s} every character is in the {type(tokenizer).__name__} alphabet")
        return
    share = sum(unknown.values()) / max(n_chars, 1)
    top = ", ".join(f"{c!r} ×{k}" for c, k in unknown.most_common(15))
    print(f"  {'':12s} {sum(unknown.values())} characters ({share:.3%}) not in the alphabet, mapped to spaces: {top}")

def main():
    a = build_parser().parse_args()
    cfg = build_config(a)
    t = cfg.train
    print(f"CONFIG {cfg.hash()} | controlled {cfg.controlled_hash()} | {cfg.frontend.name} | {cfg.model.arch} | "
          f"{cfg.data.corpus} | "
          f"{cfg.data.train_split}" + (f" ({cfg.data.n_train_shards} shards)" if cfg.data.n_train_shards else ""))
    print(f"  model    {cfg.model.d_model} wide, {cfg.model.n_layers} layers")
    print(f"  recipe   peak lr {t.peak_lr:g}, warmup {t.warmup_steps}, {t.epochs} epochs, "
          f"SpecAugment {t.specaugment['freq_masks']}+{t.specaugment['time_masks']} masks, "
          f"early stop {t.early_stop_patience}, seed {cfg.seed}")
    print(f"  training {[c.name for c in t.train_conditions]} | variants {t.n_noisy_variants} | mix {t.mix}")
    print(f"  select   on {cfg.data.val_split}")

    if a.dry_run:
        if a.frontend == "carfac":
            # Build the CARFAC design without data or training: catches invalid parameters in seconds
            from asrlib.frontends import CARFAC
            fe = CARFAC(cfg.frontend)
            print(f"  CARFAC OK: {fe.n_feats} channels, {fe.cf_hz[0]:.0f}–{fe.cf_hz[-1]:.0f} Hz")
        return

    asr = ASR(cfg, root=a.root, device=a.device)
    print(asr.summary())

    # Loading each split downloads it into <root>/datasets/hf_cache/ the first time
    if a.prepare:
        for split in (cfg.data.train_split, cfg.data.val_split, cfg.data.test_split):
            corpus = asr.corpus(split)
            print(f"  {split:12s} {len(corpus):6d} utterances, {corpus.durations().sum() / 16000 / 3600:6.1f} h")
            report_alphabet(corpus.texts(), asr.tokenizer)
        print("Data ready. Now submit the training job (without --prepare).")
        return

    # Quick wiring check (a few seconds), then the real training run
    print("\nRunning sanity checks...\n")
    asr.sanity_check(n_utts=16, steps=200)
    print("\nStarting training...\n")
    asr.fit()

    # Dev-clean scores (model selection), then test-clean at the training level
    print("\nStarting evaluation...\n")
    for cond in DEV_CONDITIONS:
        r = asr.evaluate(split=cfg.data.val_split, condition=cond)
        lo, hi = r.wer_ci
        print(f"  dev  {cond.name:12s} WER {r.wer:.2%} (95% CI {lo:.2%}–{hi:.2%})  CER {r.cer:.2%}")
    r = asr.evaluate(split="test")
    lo, hi = r.wer_ci
    print(f"  test {'clean':12s} WER {r.wer:.2%} (95% CI {lo:.2%}–{hi:.2%})  CER {r.cer:.2%}")
    print(f"\nDONE {asr.name}\n  Full noise and level sweep: Evaluations/basic/benchmark_model.py")


if __name__ == "__main__":
    main()