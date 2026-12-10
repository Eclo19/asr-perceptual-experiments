# asr-perceptual-experiments

Code for my MS Thesis (Northwestern ECE 2026). The thesis asks one question: **does a cochlear model (CARFAC) make a better ASR front end than log-mel or MFCC features?** It looks at noise, speech level, amount of data, model size and language.

<<<<<<< Updated upstream
> Does a cochlear model (**CARFAC**) make a better speech-recognition front end than the
> usual **Log-Mel** and **MFCC** features, especially in **noise** and at **unusual loudness**?
=======
The library is `asrlib` (in `src/`). Everything in an experiment is the same except the front end: the model, the data, the recipe and the evaluation.
>>>>>>> Stashed changes

General data flow for training & evaluation:

```
waveform ─► Condition (level + noise) ─► FrontEnd (CARFAC / log-mel / MFCC) ─► post (log)
        ─► Normalizer (global mean/std) ─► SpecAugment (training only) ─► Conformer-CTC ─► greedy CTC ─► text
```

---

## Install

Python 3.11–3.13. Use the same torch/torchaudio version for both packages.

```bash
pip install -r requirements.txt   # Includes CARFAC (JAX), pinned to commit 77d8a91
pip install -e .                  # Installs asrlib from src/
```

Run CARFAC's JAX on the **CPU**. On a GPU, JAX is about 50× slower for CARFAC. Set `JAX_PLATFORMS=cpu` (the sbatch files already do), and do not install `jax-cuda12-plugin`. PyTorch still uses the GPU.

---

## Quick start

```python
from asrlib import ASR, ASRConfig, CarfacConfig, Condition

asr = ASR(ASRConfig(frontend=CarfacConfig()))      # Untrained system
asr.fit()                                          # Cache features, train, save the best model
asr.evaluate("test", Condition("babble", snr_db=5))
asr.transcribe("my_recording.wav")

asr = ASR.load("2026-12-03_carfac-..._s37_01b497")  # Load a saved model by name
```

In practice, train with `Trainings/args/main.py` (where arg flags control parapeters) and evaluate with `Evaluations/basic/benchmark_model.py` (see below).

---

## Class abstractions

| Class | File | What it is |
|---|---|---|
| `ASRConfig` | config.py | A frozen description of a whole system. It holds a `FrontEndConfig`, a `ModelConfig`, a `DataConfig`, a `TrainConfig`, the normalization, the tokenizer and the seed. Its hash names the model, so two systems with the same config get the same hash. |
| `LogMelConfig`, `MFCCConfig`, `CarfacConfig` | config.py | Front-end settings (subclasses of `FrontEndConfig`). Each has a `kind` (its registry name) and a cache key. |
| `ModelConfig`, `DataConfig`, `TrainConfig` | config.py | Model architecture and size; corpus and splits; training recipe (LR, warmup, epochs, SpecAugment, training conditions, early stopping). |
| `ASR` | asr.py | The main object. It owns the config, workspace, front end, normalizer, featurizer, tokenizer and model. Methods: `fit`, `evaluate`, `benchmark`, `transcribe`, `save`, `load`, `with_changes`, `sanity_check`. |
| `FrontEnd` | frontends.py | Abstract base: waveform → features. Subclasses: `LogMel`, `MFCC`, `CARFAC`. Provides `extract` (raw, cached output) and `post` (e.g. the log). |
| `Normalizer` | features.py | Feature normalization: `global` (per-channel mean/std from 2000 training utterances, saved in the model), `utt_cmvn` or `none`. |
| `Featurizer` | features.py | The pipeline shared by every front end: level → front end → post → normalizer → SpecAugment (training only). |
| `Condition` | conditions.py | One test or training condition: noise type, SNR and speech level in dB SPL (0 dBFS = 104 dB SPL; speech defaults to 65 dB SPL). `CLEAN` is the clean condition. |
| `NoiseBank` | conditions.py | Loads the noises in `noise/` and splits each recording 60/40 into training and test parts. |
| `SpeechCorpus` | data.py | Abstract corpus. Subclasses: `LibriSpeech`, `MLSPortuguese`, `MLSPolish`, `LocalFolderCorpus`. |
| `FeatureDataset`, `LengthBucketSampler` | data.py | A PyTorch dataset over cached features, and a sampler that batches utterances of similar length up to a frame budget. |
| `FeatureStore`, `CachedFeatures` | cache.py | Disk cache for features. CARFAC is computed once per split and condition, stored as float16, then read back. |
| `AcousticModel` | models.py | Abstract model. Subclasses: `TransformerCTC`, `TransformerCTCConv1d`, `ConformerCTC`, `ConformerCTCConv2d`. |
| `Trainer` | train.py | Training loop: AdamW, warmup + decay, mixed precision, gradient clipping, validation, early stopping, resumable checkpoints. |
| `Tokenizer` | tokenizer.py | Characters ↔ ids, with blank = 0. Registered: `char` (English), `char_pt`, `char_pl`. |
| `EvalResult`, `History` | metrics.py | Per-utterance results (WER, CER, PER, WPFER, S/D/I), with bootstrap CIs; and the training history. |
| `Workspace` | workspace.py | Where files go (see below). The root is the `root` argument, then `$ASRLIB_ROOT`, then the current directory. |
| `register` / `build` | registry.py | Name → class lookup for front ends, models, corpora and tokenizers. To add one, decorate it with `@register(kind, name)`. |

Registered names:
- front ends: `logmel`, `mfcc`, `carfac`
- models: `transformer_ctc`, `transformer_ctc_conv1d`, `conformer_ctc`, `conformer_ctc_conv2d`
- corpora: `librispeech`, `mls_portuguese`, `mls_polish`, `local_folder`

Library defaults (`ModelConfig`) are a small Transformer-CTC. The thesis scripts use `conformer_ctc`, size `m` (d_model 256, 12 layers, 18.5 M parameters).

---

## Repository layout

```
asr-perceptual-experiments/
├── src/asrlib/                   The library
│   ├── __init__.py               Public API
│   ├── asr.py                    ASR class, assert_comparable()
│   ├── cache.py                  FeatureStore: on-disk feature cache
│   ├── conditions.py             Condition, NoiseBank, level (dB SPL) helpers
│   ├── config.py                 ASRConfig and its parts; config hashing
│   ├── constants.py              Sample rate, hop, dB SPL reference, CARFAC commit
│   ├── data.py                   Corpora, FeatureDataset, batching
│   ├── features.py               Normalizer, Featurizer, SpecAugment
│   ├── frontends.py              LogMel, MFCC, CARFAC
│   ├── metrics.py                WER/CER/PER/WPFER, bootstrap, paired_bootstrap
│   ├── models.py                 Transformer-CTC and Conformer-CTC models
│   ├── registry.py               register() / build()
│   ├── tokenizer.py              Character tokenizers
│   ├── train.py                  Trainer
│   ├── utils.py                  Helpers (seeding, device choice, environment info)
│   └── workspace.py              Workspace (file locations)
│
├── Trainings/
│   ├── args/main.py (+ .sbatch)  Main training script, configured from the command line (recipes, corpus, size)
│   ├── basic/main.py (+ .sbatch) First experiment: log-mel + Transformer-CTC, every setting written out
│   ├── basic/retrain_frontend.py Retrain an existing model's exact config with another front end
│   ├── carfac_sweep/             CARFAC parameter sweep: main.py, sweep.py (one run per command), submit_sweep.sh
│   └── ablations/                Sweep script with multi-level training options (--level-range, --variants, --mix)
│
├── Evaluations/
│   ├── basic/benchmark_model.py      Evaluate one model or a folder of models on all conditions
│   ├── basic/benchmark_multiple.py   Copy of benchmark_model.py set up for a whole folder
│   ├── basic/compare_models.py       Two front ends, condition by condition, with paired significance tests
│   ├── basic/frontend_conditions.py  Error rate vs condition, one figure per noise, plus LaTeX tables
│   ├── basic/custom_figures.py       Thesis figures: error rate vs SNR or level, 1–6 panels
│   ├── carfac_sweep/sweep.py         Summary table and figure of the CARFAC sweep
│   ├── latency/rtfx.py (+ .sbatch)   Inference speed (latency, RTFx) per front end
│   ├── size/size_figure.py           Model-size experiment: front ends across xs/s/m/l
│   ├── stem_delta_plots/             ΔWER vs SNR across several compare_models runs
│   └── Live/live_run.py              Live microphone ASR (buffer or VAD mode)
│
├── Housekeeping/prepare_noise.py  Download the noises (DEMAND, LibriSpeech babble) into noise/
├── notes/asr_skeleton.py          Design skeleton of the library
├── notes/run_e2e.py               End-to-end smoke test on a tiny synthetic corpus (no data needed)
├── tests/                         pytest: configs/hashes, languages, multi-level training
├── requirements.txt, pyproject.toml
└── LICENSE
```

## Workspace layout

Data and outputs live in the workspace root, not in git:

```
<root>/
├── datasets/        Corpora (local copies; Hugging Face cache)
├── features/        <frontend cache key>/<corpus>/<split>_<n>/<condition>/  rate.npy, index.npz, meta.json, DONE
├── noise/           cafeteria/, car/, kitchen/, office/, babble/, splits.json
├── models/          <name>.pt + <name>_meta.json   (<name>_last.pt while training)
├── Backup_Models/   Finished models, grouped by experiment (copied from models/ by hand)
├── results/         <name>/per_utt/<split>__<condition>.csv
└── logs/            Slurm logs
```

Model names are `<date>_<frontend>_<dataset>_<noise>_s<seed>_<hash>`. The evaluation scripts find models by config hash in `models/` and `Backup_Models/`.

---

## Running experiments ([Northwestern's Quest](https://www.it.northwestern.edu/departments/it-services-support/research/computing/quest/)-specific flow)

Training (GPU node; CARFAC features are cached first, on the CPU):

```bash
sbatch Trainings/args/main.sbatch --frontend carfac --recipe train100
python Trainings/args/main.py --help        # All options
```

| Recipe | Data | Peak LR | Warmup | SpecAugment masks | Early stop |
|---|---|---|---|---|---|
| `train100` | LibriSpeech 100 h | 5e-4 | 10k | 2 + 2 | none |
| `train360`, `train960` | 360 h / 960 h | 4e-4 | 30k | 4 + 4 | 10 epochs |
| `train360_long`, `train960_long` | 360 h / 960 h, 150 epochs, select on dev-other | 4e-4 | 30k | 4 + 4 | none |
| `mls100h` | MLS Portuguese, fixed 100 h subset | as `train100` | | | |
| `mls9h` | MLS Portuguese 9 h, 300 epochs | 2e-4 | 4k | 2 + 2 | none |

Other options: `--corpus {librispeech, mls_portuguese, mls_polish}`, `--arch`, `--size {xs, s, m, l}`, `--val-split`, `--peak-lr`, `--warmup`, `--seed`, `--level-range LOW HIGH` (multi-level training), `--dry-run` (print the config and hash only). Training resumes from `<name>_last.pt` if the job is resubmitted.

Evaluation (CPU is fine for the figure scripts): set the globals at the top of the script, then run it.

```bash
python Evaluations/basic/benchmark_model.py   # Writes results/<name>/per_utt/*.csv
python Evaluations/basic/compare_models.py    # Paired comparison of two models
```

Usual workflow: train → copy the model to `Backup_Models/<group>/` → `benchmark_model.py` → `compare_models.py` / figure scripts.

---

## Data, conditions and metrics

- **English:** LibriSpeech (`train.100`, `train.360`, `train.500`, `train.960`, `validation`, `validation.other`, `test`, `test.other`).
- **Portuguese:** Multilingual LibriSpeech (`train`, `train.9h`, `train.100h`, `dev`, `test`). Polish is supported in code but not used in the thesis.
- **Conditions:** white noise, DEMAND (cafeteria, car, kitchen, office) and babble, at SNRs from 40 to −10 dB; speech levels in dB SPL. Training can also use random levels (multi-level training).
- **Metrics:** WER, CER, and the S/D/I counts, with bootstrap confidence intervals and paired bootstrap tests. PER and WPFER (phoneme-feature weighted) are English only (g2p_en).

## CARFAC front end

CARFAC v2 (JAX), pinned to commit `77d8a91`. Settings:
- 80 channels (erb_per_step 0.42, 33–7600 Hz)
- AGC decimation (6, 2, 2, 2)
- output: NAP plus rest output, pooled to 10 ms frames with a 25 ms Hann window, channels low → high, cached as float16, then `log(rate + 1e-3)` and global normalization.

## Tests

```bash
pytest                       # tests/test_config.py, test_languages.py, test_multilevel.py
python notes/run_e2e.py      # Whole pipeline on synthetic data
```

## License

CC0 1.0 Universal (see `LICENSE`). CARFAC is Google's, under its own license.

## References

- R. F. Lyon, *Human and Machine Hearing* (2017); CARFAC: https://github.com/google/carfac
- Lyon et al., "The CARFAC v2 cochlear model in Matlab, NumPy, and JAX" (2023)