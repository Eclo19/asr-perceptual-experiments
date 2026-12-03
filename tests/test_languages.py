"""
Tests for other languages: Portuguese / Polish tokenizers, the Multilingual LibriSpeech corpus
(split names, the fixed 100 h subset), English-only PER, and unchanged English hashes.

    pytest tests/test_languages.py

Author: Eric Oliveira
Date: 12/02/2026

* Written with the help of Claude *

"""

import io
import math
import unicodedata

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from asrlib import ASRConfig, CLEAN, CarfacConfig, DataConfig, LogMelConfig, MFCCConfig, ModelConfig, TrainConfig
from asrlib.metrics import EvalResult
from asrlib.registry import build


# =============================================================================
# Tokenizers
# =============================================================================

def test_portuguese_round_trip_keeps_accents():
    tok = build("tokenizer", "char_pt")
    text = "a ação do pão é açúcar à noite e o avô lê"
    assert tok.decode(tok.encode(text)) == text
    assert tok.language == "pt" and tok.vocab_size == 3 + 28 + 13


def test_polish_round_trip_keeps_accents():
    tok = build("tokenizer", "char_pl")
    text = "zażółć gęślą jaźń łódź"
    assert tok.decode(tok.encode(text)) == text
    assert tok.language == "pl" and tok.vocab_size == 3 + 28 + 9


def test_decomposed_accents_are_composed_not_split():
    # "ã" written as a + combining tilde (two code points) must become one character, not a space
    tok = build("tokenizer", "char_pt")
    decomposed = unicodedata.normalize("NFD", "não")
    assert len(decomposed) == 4
    assert tok.normalize(decomposed) == "não"


def test_unknown_characters_become_spaces_and_english_is_unchanged():
    pt = build("tokenizer", "char_pt")
    assert pt.normalize("Olá, Mundo!  ñ") == "olá mundo"
    en = build("tokenizer", "char")
    assert en.language == "en" and en.vocab_size == 31
    assert en.normalize("ação") == "a o"                    # English alphabet: accents are not letters


# =============================================================================
# English-only PER
# =============================================================================

def test_phonemes_can_be_switched_off():
    r = EvalResult.from_utterances("clean", ["u1"], ["olá mundo"], ["ola mundo"], ci=False, with_phonemes=False)
    assert r.per_utt.p_err.isna().all()
    assert r.wer == pytest.approx(0.5)


# =============================================================================
# Multilingual LibriSpeech corpus (fake local parquet files)
# =============================================================================

def _flac(seconds: float, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype=np.float32), sr, format="FLAC")
    return buf.getvalue()


def _write_split(root, lang, split, n, seconds=10.0):
    folder = root / f"mls_{lang}" / split
    folder.mkdir(parents=True)
    pd.DataFrame({
        "id": [f"{lang}_{split}_{i}" for i in range(n)],
        "transcript": [f"frase número {i}" for i in range(n)],
        "audio": [{"bytes": _flac(seconds), "path": None} for _ in range(n)],
        "audio_duration": [seconds] * n,
    }).to_parquet(folder / "0000.parquet")


@pytest.fixture
def mls_root(tmp_path):
    for split, n in (("train", 30), ("train.9h", 6), ("validation", 4), ("test", 5)):
        _write_split(tmp_path, "portuguese", split, n)
    return tmp_path


def test_mls_splits_load_from_local_folders(mls_root):
    for split, n in (("train", 30), ("train.9h", 6), ("validation", 4), ("test", 5)):
        c = build("corpus", "mls_portuguese", split=split, datasets_dir=mls_root)
        assert len(c) == n and c.name == "mls_portuguese"
    c = build("corpus", "mls_portuguese", split="test", datasets_dir=mls_root)
    u = c[0]
    assert u.text == "frase número 0" and u.wave.shape[0] == 160000
    assert (c.durations() == 160000).all()


def test_mls_durations_match_decoded_audio_not_the_rounded_column(tmp_path):
    # audio_duration is rounded in the real data; the frame contract needs the exact sample count
    folder = tmp_path / "mls_portuguese" / "test"
    folder.mkdir(parents=True)
    n = [160123, 170001, 155555]
    pd.DataFrame({"id": [f"u{i}" for i in range(3)], "transcript": ["a"] * 3,
                  "audio": [{"bytes": _flac(k / 16000), "path": None} for k in n],
                  "audio_duration": [round(k / 16000, 2) for k in n]}).to_parquet(folder / "0000.parquet")
    c = build("corpus", "mls_portuguese", split="test", datasets_dir=tmp_path)
    assert list(c.durations()) == [len(c[i].wave) for i in range(3)] == n


def test_mls_100h_subset_is_fixed_and_bounded(mls_root, monkeypatch):
    from asrlib.data import MultilingualLibriSpeech
    # 30 utterances × 10 s; a 0.05 h (180 s) subset must take 18 of them, the same ones every time
    monkeypatch.setattr(MultilingualLibriSpeech, "SUBSET_HOURS", {"train.100h": 0.05})
    monkeypatch.setattr(MultilingualLibriSpeech, "local_dir",
                        lambda self: self.datasets_dir / self.name / ("train" if self.split == "train.100h" else self.split))
    a = build("corpus", "mls_portuguese", split="train.100h", datasets_dir=mls_root)
    b = build("corpus", "mls_portuguese", split="train.100h", datasets_dir=mls_root)
    assert len(a) == 18 and a.utt_ids() == b.utt_ids()
    assert a.durations().sum() / 16000 <= 180


def test_mls_rejects_unknown_splits_and_shards(mls_root):
    with pytest.raises(ValueError):
        build("corpus", "mls_portuguese", split="train.100", datasets_dir=mls_root)
    with pytest.raises(ValueError):
        build("corpus", "mls_portuguese", split="train", datasets_dir=mls_root, n_shards=3)


# =============================================================================
# English models keep their hashes
# =============================================================================

def test_english_hashes_unchanged():
    car = CarfacConfig(car_params={
        "velocity_scale": 0.1, "v_offset": 0.04, "min_zeta": 0.1, "max_zeta": 0.35,
        "first_pole_theta": 0.95 * math.pi, "zero_ratio": math.sqrt(2), "high_f_damping_compression": 0.5,
        "erb_per_step": 0.42, "min_pole_hz": 30, "erb_break_freq": 165.3, "erb_q": 1000 / (24.7 * 4.37),
        "ac_corner_hz": 20, "high_f_factor": 0.0},
        agc_params={"decimation": (6, 2, 2, 2)}, ihc_params={}, open_loop=False, post="log", pooling="hann25")
    data = DataConfig(corpus="librispeech", train_split="train.100", n_train_shards=None, val_split="validation",
                      test_split="test", source="auto", max_train_seconds=None)
    model = ModelConfig(arch="conformer_ctc", d_model=256, n_heads=4, n_layers=12, d_ff=1024, dropout=0.1)
    train = TrainConfig(epochs=100, peak_lr=5e-4, warmup_steps=10_000, weight_decay=0.01, max_frames_per_batch=35_000,
                        grad_clip=1.0, amp="auto",
                        specaugment={"freq_masks": 2, "freq_width": 27, "time_masks": 2, "time_width": 50,
                                     "scale_freq_to_n_feats": True},
                        train_conditions=(CLEAN,), n_noisy_variants=0, early_stop_patience=None, num_workers=6)
    kw = dict(model=model, data=data, train=train, norm="global", tokenizer="char", seed=30)
    assert ASRConfig(frontend=car, **kw).hash() == "0b1a55"
    assert ASRConfig(frontend=LogMelConfig(n_mels=80), **kw).hash() == "44568e"
    assert ASRConfig(frontend=MFCCConfig(), **kw).hash() == "9c4af7"