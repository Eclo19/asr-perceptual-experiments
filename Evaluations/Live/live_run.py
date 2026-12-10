"""
Live speech recognition from the microphone with a trained asrlib model (e.g. on a MacBook).

Two modes (MODE below):
    "buffer"  record BUFFER_S seconds, transcribe them, print the text, repeat
    "vad"     wait for speech, record until it ends, transcribe that utterance, print, repeat

Recording runs in its own thread, so no audio is lost while a chunk is being transcribed.
Each chunk goes through ASR.transcribe(): the same level calibration, front end (log-mel, MFCC
or CARFAC), normalization and greedy CTC decoding as in evaluation. Stop with Ctrl+C.

Set the globals below and run:   python live_asr.py

Setup on the Mac (once), in the environment that has asrlib installed (pip install -e <repo>):
    pip install soundcard              # Microphone access (or set BACKEND = "sounddevice")
    pip install silero-vad             # Only for VAD_METHOD = "silero"
macOS asks for microphone permission the first time: allow it for Terminal / VS Code
(System Settings → Privacy & Security → Microphone), then start the script again.
CARFAC models also need JAX (pip install "carfac[jax] @ git+https://github.com/google/carfac.git@<commit>#subdirectory=python").

To test without a microphone, set INPUT_FILE to a .wav/.flac: it is streamed as if it were live.

Author: Eric Oliveira
Date: 12/08/2026

* Written with the help of Claude *

"""

import json
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

# CARFAC (JAX) on the CPU: it is much faster there than on a GPU (sequential per-sample filter)
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch


# =============================================================================
# SETTINGS
# =============================================================================

# The trained model; its <name>_meta.json next to it is read if present (for the summary)
MODEL_PT = "Backup_Models/Test_Models/conformer_ctc_portuguese_100/2026-12-03_carfac-agc-log_mls_portuguese-train.100h_clean_s30_8028bc.pt"

# "buffer" (fixed chunks) or "vad" (one utterance at a time)
MODE = "vad"

# Buffer mode: seconds per chunk
BUFFER_S = 1.0

# VAD mode: "energy" (built in, no extra packages) or "silero" (pip install silero-vad; more robust in noise)
VAD_METHOD = "energy"

# Energy VAD: speech = level this many dB above the background noise floor (measured at start-up)
ENERGY_START_DB = 10.0                     # To start an utterance
ENERGY_STOP_DB = 6.0                       # To stay in it (lower: hysteresis, so pauses inside words don't cut it)
CALIBRATION_S = 1.0                        # Stay quiet this long at start-up while the noise floor is measured

# Silero VAD: speech probability per 32 ms frame above this counts as speech
SILERO_THRESHOLD = 0.5

# VAD timing (both methods)
START_FRAMES = 3                           # Consecutive speech frames (32 ms each) to start an utterance
END_SILENCE_S = 0.7                        # Silence that ends an utterance
PRE_ROLL_S = 0.3                           # Audio kept from before the start, so the first sound isn't cut
MIN_UTTERANCE_S = 0.4                      # Shorter detections (clicks, coughs) are dropped
MAX_UTTERANCE_S = 20.0                     # Longer speech is cut and transcribed in pieces

# Buffer mode: chunks quieter than this (dBFS, RMS) are skipped, because level calibration would
# amplify silence to speech level and the model would transcribe noise
SILENCE_GATE_DBFS = -55.0

# Scale each chunk to the model's training level (65 dB SPL) first, as in evaluation. Keep True:
# CARFAC is level-sensitive, and a laptop microphone records far below that level
CALIBRATE_LEVEL = True

# "soundcard" or "sounddevice"
BACKEND = "soundcard"

# Recording sample rate: 16000 = the model's rate. If the microphone refuses it, set 48000
# (the audio is resampled to 16 kHz before transcription)
RECORD_SR = 16000

# None = the default microphone; else part of its name, e.g. "MacBook Pro Microphone"
MICROPHONE = None

# "cpu" or "mps" (Apple GPU, for the model only); None = cpu
DEVICE = "mps"

# A .wav/.flac to stream instead of the microphone (testing); None = microphone
INPUT_FILE = None


# =============================================================================
# Audio input: microphone (soundcard / sounddevice) or a file played as if live
# =============================================================================

FRAME = 512                                 # Samples per frame at 16 kHz (32 ms): Silero's frame size
MODEL_SR = 16000


class Microphone:
    """Records in a background thread and hands out 16 kHz mono frames of FRAME samples."""

    def __init__(self):
        self.frames: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._leftover = np.zeros(0, dtype=np.float32)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _push(self, block: np.ndarray, sr: int) -> None:
        """Mono float32 block at `sr` → frames of FRAME samples at 16 kHz."""
        if sr != MODEL_SR:
            import torchaudio
            block = torchaudio.functional.resample(torch.from_numpy(block), sr, MODEL_SR).numpy()
        data = np.concatenate([self._leftover, block.astype(np.float32)])
        n = len(data) // FRAME
        for k in range(n):
            self.frames.put(data[k * FRAME:(k + 1) * FRAME])
        self._leftover = data[n * FRAME:]

    def _run(self):
        block = int(RECORD_SR * 0.1)                                    # 100 ms per read
        if INPUT_FILE:
            self._run_file(block)
        elif BACKEND == "sounddevice":
            import sounddevice as sd
            with sd.InputStream(samplerate=RECORD_SR, channels=1, dtype="float32", device=MICROPHONE,
                                blocksize=block) as stream:
                while not self._stop.is_set():
                    data, _ = stream.read(block)
                    self._push(data[:, 0], RECORD_SR)
        else:
            import soundcard as sc
            mic = sc.get_microphone(MICROPHONE) if MICROPHONE else sc.default_microphone()
            with mic.recorder(samplerate=RECORD_SR, channels=1) as rec:
                while not self._stop.is_set():
                    self._push(rec.record(numframes=block)[:, 0], RECORD_SR)

    def _run_file(self, block: int):
        """Stream a file at real-time speed, then a few seconds of silence so the last utterance ends."""
        import soundfile as sf
        data, sr = sf.read(str(Path(INPUT_FILE).expanduser()), dtype="float32", always_2d=True)
        data = np.concatenate([data[:, 0], np.zeros(int(3 * sr), dtype=np.float32)])
        step = int(sr * 0.1)
        for start in range(0, len(data), step):
            if self._stop.is_set():
                break
            self._push(data[start:start + step], sr)
            time.sleep(0.1)
        self.frames.put(None)                                           # End of file

    def device_name(self) -> str:
        if INPUT_FILE:
            return f"file {INPUT_FILE}"
        if BACKEND == "sounddevice":
            import sounddevice as sd
            return sd.query_devices(MICROPHONE, "input")["name"]
        import soundcard as sc
        return (sc.get_microphone(MICROPHONE) if MICROPHONE else sc.default_microphone()).name


# =============================================================================
# Voice activity detection: one decision per 32 ms frame
# =============================================================================

def dbfs(x: np.ndarray) -> float:
    """RMS level in dBFS (−inf for digital silence)."""
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20 * np.log10(r) if r > 0 else float("-inf")


class EnergyVAD:
    """Speech = frame level above the background noise floor, with hysteresis.

    The floor is measured during the first CALIBRATION_S seconds (stay quiet), then follows
    slow changes of the background while no one is speaking."""

    def __init__(self):
        self.floor: float | None = None
        self._calib: list[float] = []

    def calibrate(self, frame: np.ndarray) -> bool:
        """Feed start-up frames; True once the floor is set."""
        self._calib.append(dbfs(frame))
        if len(self._calib) * FRAME / MODEL_SR >= CALIBRATION_S:
            levels = [v for v in self._calib if np.isfinite(v)] or [-90.0]
            self.floor = float(np.median(levels))
            return True
        return False

    def is_speech(self, frame: np.ndarray, in_speech: bool) -> bool:
        level = dbfs(frame)
        speech = level > self.floor + (ENERGY_STOP_DB if in_speech else ENERGY_START_DB)
        # Track the background slowly, only while silent (so speech never raises the floor)
        if not speech and not in_speech and np.isfinite(level):
            self.floor = 0.98 * self.floor + 0.02 * level
        return speech


class SileroVAD:
    """Silero VAD (pip install silero-vad): a small neural network, more robust to noise than energy."""

    def __init__(self):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad()
        self.floor = None

    def calibrate(self, frame: np.ndarray) -> bool:
        return True

    def is_speech(self, frame: np.ndarray, in_speech: bool) -> bool:
        prob = float(self.model(torch.from_numpy(frame), MODEL_SR))
        return prob > (SILERO_THRESHOLD - 0.15 if in_speech else SILERO_THRESHOLD)


# =============================================================================
# Model
# =============================================================================

def load_model():
    """The ASR model from MODEL_PT, plus a one-line summary from its meta file if present."""
    from asrlib import ASR

    pt = Path(MODEL_PT).expanduser().resolve()
    if not pt.exists():
        sys.exit(f"Model not found: {pt}")

    # A throwaway workspace: transcription needs no datasets, caches or results folders
    root = Path(tempfile.gettempdir()) / "asrlib_live"
    asr = ASR.load(pt, root=root, device=DEVICE or "cpu")

    meta_path = pt.with_name(f"{pt.stem}_meta.json")
    summary = f"{asr.cfg.frontend.name}, {asr.cfg.model.arch}, {asr.n_params / 1e6:.1f} M parameters"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        test = meta.get("evaluations", {}).get(f"{asr.cfg.data.test_split}/clean")
        summary += f", trained on {meta['dataset'].get('train_split', '?')}"
        if test:
            summary += f" (test WER {test['wer']:.1%})"
    else:
        summary += f"  (no {meta_path.name} found; not needed to transcribe)"
    return asr, summary


def clear_status() -> None:
    """Erase the "● speech" indicator line (ANSI: carriage return + clear line)."""
    print("\r\033[K", end="", flush=True)


def transcribe(asr, audio: np.ndarray) -> None:
    """Transcribe one chunk and print it with its length and processing time."""
    clear_status()
    t0 = time.perf_counter()
    text = asr.transcribe(audio, sr=MODEL_SR, calibrate_level=CALIBRATE_LEVEL)
    took = time.perf_counter() - t0
    print(f"[{len(audio) / MODEL_SR:4.1f} s audio, {took:4.2f} s] {text.strip() or '(nothing recognized)'}",
          flush=True)


# =============================================================================
# Modes
# =============================================================================

def run_buffer(asr, mic: Microphone) -> None:
    """Fixed chunks of BUFFER_S seconds, back to back."""
    n_frames = int(round(BUFFER_S * MODEL_SR / FRAME))
    print(f"Listening: transcribing every {n_frames * FRAME / MODEL_SR:.1f} s. Ctrl+C to stop.\n")
    chunk = []
    while True:
        frame = mic.frames.get()
        if frame is None:
            break
        chunk.append(frame)
        if len(chunk) == n_frames:
            audio = np.concatenate(chunk)
            chunk = []
            if dbfs(audio) < SILENCE_GATE_DBFS:
                print(f"[{BUFFER_S:4.1f} s audio] (silence)", flush=True)
            else:
                transcribe(asr, audio)
    if chunk and dbfs(np.concatenate(chunk)) >= SILENCE_GATE_DBFS:
        transcribe(asr, np.concatenate(chunk))


def run_vad(asr, mic: Microphone) -> None:
    """Wait for speech, record until END_SILENCE_S of silence, transcribe, repeat."""
    vad = SileroVAD() if VAD_METHOD == "silero" else EnergyVAD()
    if VAD_METHOD == "energy":
        print(f"Measuring background noise: stay quiet for {CALIBRATION_S:g} s...")
        while True:
            frame = mic.frames.get()
            if frame is None or vad.calibrate(frame):
                break
        print(f"  noise floor {vad.floor:.1f} dBFS; speech starts {ENERGY_START_DB:g} dB above it")
    print("Listening: speak, then pause. Ctrl+C to stop.\n")

    pre_roll = int(PRE_ROLL_S * MODEL_SR / FRAME)
    end_frames = int(END_SILENCE_S * MODEL_SR / FRAME)
    max_frames = int(MAX_UTTERANCE_S * MODEL_SR / FRAME)
    min_frames = int(MIN_UTTERANCE_S * MODEL_SR / FRAME)

    history: list[np.ndarray] = []            # Recent frames before speech starts (pre-roll + start run)
    utterance: list[np.ndarray] = []
    in_speech, run, silence = False, 0, 0

    while True:
        frame = mic.frames.get()
        if frame is None:
            break
        speech = vad.is_speech(frame, in_speech)

        if not in_speech:
            history = (history + [frame])[-(pre_roll + START_FRAMES):]
            run = run + 1 if speech else 0
            if run >= START_FRAMES:
                in_speech, utterance, silence = True, list(history), 0
                print("  ● speech", end="\r", flush=True)
            continue

        utterance.append(frame)
        silence = 0 if speech else silence + 1
        ended = silence >= end_frames
        if ended or len(utterance) >= max_frames:
            # Drop the trailing silence (keep a little), then transcribe if long enough
            audio_frames = utterance[:len(utterance) - max(0, silence - 3)] if ended else utterance
            if len(audio_frames) - pre_roll >= min_frames:
                transcribe(asr, np.concatenate(audio_frames))
            else:
                clear_status()                  # Too short (click, cough): dropped
            if ended:
                in_speech, run, history, utterance = False, 0, [], []
            else:                               # Cut at MAX_UTTERANCE_S: keep listening to the same speech
                utterance, silence = [], 0


# =============================================================================
# Run
# =============================================================================

def main():
    print("Loading model...")
    asr, summary = load_model()
    print(f"  {Path(MODEL_PT).name}\n  {summary}")
    if MODE not in ("buffer", "vad"):
        sys.exit(f"MODE must be 'buffer' or 'vad', not {MODE!r}")

    # Warm up (CARFAC compiles on first use, a few seconds) so the first real chunk isn't slow
    asr.transcribe(np.zeros(MODEL_SR, dtype=np.float32), sr=MODEL_SR, calibrate_level=False)

    mic = Microphone()
    print(f"  input: {mic.device_name()}\n")
    mic.start()
    try:
        run_buffer(asr, mic) if MODE == "buffer" else run_vad(asr, mic)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        mic.stop()


if __name__ == "__main__":
    main()