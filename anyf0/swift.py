# Inference logic adapted from swift-f0 (https://github.com/lars76/swift-f0),
# MIT License, Copyright (c) 2025-2026 Lars Nieradzik.

import pathlib

import librosa
import numpy as np
import onnxruntime as ort
from jaxtyping import Float

SAMPLE_RATE = 16000
HOP = 256
FRAME_PERIOD = HOP / SAMPLE_RATE
FMIN = 46.875
FMAX = 2093.75
LOOKAHEAD_FRAMES = 10
LEFT_FRAMES = 11
WINDOW_FRAMES = 1875
SILENCE_PEAK = 1e-3


def _default_model_path() -> pathlib.Path:
    cwd_path = pathlib.Path("swift_f0.onnx")
    if cwd_path.is_file():
        return cwd_path
    return pathlib.Path(__file__).resolve().parent.parent / "swift_f0.onnx"


class SWIFT:
    def __init__(
        self,
        model_path: str | pathlib.Path | None = None,
        sample_rate: int = 16000,
        hop_size: int = 160,
        ort_providers: list[str] | None = None,
    ):
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.ort_providers = ort_providers or ["CPUExecutionProvider"]
        path = pathlib.Path(model_path) if model_path is not None else _default_model_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"SwiftF0 model not found at {path}. Run `uv run scripts/download_swift.py` first."
            )
        self.session = ort.InferenceSession(str(path), providers=self.ort_providers)

    def _run(self, audio: np.ndarray, fmin: float, fmax: float) -> tuple[np.ndarray, np.ndarray]:
        pitch, confidence = self.session.run(
            ["pitch", "confidence"],
            {
                "audio": audio[None, :].astype(np.float32, copy=False),
                "fmin": np.asarray(fmin, dtype=np.float32),
                "fmax": np.asarray(fmax, dtype=np.float32),
            },
        )
        pitch = np.asarray(pitch[0], dtype=np.float64)
        confidence = np.asarray(confidence[0], dtype=np.float64)
        n = len(confidence)
        hops = audio[: n * HOP].reshape(n, HOP) if len(audio) >= HOP else audio[None, :]
        confidence[np.abs(hops).max(axis=1) < SILENCE_PEAK] = 0.0
        return pitch, confidence

    def get_f0(
        self,
        x: Float[np.ndarray, " T"],
        f0_min: float = 50,
        f0_max: float = 1100,
        p_len: int | None = None,
        confidence_threshold: float = 0.9,
    ) -> Float[np.ndarray, " F"]:
        if p_len is None:
            p_len = x.shape[0] // self.hop_size

        signal = np.asarray(x, dtype=np.float32)
        if self.sample_rate != SAMPLE_RATE:
            signal = librosa.resample(signal, orig_sr=self.sample_rate, target_sr=SAMPLE_RATE)

        fmin = max(f0_min, FMIN)
        fmax = min(f0_max, FMAX)
        if not fmin < fmax:
            raise ValueError(f"Require fmin < fmax within [{FMIN}, {FMAX}] Hz, got {f0_min}..{f0_max}")

        n = max(1, len(signal) // HOP)
        pitches, confidences = [], []
        for start in range(0, n, WINDOW_FRAMES):
            end = min(start + WINDOW_FRAMES, n)
            left = max(0, start - LEFT_FRAMES)
            window = signal[left * HOP : (end + LOOKAHEAD_FRAMES) * HOP] if end < n else signal[left * HOP :]
            pitch, confidence = self._run(window, fmin, fmax)
            pitches.append(pitch[start - left : end - left])
            confidences.append(confidence[start - left : end - left])

        pitch = np.nan_to_num(np.concatenate(pitches), nan=0.0)
        confidence = np.concatenate(confidences)
        pitch[confidence < confidence_threshold] = 0.0
        timestamps = np.arange(len(pitch)) * FRAME_PERIOD
        target_time = (np.arange(p_len) * self.hop_size + self.hop_size / 2) / self.sample_rate
        return np.interp(target_time, timestamps, pitch, left=0.0, right=0.0)
