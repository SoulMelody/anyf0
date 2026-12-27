"""VocalShifter (vslib_x64.dll) F0 estimator — Python reimplementation.

Reverse-engineered from the vslib analysis path:

    AS_AnalyzeWaveDataEX  (decompile/10005A50.c)
      └─ sub_100052E0     (decompile/100052E0.c)   threading + per-frame fan-out
          └─ StartAddress (decompile/10005120.c)   one worker thread
              ├─ sub_10003950  (decompile/10003950.c)  freq sweep / candidates
              │    └─ sub_10003830 (decompile/10003830.c) sliding-DFT 1 bin
              └─ sub_10003B60  (decompile/10003B60.c)  magnitude / RMS / onset

Building blocks:

  * Pyramid (sub_10002680): 7-level Haar decimation, filter ``0.25·prev + 0.5·cur
    + 0.25·next``, downsample by 2 — so level k samples at sr/2^k.
  * Sliding DFT (sub_10003830): for a given test freq f, compute *one* complex
    DFT bin over a window of length ``N = round(25·sr_lvl / f)`` (≈12.5 cycles).
    The output is ``(π/(2N)) * Σ x·sin``, ``(π/(2N)) * Σ x·cos``; magnitude is
    used as the salience for that f-candidate.
  * Per-frame: choose pyramid level ``k`` such that ``f * 2^k`` lands in the
    "comfortable" Q range of the level (vslib does ``while (a4[6]*f > level_len
    >> shift) shift++``); then evaluate magnitude at log-spaced candidates.
  * `pit_analyze[4]` (ICP+0..+6) holds the top-4 frequency candidates per frame.
  * Continuity post-process (vslib's full version is more involved; we use a
    Viterbi over magnitude + log-frequency-jump penalty).

This is *NOT* a byte-exact replica — vslib's coefficient tables, threading
work distribution, and dyn-mode masks are not reproduced. It is a faithful
algorithmic match suitable as an F0 estimator with vslib-comparable behavior:
multi-resolution sliding DFT + Viterbi smoothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ====================================================================
# Pyramid (sub_10002680): 7-level Haar decimation
# ====================================================================

_PYRAMID_LEVELS = 7


def _build_pyramid(x: np.ndarray, levels: int = _PYRAMID_LEVELS) -> list[np.ndarray]:
    """Return [x, x↓2, x↓4, ..., x↓2^levels].

    Filter at each level (sub_10002680, lines 426-449):
        y[i] = 0.25 * (x[2i-1] + x[2i+1]) + 0.5 * x[2i]
    Endpoints clamped (we use np.pad with edge values).
    """
    out = [x.astype(np.float64, copy=False)]
    cur = out[0]
    for _ in range(levels):
        n_in = len(cur)
        n_out = n_in // 2
        if n_out < 4:
            break
        prev = np.concatenate([[cur[0]], cur[:-1]])
        nxt = np.concatenate([cur[1:], [cur[-1]]])
        smoothed = 0.25 * prev + 0.5 * cur + 0.25 * nxt
        cur = smoothed[1:1 + 2 * n_out:2].copy()
        out.append(cur)
    return out


# ====================================================================
# STFT-based magnitude grid + linear bin interpolation
# ====================================================================

# vslib's analysis Q: window contains ~12.5 cycles (constant-Q-ish).
# Comes from `(int)(25.0 / freq * sr_level + 0.5) / 2` in the C code.
_CYCLES_PER_WINDOW = 12.5


# ====================================================================
# Per-frame candidates: pick pyramid level + sweep log-spaced freqs
# ====================================================================

def _level_for_freq(freq: float, sr: float, base_n: int) -> int:
    """Choose pyramid level ``k`` analogous to vslib's
    ``while (a4[6]*pow_factor > N >> shift) shift++``.

    Concretely: prefer the deepest level whose Nyquist still admits this freq
    AND whose window of ~12.5 cycles fits comfortably inside ``base_n``.
    """
    k = 0
    while k < _PYRAMID_LEVELS - 1:
        sr_lvl = sr / (1 << (k + 1))
        if freq * 4.0 > sr_lvl:          # too close to Nyquist of next level
            return k
        n_window = int(2 * _CYCLES_PER_WINDOW * sr_lvl / freq)
        if n_window * 4 < (base_n >> (k + 1)):
            return k
        k += 1
    return k


def _stft_magnitudes(x: np.ndarray, sr_lvl: float, hop: int,
                     n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """One STFT pass over a pyramid level. Returns ``(freqs, mag[n_frames, n_bins])``.

    Uses a Hann-windowed real FFT with hop ``hop`` (samples in the level's rate).
    Frames are zero-padded at the start so center 0 maps to frame 0.
    """
    if len(x) < n_fft:
        return np.zeros(n_fft // 2 + 1), np.zeros((0, n_fft // 2 + 1))
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode='constant')
    n_frames = (len(xp) - n_fft) // hop + 1
    win = np.hanning(n_fft)
    # strided view
    shape = (n_frames, n_fft)
    strides = (xp.strides[0] * hop, xp.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=shape, strides=strides, writeable=False)
    spec = np.fft.rfft(frames * win, n=n_fft, axis=-1)
    mag = np.abs(spec) * (2.0 / n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr_lvl)
    return freqs, mag


def _compute_mag_matrix(pyramid: list[np.ndarray], sr: float,
                        frame_centers: np.ndarray,
                        freqs_query: np.ndarray) -> np.ndarray:
    """Return ``(n_frames, n_freqs)`` magnitude matrix.

    Strategy: group candidates by pyramid level. For each level run *one*
    STFT, then for each candidate at that level, linearly interpolate its
    magnitude per frame from neighboring FFT bins. STFT cost is amortized
    over all candidates at that level.

    The STFT window length is sized so the analysis Q (~12.5 cycles)
    matches vslib's per-frequency windowing for the lowest freq routed to
    that level — slightly oversized for higher freqs at the same level,
    but a single FFT size per level is much faster than 64 separate calls.
    """
    n_frames = len(frame_centers)
    n_freqs = len(freqs_query)
    mag_out = np.zeros((n_frames, n_freqs), dtype=np.float64)
    base_n = len(pyramid[0])
    # Group candidates by chosen level.
    cand_levels = np.array(
        [_level_for_freq(f, sr, base_n) for f in freqs_query], dtype=np.int32)
    base_hop = max(1, int(frame_centers[1] - frame_centers[0]) if n_frames > 1 else 1)
    for k in np.unique(cand_levels):
        mask = cand_levels == k
        if k >= len(pyramid):
            continue
        x_lvl = pyramid[k]
        sr_lvl = sr / (1 << k)
        hop_lvl = max(1, base_hop >> k)
        # FFT size: cover ~12.5 cycles of the lowest freq at this level,
        # rounded up to power of 2 for FFT speed.
        f_lowest = float(np.min(freqs_query[mask]))
        n_target = int(2 * _CYCLES_PER_WINDOW * sr_lvl / max(f_lowest, 1e-3))
        n_fft = 1 << max(8, (n_target - 1).bit_length())
        n_fft = min(n_fft, len(x_lvl))
        bin_freqs, mag_grid = _stft_magnitudes(x_lvl, sr_lvl, hop_lvl, n_fft)
        if mag_grid.shape[0] == 0:
            continue
        # Map our frame_centers (in base-rate samples) to STFT frame indices
        # at this level. STFT frame i is centered on sample `i*hop_lvl` in the
        # original (un-padded) signal, because we padded by n_fft/2. Without
        # this padding the centers would be off by n_fft/2 — which causes a
        # visible time-axis shift relative to vslib's output.
        # Use *fractional* frame indices + linear interpolation along the
        # frame axis so deep-pyramid levels (large hop_lvl) don't snap each
        # base-rate center to the nearest 2^k samples (which was the source
        # of the residual misalignment).
        centers_lvl = frame_centers >> k
        frame_pos = centers_lvl.astype(np.float64) / hop_lvl
        f_lo = np.clip(np.floor(frame_pos).astype(np.int64),
                       0, mag_grid.shape[0] - 1)
        f_hi = np.clip(f_lo + 1, 0, mag_grid.shape[0] - 1)
        f_frac = frame_pos - f_lo
        # For each candidate freq at this level, interpolate magnitude across
        # bins (frequency axis) AND across frames (time axis).
        cand_idx = np.where(mask)[0]
        cand_freqs = freqs_query[cand_idx]
        bin_pos = cand_freqs * n_fft / sr_lvl
        bin_lo = np.clip(np.floor(bin_pos).astype(np.int64),
                         0, mag_grid.shape[1] - 1)
        bin_hi = np.clip(bin_lo + 1, 0, mag_grid.shape[1] - 1)
        b_frac = bin_pos - bin_lo
        # Bilinear gather: shape (n_frames, n_cands_at_level).
        m_lo_lo = mag_grid[f_lo[:, None], bin_lo[None, :]]
        m_lo_hi = mag_grid[f_lo[:, None], bin_hi[None, :]]
        m_hi_lo = mag_grid[f_hi[:, None], bin_lo[None, :]]
        m_hi_hi = mag_grid[f_hi[:, None], bin_hi[None, :]]
        m_lo = m_lo_lo + (m_lo_hi - m_lo_lo) * b_frac
        m_hi = m_hi_lo + (m_hi_hi - m_hi_lo) * b_frac
        mag_out[:, cand_idx] = m_lo + (m_hi - m_lo) * f_frac[:, None]
    return mag_out


# ====================================================================
# Viterbi continuity over frames — vectorized over top-K candidates
# ====================================================================

def _viterbi_pick(freqs: np.ndarray, mag: np.ndarray,
                  jump_penalty_per_octave: float = 8.0,
                  k_top: int = 4,
                  mag_floor_ratio: float = 0.05) -> np.ndarray:
    """Pick one F0 per frame by min-cost path through top-``k_top`` candidates.

    Cost: ``-log(mag) + jump_penalty * |log2(f / f_prev)|``.

    Frames whose top candidate falls below ``mag_floor_ratio * global_max``
    are unvoiced (output 0).
    """
    n_frames, n_freqs = mag.shape
    out = np.zeros(n_frames, dtype=np.float64)
    if n_frames == 0 or n_freqs == 0:
        return out
    k = min(k_top, n_freqs)
    # Top-k indices per frame (unordered within k); then sort descending by mag.
    if k < n_freqs:
        idx = np.argpartition(-mag, k - 1, axis=1)[:, :k]
    else:
        idx = np.broadcast_to(np.arange(n_freqs), (n_frames, n_freqs)).copy()
    top_mag = np.take_along_axis(mag, idx, axis=1)
    order = np.argsort(-top_mag, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    top_mag = np.take_along_axis(top_mag, order, axis=1)
    top_freq = freqs[idx]
    top_logf = np.log2(np.maximum(top_freq, 1e-9))

    global_max = float(np.max(top_mag)) if top_mag.size else 0.0
    voiced_mask = top_mag[:, 0] > global_max * mag_floor_ratio

    salience = -np.log(np.maximum(top_mag, 1e-12))
    cost = salience[0].copy()
    bp = np.full((n_frames, k), -1, dtype=np.int32)
    for t in range(1, n_frames):
        diff = np.abs(top_logf[t][None, :] - top_logf[t - 1][:, None])
        trans = jump_penalty_per_octave * diff
        total = cost[:, None] + trans
        bp[t] = np.argmin(total, axis=0)
        cost = total[bp[t], np.arange(k)] + salience[t]

    # Back-trace.
    cur = int(np.argmin(cost))
    for t in range(n_frames - 1, -1, -1):
        if voiced_mask[t]:
            out[t] = top_freq[t, cur]
        cur = bp[t, cur] if t > 0 else cur
    return out


# ====================================================================
# Public API
# ====================================================================

@dataclass
class VocalShifterF0:
    """Configurable vslib-style F0 estimator.

    Parameters mirror common F0 trackers; ``frame_period_ms`` is the analysis
    hop, ``n_candidates`` is the per-frame frequency sweep resolution, and
    ``jump_penalty_per_octave`` controls the Viterbi continuity weight.
    """
    sr: int = 44100
    fmin: float = 60.0
    fmax: float = 1000.0
    frame_period_ms: float = 5.0
    n_candidates: int = 64
    jump_penalty_per_octave: float = 8.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.ndim > 1:
            x = x.mean(axis=-1)
        x = x.astype(np.float64, copy=False)
        if len(x) < int(self.sr / self.fmin) * 2:
            return np.zeros(0, dtype=np.float64)
        pyramid = _build_pyramid(x)
        hop = max(1, int(self.frame_period_ms / 1000.0 * self.sr))
        # Match the convention used by pyworld / libf0: ceil(n / hop) frames,
        # i.e. one frame per hop step from sample 0 up to and including the
        # last partial frame. Using n // hop drops the trailing frame and
        # produces a 1-frame mismatch on the time axis vs. other extractors.
        n_frames = (len(x) + hop - 1) // hop
        if n_frames == 0:
            return np.zeros(0, dtype=np.float64)
        frame_centers = (np.arange(n_frames, dtype=np.int64) * hop)
        freqs = np.geomspace(self.fmin, self.fmax, self.n_candidates)
        mag = _compute_mag_matrix(pyramid, float(self.sr), frame_centers, freqs)
        return _viterbi_pick(freqs, mag,
                             jump_penalty_per_octave=self.jump_penalty_per_octave)


# ====================================================================
# Self-test (sweep + steady tone)
# ====================================================================

if __name__ == '__main__':
    sr = 44100
    # Steady A4 tone for 1 s
    t = np.arange(sr) / sr
    x = np.sin(2 * math.pi * 440.0 * t)
    f0 = VocalShifterF0(sr=sr, fmin=80.0, fmax=1000.0,
                        frame_period_ms=10.0, n_candidates=128)(x)
    voiced = f0[f0 > 0]
    assert len(voiced) > 50, f"too few voiced frames: {len(voiced)}"
    median = float(np.median(voiced))
    assert abs(median - 440.0) < 5.0, f"median={median} not near 440 Hz"
    print(f"OK: median F0 = {median:.2f} Hz (expected ~440)")

    # Sweep test 200 → 800 Hz
    t = np.arange(sr) / sr
    f_inst = 200.0 + 600.0 * t
    phase = 2 * math.pi * np.cumsum(f_inst) / sr
    x_sweep = np.sin(phase)
    f0_sweep = VocalShifterF0(sr=sr, fmin=80.0, fmax=1000.0,
                              frame_period_ms=10.0, n_candidates=128)(x_sweep)
    n = len(f0_sweep)
    head = float(np.median(f0_sweep[10:n // 4]))
    tail = float(np.median(f0_sweep[3 * n // 4:n - 10]))
    assert abs(head - 260) < 60 and abs(tail - 740) < 80, (head, tail)
    print(f"OK: sweep head={head:.1f} Hz, tail={tail:.1f} Hz")
