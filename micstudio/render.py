"""Offline rendering: run a recording through a chain in 10 ms blocks (same code as the live engine)."""
from __future__ import annotations

import numpy as np
import scipy.signal as ss
import soundfile as sf

from . import dsp
from .config import RATE


def read_mono48k(path) -> np.ndarray:
    """Read a WAV/FLAC as float64 mono at 48 kHz (first channel; resampled if needed)."""
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x[:, 0]
    if sr != RATE:
        g = np.gcd(int(sr), RATE)
        x = ss.resample_poly(x, RATE // g, int(sr) // g)
    return x


def render_file(src, dst, cfg) -> dict:
    """Process ``src`` with chain ``cfg`` and write a 32-bit float WAV. Returns timing and peak info."""
    import time
    x = read_mono48k(src)
    t0 = time.perf_counter()
    y = dsp.run_offline(cfg, x)
    rtf = (time.perf_counter() - t0) / (len(x) / RATE)  # real-time factor: < 1 means faster than real time
    sf.write(str(dst), y.astype(np.float32), RATE, subtype="FLOAT")
    return {"seconds": len(x) / RATE, "rtf": rtf, "peak_dbfs": float(dsp.db(np.max(np.abs(y)))) if len(y) else None}


def short_term_lufs_median(x) -> float:
    """Median of 3 s short-term loudness (0.5 s hop), ignoring silence. Used to set the output level."""
    import pyloudnorm as pyln
    meter = pyln.Meter(RATE)
    w, h = 3 * RATE, RATE // 2
    vals = []
    for k in range(0, max(len(x) - w, 1), h):
        seg = x[k:k + w]
        if len(seg) < w:
            break
        v = meter.integrated_loudness(seg)
        if np.isfinite(v) and v > -60:
            vals.append(v)
    if not vals:
        raise ValueError("no signal above -60 LUFS found; is the recording silent?")
    return float(np.median(vals))


def calibrate_gain(src, cfg, target_lufs: float = -20.0) -> dict:
    """How many dB to add to the chain so the typical speech level of ``src`` lands on ``target_lufs``."""
    x = read_mono48k(src)
    y = dsp.run_offline(cfg, x)
    cur = short_term_lufs_median(y)
    return {"short_term_lufs_median": cur, "target_lufs": target_lufs, "adjust_db": round(target_lufs - cur, 2)}
