"""Neural stages (``{"type": "model", "name": ...}`` in a chain). Weights are never bundled."""
from __future__ import annotations

import numpy as np

from . import config


class ModelNotAvailable(RuntimeError):
    """Raised when the ONNX weights have not been downloaded yet."""


def dpdfnet_model_path(model: str = "dpdfnet2_48khz_hr"):
    """Path of the downloaded ONNX file, or None if absent. Never touches the network."""
    p = config.dpdfnet_dir() / f"{model}.onnx"
    return p if p.exists() else None


class DPDF:
    """DPDFNet-2 (48 kHz) streaming denoiser on CPU through ONNX Runtime.

    Takes and returns 10 ms blocks; the output lags the input by a fixed ``delay`` samples
    (560 = 11.7 ms, measured by cross-correlation). ``attn_limit_db`` caps the amount of
    suppression by mixing the delayed dry signal back in (0 = no cap).
    """

    def __init__(self, model="dpdfnet2_48khz_hr", attn_limit_db=0, delay=560):
        if dpdfnet_model_path(model) is None:
            raise ModelNotAvailable(
                f"DPDFNet weights for {model!r} not found in {config.dpdfnet_dir()}. "
                "Run: python -m micstudio models download")
        import dpdfnet  # imported late so that chains without a model never load onnxruntime
        self.e = dpdfnet.StreamEnhancer(model=model, onnx_path=dpdfnet_model_path(model))
        self.mix = 10 ** (-attn_limit_db / 20) if attn_limit_db else 0.0
        self.fifo = np.zeros(0, np.float64)
        self.delay = delay
        self.delay_ms = delay / config.RATE * 1000
        self.dry = np.zeros(delay)

    def __call__(self, x):
        y = self.e.process(x.astype(np.float32), sample_rate=config.RATE).astype(np.float64)
        self.fifo = np.concatenate([self.fifo, y])
        n = len(x)
        if len(self.fifo) < n:  # only right after start: pad with silence
            out = np.concatenate([np.zeros(n - len(self.fifo)), self.fifo])
            self.fifo = np.zeros(0)
        else:
            out, self.fifo = self.fifo[:n], self.fifo[n:]
        if self.mix:
            d = np.concatenate([self.dry, x])
            dry, self.dry = d[:n], d[n:]
            out = out + self.mix * dry
        return out


def load_model(name, **kw):
    if name == "dpdf":
        return DPDF(**kw)
    raise ValueError(f"unknown model {name!r} (available: 'dpdf')")
