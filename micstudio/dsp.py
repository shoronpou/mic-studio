"""The signal-processing stages.

The offline renderer and the live engine run exactly this code, so a render of a recording
matches what the live chain would have produced. Every stage is causal (never looks ahead) and
carries its state from one block to the next, so it can be fed 10 ms blocks.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.signal as ss

from .config import RATE


def rbj(kind, fc, gain_db=0.0, q=0.707):
    """Biquad coefficients from the RBJ Audio EQ Cookbook, as [b0 b1 b2 a0 a1 a2] / a0.

    Same formulas as Equalizer APO's PK / LSC / HSC / HP / LP filters, so a chain's EQ can be
    transcribed to Equalizer APO one-to-one.
    """
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * fc / RATE
    cw, sw = math.cos(w), math.sin(w)
    al = sw / (2 * q)
    if kind == "PK":
        b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == "LSC":
        sq = 2 * math.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
    elif kind == "HSC":
        sq = 2 * math.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    elif kind == "HP":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]; a = [1 + al, -2 * cw, 1 - al]
    elif kind == "LP":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]; a = [1 + al, -2 * cw, 1 - al]
    else:
        raise ValueError(f"unknown filter kind {kind!r}")
    return np.array(b + a) / a[0]


def sos_of(filters):
    """[(kind, fc, gain_db, q), ...] -> second-order sections for scipy."""
    return np.array([rbj(*f) for f in filters]) if filters else np.zeros((0, 6))


def db(v):
    return 20 * np.log10(np.maximum(np.abs(v), 1e-12))


class SOS:
    """Stateful cascade of biquads."""

    def __init__(self, sos):
        self.sos = sos
        self.zi = np.zeros((len(sos), 2))

    def __call__(self, x):
        if len(self.sos) == 0:
            return x
        y, self.zi = ss.sosfilt(self.sos, x, zi=self.zi)
        return y


class Env:
    """Peak envelope follower with separate attack / release times (ms).

    Within a block the recursion is approximated with two one-pole low-pass filters (run with
    ``lfilter`` so no per-sample Python loop is needed) and combined with ``max``.
    """

    def __init__(self, attack_ms, release_ms):
        self.aa = math.exp(-1 / (RATE * attack_ms / 1000))
        self.ar = math.exp(-1 / (RATE * release_ms / 1000))
        self.za = np.zeros(1)
        self.zr = np.zeros(1)

    def __call__(self, x):
        r = np.abs(x)
        ya, self.za = ss.lfilter([1 - self.aa], [1, -self.aa], r, zi=self.za)
        yr, self.zr = ss.lfilter([1 - self.ar], [1, -self.ar], r, zi=self.zr)
        return np.maximum(ya, yr)


class Gain:
    def __init__(self, gain_db):
        self.g = 10 ** (gain_db / 20)

    def __call__(self, x):
        return x * self.g


class DeEsser:
    """Split-band de-esser.

    Isolates ``lo``..``hi`` Hz with a causal band-pass and reduces only that band by ``ratio``
    once its own level exceeds ``thresh_db``. The rest of the signal is "input minus band", so
    the two paths stay phase-aligned.
    """

    def __init__(self, lo=4000, hi=9500, thresh_db=-32, ratio=4.0, attack_ms=1, release_ms=40):
        self.bp = SOS(ss.butter(2, [lo, hi], "band", fs=RATE, output="sos"))
        self.env = Env(attack_ms, release_ms)
        self.t, self.r = thresh_db, ratio

    def __call__(self, x):
        b = self.bp(x)
        lv = db(self.env(b))
        g = 10 ** (-np.maximum(lv - self.t, 0) * (1 - 1 / self.r) / 20)
        return x - b + b * g


class Comp:
    """Feed-forward compressor with a soft knee and make-up gain."""

    def __init__(self, thresh_db=-28, ratio=3.0, attack_ms=5, release_ms=120, knee_db=6, makeup_db=0):
        self.env = Env(attack_ms, release_ms)
        self.t, self.r, self.k, self.m = thresh_db, ratio, knee_db, makeup_db

    def __call__(self, x):
        lv = db(self.env(x))
        over = lv - self.t
        k = self.k
        red = np.where(over <= -k / 2, 0.0,
                       np.where(over >= k / 2, over * (1 - 1 / self.r),
                                (1 - 1 / self.r) * (over + k / 2) ** 2 / (2 * k)))
        return x * 10 ** ((self.m - red) / 20)


class Limiter:
    """Peak limiter without look-ahead: instant attack, ``release_ms`` recovery, ceiling in dBFS."""

    def __init__(self, ceiling_db=-1.5, release_ms=60):
        self.c = 10 ** (ceiling_db / 20)
        self.ar = math.exp(-1 / (RATE * release_ms / 1000))
        self.g = 1.0

    def __call__(self, x):
        need = np.minimum(1.0, self.c / np.maximum(np.abs(x), 1e-12))
        out, self.g = _lim_loop(x, need, self.g, self.ar)
        return out


def _lim_loop_py(x, need, g, ar):
    """Gain follows the minimum requirement: drops immediately, recovers toward 1 with the release."""
    out = np.empty_like(x)
    for i in range(len(x)):
        n = need[i]
        g = n if n < g else min(n, 1 - (1 - g) * ar)
        out[i] = x[i] * g
    return out, g


try:  # numba is optional: same result, just a faster per-sample loop
    import numba
    _lim_loop = numba.njit(cache=True)(_lim_loop_py)
except Exception:  # pragma: no cover - depends on the environment
    _lim_loop = _lim_loop_py


class Expander:
    """Downward expander (gentler than a gate): below ``thresh_db`` reduce by ``ratio``, at most ``range_db``."""

    def __init__(self, thresh_db=-55, ratio=2.0, range_db=12, attack_ms=2, release_ms=150):
        self.env = Env(attack_ms, release_ms)
        self.t, self.r, self.rg = thresh_db, ratio, range_db

    def __call__(self, x):
        lv = db(self.env(x))
        under = np.maximum(self.t - lv, 0)
        red = np.minimum(under * (self.r - 1), self.rg)
        return x * 10 ** (-red / 20)


class Exciter:
    """Adds high-frequency harmonics generated from the (denoised) voice itself.

    Full-wave rectifies (``rect``) or soft-clips (``tanh``) the signal above ``hp_hz`` and mixes
    only the products above ``out_hp_hz`` back in at ``mix_db``. Measured to move the spectrum
    toward a brighter target but to hurt NISQA badly (see docs/DESIGN.md), so no shipped chain uses it.
    """

    def __init__(self, hp_hz=3000, drive_db=12, out_hp_hz=6000, mix_db=-18, mode="rect"):
        self.hp = SOS(ss.butter(2, hp_hz, "high", fs=RATE, output="sos"))
        self.hp2 = SOS(ss.butter(4, out_hp_hz, "high", fs=RATE, output="sos"))
        self.drive = 10 ** (drive_db / 20)
        self.mix = 10 ** (mix_db / 20)
        self.mode = mode

    def __call__(self, x):
        b = self.hp(x)
        if self.mode == "rect":
            s = np.abs(b)  # even harmonics; level-proportional, so no drive needed
        else:
            s = b - np.tanh(b * self.drive) / self.drive  # odd harmonics: only the distortion product
        return x + self.mix * self.hp2(s)


class Saturator:
    """Low-mid "thickness" by harmonic generation.

    Takes ``lo``..``hi`` Hz, distorts it tube-style (2nd + 3rd harmonics) and mixes only the
    products between ``post_lo`` and ``post_hi`` back at ``mix_db``. The original band is not
    boosted, so EQ cuts in the box-resonance region are left alone.
    """

    def __init__(self, lo=100, hi=500, drive_db=12, even=0.5, mix_db=-12, post_lo=150, post_hi=4000):
        self.bp = SOS(ss.butter(2, [lo, hi], "band", fs=RATE, output="sos"))
        self.post = SOS(np.vstack([ss.butter(2, post_lo, "high", fs=RATE, output="sos"),
                                   ss.butter(2, post_hi, "low", fs=RATE, output="sos")]))
        self.k = 10 ** (drive_db / 20)
        self.even = even
        self.mix = 10 ** (mix_db / 20)

    def __call__(self, x):
        u = self.bp(x) * self.k
        d = (np.tanh(u + self.even * u * u) - u) / self.k  # distortion product only
        return x + self.mix * self.post(d)


class ParComp:
    """Parallel compression: a heavily compressed copy mixed under the original (denser tails)."""

    def __init__(self, thresh_db=-40, ratio=8.0, attack_ms=3, release_ms=80, makeup_db=12, mix_db=-8):
        self.c = Comp(thresh_db, ratio, attack_ms, release_ms, 6, makeup_db)
        self.mix = 10 ** (mix_db / 20)

    def __call__(self, x):
        return x + self.mix * self.c(x)


STAGE_TYPES = ("eq", "gain", "deess", "comp", "lim", "exp", "exciter", "sat", "pcomp", "model")


def build(cfg):
    """cfg: {"stages": [{"type": "eq", "filters": [...]}, {"type": "comp", ...}, ...]} -> list of callables."""
    st = []
    for s in cfg["stages"]:
        t = s["type"]
        p = {k: v for k, v in s.items() if k != "type"}
        if t == "eq":
            st.append(SOS(sos_of([tuple(f) for f in p["filters"]])))
        elif t == "gain":
            st.append(Gain(p["db"]))
        elif t == "deess":
            st.append(DeEsser(**p))
        elif t == "comp":
            st.append(Comp(**p))
        elif t == "lim":
            st.append(Limiter(**p))
        elif t == "exp":
            st.append(Expander(**p))
        elif t == "exciter":
            st.append(Exciter(**p))
        elif t == "sat":
            st.append(Saturator(**p))
        elif t == "pcomp":
            st.append(ParComp(**p))
        elif t == "model":
            from .models import load_model
            st.append(load_model(**p))
        else:
            raise ValueError(f"unknown stage type {t!r}; expected one of {STAGE_TYPES}")
    return st


class Chain:
    def __init__(self, cfg):
        self.stages = build(cfg)
        self.delay_ms = sum(getattr(s, "delay_ms", 0.0) for s in self.stages)

    def __call__(self, block):
        y = block
        for s in self.stages:
            y = s(y)
        return y


def run_offline(cfg, x, block=480):
    """Process a whole signal in 480-sample (10 ms) blocks, exactly as the live engine does."""
    ch = Chain(cfg)
    out = np.empty_like(x)
    for k in range(0, len(x), block):
        out[k:k + block] = ch(x[k:k + block])
    return out
