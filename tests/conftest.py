import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RATE = 48000


def tone(freq, seconds=1.0, amp_db=-20.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return 10 ** (amp_db / 20) * np.sin(2 * np.pi * freq * t)


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def synthetic_speech(seconds=6.0, seed=0, snr_db=5.0):
    """Voice-like test signal: a 120 Hz harmonic series with a syllable-rate envelope, plus white noise.

    Returns (noisy, clean). Not speech, but it has a pitch, formant-ish spectral tilt and on/off
    structure, which is enough to check that a denoiser removes steady noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    clean = sum((1.0 / k) * np.sin(2 * np.pi * 120 * k * t) for k in range(1, 30))
    env = np.clip(np.sin(2 * np.pi * 1.5 * t), 0, None) ** 0.5  # ~1.5 "syllables" per second, with pauses
    clean *= env
    clean *= 10 ** (-24 / 20) / np.sqrt(np.mean(clean ** 2))
    noise = rng.standard_normal(len(t))
    noise *= np.sqrt(np.mean(clean ** 2)) / 10 ** (snr_db / 20) / np.sqrt(np.mean(noise ** 2))
    return clean + noise, clean


@pytest.fixture
def speechlike():
    return synthetic_speech()
