"""DPDFNet tests. They need the downloaded weights and are skipped otherwise:
    python -m micstudio models download
"""
import numpy as np
import pytest

from conftest import RATE, rms_db, synthetic_speech
from micstudio import config, dsp, models

HAVE_WEIGHTS = models.dpdfnet_model_path() is not None
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="DPDFNet weights not downloaded (python -m micstudio models download)")


def test_missing_weights_raise_a_helpful_error(monkeypatch, tmp_path):
    monkeypatch.setenv("MIC_STUDIO_DATA", str(tmp_path))
    with pytest.raises(models.ModelNotAvailable, match="models download"):
        models.DPDF()


@needs_weights
def test_denoiser_removes_steady_noise_in_pauses():
    noisy, clean = synthetic_speech(8.0, snr_db=0.0)
    y = dsp.run_offline({"stages": [{"type": "model", "name": "dpdf"}]}, noisy)
    assert len(y) == len(noisy) and np.all(np.isfinite(y))
    pause = (clean == 0)  # envelope is exactly zero between "syllables"
    pause[: RATE // 2] = False  # skip start-up
    # let the model settle one block after each syllable ends: erode the mask
    k = RATE // 10
    pause = np.convolve(pause.astype(float), np.ones(k), "same") >= k
    assert pause.sum() > RATE
    assert rms_db(y[pause]) < rms_db(noisy[pause]) - 10


@needs_weights
def test_model_delay_is_what_the_chain_reports():
    ch = dsp.Chain({"stages": [{"type": "model", "name": "dpdf"}]})
    assert ch.delay_ms == pytest.approx(11.667, abs=0.01)  # 560 samples at 48 kHz


@needs_weights
def test_model_is_deterministic_across_runs():
    x = synthetic_speech(2.0)[0]
    cfg = {"stages": [{"type": "model", "name": "dpdf"}]}
    assert np.allclose(dsp.run_offline(cfg, x), dsp.run_offline(cfg, x), atol=1e-6)


@needs_weights
def test_shipped_neural_chain_runs_and_respects_the_limiter():
    x = synthetic_speech(3.0)[0]
    y = dsp.run_offline(config.load_chain("starter"), x)
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 10 ** (-2.5 / 20) + 1e-9
