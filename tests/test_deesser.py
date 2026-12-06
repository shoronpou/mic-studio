import numpy as np
import pytest

from conftest import RATE, rms_db, tone
from micstudio import dsp


def run(stage, x, block=480):
    out = np.empty_like(x)
    for k in range(0, len(x), block):
        out[k:k + block] = stage(x[k:k + block])
    return out


def settle(x):
    return x[RATE // 2:]


def test_loud_sibilance_is_reduced():
    x = tone(6500, 1.0, -20)
    y = run(dsp.DeEsser(lo=4000, hi=9500, thresh_db=-36, ratio=4.0), x)
    reduction = rms_db(settle(x)) - rms_db(settle(y))
    assert reduction > 6          # ~20 dB over threshold at ratio 4 -> up to ~15 dB


def test_sibilance_below_threshold_is_untouched():
    x = tone(6500, 1.0, -60)
    y = run(dsp.DeEsser(thresh_db=-36, ratio=4.0), x)
    assert rms_db(settle(y)) == pytest.approx(rms_db(settle(x)), abs=0.3)


def test_voiced_low_frequencies_are_untouched_even_when_loud():
    x = tone(300, 1.0, -6)
    y = run(dsp.DeEsser(lo=4000, hi=9500, thresh_db=-36, ratio=4.0), x)
    assert rms_db(settle(y)) == pytest.approx(rms_db(settle(x)), abs=0.3)


def test_higher_ratio_reduces_more():
    x = tone(6500, 1.0, -20)
    mild = rms_db(settle(run(dsp.DeEsser(ratio=2.0), x)))
    hard = rms_db(settle(run(dsp.DeEsser(ratio=8.0), x)))
    assert hard < mild - 2


def test_only_the_band_is_touched_in_a_mixed_signal():
    x = tone(300, 1.0, -20) + tone(6500, 1.0, -20)
    y = run(dsp.DeEsser(thresh_db=-36, ratio=6.0), x)
    f = np.fft.rfftfreq(len(settle(x)), 1 / RATE)
    a, b = np.abs(np.fft.rfft(settle(x))), np.abs(np.fft.rfft(settle(y)))
    lo, hi = np.argmin(abs(f - 300)), np.argmin(abs(f - 6500))
    assert 20 * np.log10(b[lo] / a[lo]) == pytest.approx(0.0, abs=0.5)
    assert 20 * np.log10(b[hi] / a[hi]) < -6
