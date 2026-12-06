import numpy as np
import pytest

from conftest import RATE, rms_db, tone
from micstudio import dsp


def run(stage, x, block=480):
    out = np.empty_like(x)
    for k in range(0, len(x), block):
        out[k:k + block] = stage(x[k:k + block])
    return out


def test_gain():
    assert rms_db(run(dsp.Gain(6.0), tone(1000))) - rms_db(tone(1000)) == pytest.approx(6.0, abs=0.01)


def test_compressor_applies_the_ratio_above_threshold():
    # Well above the threshold the output level must move 1/ratio dB per input dB (the detector's
    # absolute offset cancels out when comparing two input levels).
    def out_level(amp_db):
        c = dsp.Comp(thresh_db=-60, ratio=4.0, attack_ms=1, release_ms=50, knee_db=0.001)
        return rms_db(run(c, tone(1000, 1.0, amp_db))[RATE // 2:])

    slope = (out_level(-20) - out_level(-30)) / 10
    assert slope == pytest.approx(1 / 4, abs=0.03)


def test_compressor_leaves_quiet_signal_alone():
    x = tone(1000, 1.0, -60)
    y = run(dsp.Comp(thresh_db=-30, ratio=4.0), x)
    assert rms_db(y[RATE // 2:]) == pytest.approx(rms_db(x[RATE // 2:]), abs=0.1)


def test_compressor_makeup_gain():
    x = tone(1000, 1.0, -60)
    y = run(dsp.Comp(thresh_db=-30, ratio=4.0, makeup_db=6.0), x)
    assert rms_db(y[RATE // 2:]) - rms_db(x[RATE // 2:]) == pytest.approx(6.0, abs=0.1)


def test_limiter_never_exceeds_ceiling():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(RATE) * 0.8                # hot noise, many samples above 1.0
    y = run(dsp.Limiter(ceiling_db=-2.5, release_ms=60), x)
    assert np.max(np.abs(y)) <= 10 ** (-2.5 / 20) + 1e-9


def test_limiter_is_transparent_below_ceiling():
    x = tone(1000, 1.0, -20)
    y = run(dsp.Limiter(ceiling_db=-2.5), x)
    assert np.allclose(x, y)


def test_limiter_recovers_after_a_peak():
    x = tone(1000, 2.0, -20)
    x[1000] = 2.0                                      # one huge sample
    y = run(dsp.Limiter(ceiling_db=-2.5, release_ms=60), x)
    assert abs(rms_db(y[-RATE // 2:]) - rms_db(x[-RATE // 2:])) < 0.1


def test_expander_attenuates_below_threshold_only():
    quiet = tone(1000, 1.0, -70)
    loud = tone(1000, 1.0, -20)
    e = lambda: dsp.Expander(thresh_db=-55, ratio=2.0, range_db=12)
    assert rms_db(run(e(), quiet)[RATE // 2:]) < rms_db(quiet[RATE // 2:]) - 6
    assert rms_db(run(e(), loud)[RATE // 2:]) == pytest.approx(rms_db(loud[RATE // 2:]), abs=0.05)


def test_parallel_compression_adds_level_to_quiet_passages():
    x = tone(1000, 1.0, -50)
    y = run(dsp.ParComp(thresh_db=-60, ratio=8.0, makeup_db=12, mix_db=-8), x)
    assert rms_db(y[RATE // 2:]) > rms_db(x[RATE // 2:]) + 1.0


def test_saturator_only_adds_harmonics_and_keeps_fundamental():
    x = tone(200, 1.0, -20)
    y = run(dsp.Saturator(), x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    a, b = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    k1, k2 = np.argmin(abs(f - 200)), np.argmin(abs(f - 400))
    assert 20 * np.log10(b[k1] / a[k1]) == pytest.approx(0.0, abs=1.0)   # fundamental stays within 1 dB
    assert b[k2] > 10 * a[k2]                                            # second harmonic appears
