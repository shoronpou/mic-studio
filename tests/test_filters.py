import numpy as np
import pytest
import scipy.signal as ss

from conftest import RATE, rms_db, tone
from micstudio import dsp


def gain_at(filters, f):
    _, h = ss.sosfreqz(dsp.sos_of(filters), worN=[f], fs=RATE)
    return 20 * np.log10(abs(h[0]))


def test_peaking_gain_at_center_matches_request():
    assert gain_at([("PK", 1000, 6.0, 1.0)], 1000) == pytest.approx(6.0, abs=0.01)
    assert gain_at([("PK", 1000, -4.0, 2.0)], 1000) == pytest.approx(-4.0, abs=0.01)


def test_peaking_is_flat_far_from_center():
    assert abs(gain_at([("PK", 1000, 9.0, 4.0)], 10000)) < 0.5


def test_shelves_reach_requested_gain_at_the_extremes():
    assert gain_at([("LSC", 200, 5.0, 0.707)], 20) == pytest.approx(5.0, abs=0.1)
    assert gain_at([("HSC", 5000, -6.0, 0.707)], 20000) == pytest.approx(-6.0, abs=0.5)
    assert abs(gain_at([("LSC", 200, 5.0, 0.707)], 10000)) < 0.1


def test_highpass_cuts_rumble_and_keeps_voice():
    hp = [("HP", 80, 0, 0.707)]
    assert gain_at(hp, 20) < -20
    assert gain_at(hp, 1000) == pytest.approx(0.0, abs=0.05)
    assert gain_at(hp, 80) == pytest.approx(-3.0, abs=0.2)  # corner at -3 dB for Q = 0.707


def test_lowpass_mirror():
    lp = [("LP", 8000, 0, 0.707)]
    assert gain_at(lp, 500) == pytest.approx(0.0, abs=0.05)
    assert gain_at(lp, 20000) < -10


def test_unknown_filter_kind_is_rejected():
    with pytest.raises(ValueError):
        dsp.rbj("BOGUS", 1000)


def test_empty_eq_is_pass_through():
    x = tone(440)
    assert np.array_equal(dsp.SOS(dsp.sos_of([]))(x), x)


def test_eq_stage_attenuates_tone_in_the_time_domain():
    x = tone(40, 1.0, -10)
    y = dsp.run_offline({"stages": [{"type": "eq", "filters": [["HP", 80, 0, 0.707]]}]}, x)
    assert rms_db(y[RATE // 2:]) < rms_db(x) - 8
