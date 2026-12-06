"""Block processing: feeding 10 ms blocks must give the same samples as processing in one piece."""
import numpy as np
import pytest

from conftest import RATE, synthetic_speech
from micstudio import config, dsp

from pathlib import Path

NO_MODEL = str(Path(__file__).parent / "fixtures" / "no_model.json")
NO_MODEL_CHAINS = [NO_MODEL]


@pytest.mark.parametrize("name", NO_MODEL_CHAINS)
@pytest.mark.parametrize("block", [480, 128, 1000])
def test_block_size_does_not_change_the_result(name, block):
    x = synthetic_speech(2.0)[0]
    cfg = config.load_chain(name)
    whole = dsp.run_offline(cfg, x, block=len(x))
    blocked = dsp.run_offline(cfg, x, block=block)
    assert np.allclose(whole, blocked, atol=1e-9)


def test_every_stage_type_is_block_invariant():
    stages = [
        {"type": "eq", "filters": [["HP", 80, 0, 0.707], ["PK", 200, 3, 0.9], ["HSC", 9000, -2, 0.707]]},
        {"type": "exp", "thresh_db": -55},
        {"type": "deess"},
        {"type": "comp"},
        {"type": "exciter", "mode": "tanh"},
        {"type": "sat"},
        {"type": "pcomp"},
        {"type": "gain", "db": 3},
        {"type": "lim", "ceiling_db": -2.5},
    ]
    x = synthetic_speech(2.0)[0]
    a = dsp.run_offline({"stages": stages}, x, block=len(x))
    b = dsp.run_offline({"stages": stages}, x, block=480)
    assert np.allclose(a, b, atol=1e-9)


def test_chain_output_length_matches_input_and_is_finite():
    x = synthetic_speech(1.0)[0]
    y = dsp.run_offline(config.load_chain(NO_MODEL), x)
    assert y.shape == x.shape and np.all(np.isfinite(y))


def test_ragged_final_block_is_handled():
    x = synthetic_speech(1.0)[0][: RATE + 123]
    y = dsp.run_offline(config.load_chain(NO_MODEL), x)
    assert len(y) == len(x)


def test_unknown_stage_type_is_rejected():
    with pytest.raises(ValueError):
        dsp.build({"stages": [{"type": "autotune"}]})


def test_limiter_ceiling_holds_for_the_whole_shipped_dsp_chain():
    x = synthetic_speech(2.0)[0] * 30  # absurdly hot input
    y = dsp.run_offline(config.load_chain(NO_MODEL), x)
    assert np.max(np.abs(y)) <= 10 ** (-2.5 / 20) + 1e-9
