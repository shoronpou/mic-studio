"""The live engine's queue logic, driven by synthetic blocks (no audio device involved)."""
import numpy as np
import pytest

from conftest import synthetic_speech, tone
from micstudio.config import BLOCK, RATE
from micstudio.live import Bridge

RAW = {"stages": []}


def blocks(x):
    return [x[k:k + BLOCK] for k in range(0, len(x) - BLOCK + 1, BLOCK)]


def test_pass_through_is_delayed_by_exactly_target_q_blocks():
    x = tone(440, 1.0, -20)
    b = Bridge(RAW, target_q=3)
    out = []
    for blk in blocks(x):
        b.process_block(blk)
        out.append(b.fill_output(BLOCK))
    y = np.concatenate(out)
    # nothing is played until 3 blocks are queued; after that the stream is the input, 2 blocks late
    # (the 3rd block is queued and immediately consumed in the same callback pair)
    delay = 2 * BLOCK
    assert np.all(y[:delay] == 0)
    assert np.allclose(y[delay:], x[:len(y) - delay].astype(np.float32), atol=1e-6)
    assert b.stats["out_underflow"] == 0


def test_output_starvation_is_counted_and_recovered():
    b = Bridge(RAW, target_q=3)
    x = tone(440, 1.0, -20)
    for blk in blocks(x)[:5]:
        b.process_block(blk)
    for _ in range(5):
        b.fill_output(BLOCK)
    y = b.fill_output(BLOCK)                 # nothing left: underflow
    assert b.stats["out_underflow"] == 1 and np.all(y == 0)
    assert b.priming is True                 # waits for the queue to refill instead of stuttering
    for blk in blocks(x)[5:9]:
        b.process_block(blk)
    assert np.any(b.fill_output(BLOCK) != 0)


def test_clock_drift_drops_quiet_blocks_first():
    b = Bridge(RAW, target_q=3)
    quiet = np.zeros(BLOCK)
    for _ in range(5):                       # producer runs ahead, silence -> a drop is allowed once > target+1
        b.process_block(quiet)
    assert b.stats["dropped"] >= 1
    assert len(b.q) <= 4


def test_loud_blocks_are_kept_until_the_queue_is_far_too_long():
    b = Bridge(RAW, target_q=3)
    loud = tone(440, BLOCK / RATE, -10)
    for _ in range(5):
        b.process_block(loud)
    assert b.stats["dropped"] == 0           # 5 <= target+3: do not cut speech to save 10 ms
    for _ in range(3):
        b.process_block(loud)
    assert b.stats["dropped"] >= 1
    assert len(b.q) <= 3 + 3


def test_input_clipping_and_overflow_are_counted():
    b = Bridge(RAW)
    b.process_block(np.full(BLOCK, 0.995))
    b.process_block(np.zeros(BLOCK), overflow=True)
    assert b.stats["in_clips"] == 1 and b.stats["in_overflow"] == 1


def test_end_to_end_latency_includes_the_model_delay():
    class Delayed:
        delay_ms = 11.7

        def __call__(self, x):
            return x

    b = Bridge(RAW)
    b.chain.stages = [Delayed()]
    b.chain.delay_ms = 11.7
    t = 100.0
    for k, blk in enumerate(blocks(tone(440, 0.03, -20))):  # 3 blocks: nothing is dropped
        b.process_block(blk, adc_time=t + k * 0.01)
    b.priming = False
    b.fill_output(BLOCK, dac_time=t + 0.040)   # played 40 ms after the first block arrived
    assert b.e2e_ms[0] == pytest.approx(40 + 11.7, abs=0.01)


def test_hot_swapping_the_chain_keeps_audio_flowing():
    b = Bridge(RAW)
    x = tone(440, 0.5, -20)
    for i, blk in enumerate(blocks(x)):
        if i == 10:
            b.set_chain({"stages": [{"type": "gain", "db": -6}]})
        b.process_block(blk)
    ys = [b.q[i] for i in range(len(b.q))]
    assert all(np.all(np.isfinite(y)) for y in ys)
    assert b.stats["lvl_out"] == pytest.approx(b.stats["lvl_in"] - 6, abs=0.05)


def test_snapshot_reports_processing_time():
    b = Bridge({"stages": [{"type": "comp"}]})
    for blk in blocks(synthetic_speech(0.5)[0]):
        b.process_block(blk)
    s = b.snapshot()
    assert s["blocks"] > 0 and 0 < s["proc_ms_p50"] < 50 and s["proc_ms_p99"] >= s["proc_ms_p50"]
