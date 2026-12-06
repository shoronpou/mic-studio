"""Real-time engine: microphone -> chain -> output device (e.g. a virtual cable).

``Bridge`` holds the audio logic (chain, queue, clock-drift handling, statistics) with no
dependency on PortAudio, so it is unit-testable with synthetic blocks. ``run_live`` wires it to
two PortAudio streams (WASAPI shared mode, 48 kHz, 10 ms blocks).
"""
from __future__ import annotations

import collections
import json
import os
import sys
import threading
import time

import numpy as np

from . import config, dsp
from .config import BLOCK, RATE


class Bridge:
    """Block pipeline between an input callback and an output callback.

    Processing runs in the *input* callback; the output callback only hands the result over.
    A small queue of ``target_q`` blocks absorbs scheduling jitter. Because the microphone and the
    output device run on different clocks, the queue slowly grows; extra blocks are dropped
    (preferably during silence, so the drop is inaudible) to bring the latency back.

    target_q: 3 blocks (30 ms). 2 blocks gave ~4 audible gaps per minute while a game and a chat
    client were loading the CPU (p99 block time 10-16 ms); 3 removed most of them.
    """

    def __init__(self, cfg, target_q: int = 3):
        self.chain = dsp.Chain(cfg)
        self.target_q = target_q
        self.lock = threading.Lock()
        self.q: collections.deque = collections.deque()   # processed blocks (float32)
        self.qt: collections.deque = collections.deque()  # ADC time of each queued block
        self.buf = np.zeros(0, np.float32)
        self.priming = True
        self.proc_ms: collections.deque = collections.deque(maxlen=500)
        self.e2e_ms: collections.deque = collections.deque(maxlen=500)
        self.stats = {"blocks": 0, "in_overflow": 0, "out_underflow": 0, "dropped": 0, "in_clips": 0,
                      "lvl_in": -120.0, "lvl_out": -120.0}

    def set_chain(self, cfg) -> None:
        """Swap the processing chain between blocks (state of the new chain starts from zero)."""
        new = dsp.Chain(cfg)
        with self.lock:
            self.chain = new

    def process_block(self, x, adc_time=None, overflow=False) -> None:
        """Input side: run one block through the chain and queue the result."""
        st = self.stats
        if overflow:
            st["in_overflow"] += 1
        x = np.asarray(x, np.float64)
        if np.abs(x).max() >= 0.989:  # within 0.1 dB of full scale at the input: the mic stage is clipping
            st["in_clips"] += 1
        t0 = time.perf_counter()
        with self.lock:
            y = self.chain(x)
        self.proc_ms.append((time.perf_counter() - t0) * 1000)
        st["blocks"] += 1
        st["lvl_in"] = float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
        st["lvl_out"] = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))
        self.q.append(y.astype(np.float32))
        self.qt.append(adc_time)
        # Clock drift: drop one block when the queue is too long, preferably a quiet one.
        if len(self.q) > self.target_q + 1 and (st["lvl_out"] < -50 or len(self.q) > self.target_q + 3):
            self.q.popleft()
            self.qt.popleft()
            st["dropped"] += 1

    def fill_output(self, frames: int, dac_time=None) -> np.ndarray:
        """Output side: return exactly ``frames`` mono samples."""
        if self.priming:  # wait until target_q blocks are queued, so a stall costs one gap, not many
            if len(self.q) < self.target_q:
                return np.zeros(frames, np.float32)
            self.priming = False
        while len(self.buf) < frames and self.q:
            a = self.qt.popleft()
            if a is not None and dac_time is not None and dac_time > 0:
                # when this block's first sample plays - when it entered the mic + the model's own delay
                self.e2e_ms.append((dac_time + len(self.buf) / RATE - a) * 1000 + self.chain.delay_ms)
            self.buf = np.concatenate([self.buf, self.q.popleft()])
        if len(self.buf) >= frames:
            y, self.buf = self.buf[:frames], self.buf[frames:]
        else:
            self.stats["out_underflow"] += 1
            y = np.concatenate([self.buf, np.zeros(frames - len(self.buf), np.float32)])
            self.buf = np.zeros(0, np.float32)
            self.priming = True
        return y

    def snapshot(self) -> dict:
        pm = np.array(self.proc_ms) if self.proc_ms else np.zeros(1)
        e2e = np.array(self.e2e_ms) if self.e2e_ms else None
        return dict(self.stats, queue=len(self.q),
                    proc_ms_p50=float(np.percentile(pm, 50)), proc_ms_p99=float(np.percentile(pm, 99)),
                    proc_ms_max=float(pm.max()),
                    e2e_ms_p50=float(np.percentile(e2e, 50)) if e2e is not None else None,
                    e2e_ms_p95=float(np.percentile(e2e, 95)) if e2e is not None else None,
                    model_delay_ms=self.chain.delay_ms)


def _write_status(path, snap) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(snap, time=time.time()), fh)
    for _ in range(5):  # a reader holding the file open makes the replace fail on Windows; retry
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)


def run_live(chain: str, input_dev, output_dev, *, target_q: int = 3, seconds: float | None = None,
             status_file: str | None = None, quiet: bool = False, watch: bool = True) -> dict:
    """Open both devices and run until Ctrl+C (or ``seconds``). Returns the final statistics.

    chain: chain name or path. With ``watch`` the file is re-read when it changes on disk.
    """
    import sounddevice as sd
    from .devices import find_device

    path = config.resolve_chain(chain) if chain != "raw" else None
    mtime = os.path.getmtime(path) if path else 0
    bridge = Bridge(config.load_chain(chain), target_q)
    di, do = find_device(input_dev, "input"), find_device(output_dev, "output")
    din, dout = sd.query_devices(di), sd.query_devices(do)

    def cb_in(indata, frames, t, status):
        bridge.process_block(indata[:, 0], getattr(t, "inputBufferAdcTime", None), bool(status.input_overflow))

    def cb_out(outdata, frames, t, status):
        y = bridge.fill_output(frames, getattr(t, "outputBufferDacTime", None))
        outdata[:] = y[:, None]  # same signal on every output channel

    ins = sd.InputStream(device=di, samplerate=RATE, blocksize=BLOCK, channels=1, dtype="float32",
                         latency="low", callback=cb_in)
    outs = sd.OutputStream(device=do, samplerate=RATE, blocksize=BLOCK, channels=min(2, dout["max_output_channels"]),
                           dtype="float32", latency="low", callback=cb_out)
    if not quiet:
        print(f"in : [{di}] {din['name']}\nout: [{do}] {dout['name']}\nchain: {chain}  (Ctrl+C to stop)", file=sys.stderr)
    start, last = time.time(), 0.0
    with ins, outs:
        try:
            while seconds is None or time.time() - start < seconds:
                time.sleep(0.25)
                if watch and path and os.path.getmtime(path) != mtime:
                    mtime = os.path.getmtime(path)
                    try:
                        bridge.set_chain(config.load_chain(chain))
                        if not quiet:
                            print("chain reloaded", file=sys.stderr)
                    except Exception as e:  # keep the old chain if the new file is broken
                        print(f"chain reload failed, keeping the old one: {e!r}", file=sys.stderr)
                if time.time() - last >= 1.0:
                    last = time.time()
                    snap = bridge.snapshot()
                    if status_file:
                        _write_status(status_file, snap)
                    if not quiet:
                        e2e = snap["e2e_ms_p50"]
                        print(f"\rblocks={snap['blocks']} in {snap['lvl_in']:6.1f} dB out {snap['lvl_out']:6.1f} dB "
                              f"proc p50/p99 {snap['proc_ms_p50']:.1f}/{snap['proc_ms_p99']:.1f} ms "
                              f"e2e p50 {('%.0f' % e2e) if e2e else '-'} ms "
                              f"underflow={snap['out_underflow']} dropped={snap['dropped']} clips={snap['in_clips']}   ",
                              end="", file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            pass
    if not quiet:
        print(file=sys.stderr)
    return bridge.snapshot()
