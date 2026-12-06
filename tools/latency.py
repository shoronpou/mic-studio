"""Measure the extra acoustic-path latency your processing adds, with sound (not with timestamps).

    python tools/latency.py <label> --speaker <name|index> --ref-mic <name|index> --target-mic <name|index> [--n 8]

Plays n short noise bursts from a speaker while recording two microphones at once:
  --ref-mic     a reference microphone that hears the speaker directly (e.g. a laptop's built-in mic)
  --target-mic  the *output* of your chain as an input device (e.g. "CABLE Output" for VB-CABLE)
The speaker sound must also reach the microphone that feeds the chain (headset mic near the speaker).
The lag between the two recordings is found with GCC-PHAT. Run once with the chain off (baseline route)
and once with it on; the difference is the latency the chain adds. Bursts are about -12 dBFS: not during a call.
Result: <data>/analysis/latency_<label>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from micstudio import config  # noqa: E402
from micstudio.devices import find_device  # noqa: E402

RATE = config.RATE


def gcc_phat_lag_ms(ref, tgt, max_back_ms=50, max_fwd_ms=300):
    """Lag of ``tgt`` behind ``ref`` in ms (positive = tgt is later), via phase-transform cross-correlation."""
    n = 1 << int(np.ceil(np.log2(2 * min(len(ref), len(tgt)))))
    L = min(len(ref), len(tgt))
    R, B = np.fft.rfft(ref[:L], n), np.fft.rfft(tgt[:L], n)
    G = B * np.conj(R)
    G /= np.abs(G) + 1e-12
    cc = np.fft.irfft(G, n)
    lags = np.r_[np.arange(-int(max_back_ms * RATE / 1000), 0), np.arange(0, int(max_fwd_ms * RATE / 1000))]
    v = cc[lags % n]
    k = int(np.argmax(v))
    return lags[k] / RATE * 1000, float(v[k] / (np.median(np.abs(v)) + 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--ref-mic", required=True)
    ap.add_argument("--target-mic", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    spk, ref, tgt = find_device(a.speaker, "output"), find_device(a.ref_mic, "input"), find_device(a.target_mic, "input")
    rec, t0 = {"ref": [], "tgt": []}, {}

    def mk(key):
        def cb(indata, frames, ti, status):
            t0.setdefault(key, ti.inputBufferAdcTime)
            rec[key].append(indata[:, 0].copy())
        return cb

    rng = np.random.default_rng(0)
    burst = np.concatenate([rng.standard_normal(int(0.3 * RATE)).astype(np.float32) * 0.25, np.zeros(int(0.4 * RATE), np.float32)])
    play = np.concatenate([np.zeros(int(0.5 * RATE), np.float32), np.tile(burst, a.n)])
    s1 = sd.InputStream(device=ref, samplerate=RATE, channels=1, dtype="float32", callback=mk("ref"))
    s2 = sd.InputStream(device=tgt, samplerate=RATE, channels=1, dtype="float32", callback=mk("tgt"))
    with s1, s2:
        time.sleep(0.3)
        sd.play(play, RATE, device=spk, blocking=True)
        time.sleep(1.0)
    r, b = np.concatenate(rec["ref"]), np.concatenate(rec["tgt"])
    off = int(round((t0["tgt"] - t0["ref"]) * RATE))  # align both recordings to the same ADC clock
    r2, b2 = (r[off:], b) if off >= 0 else (r, b[-off:])
    lag_ms, peak = gcc_phat_lag_ms(r2, b2)
    res = {"label": a.label, "n_bursts": a.n, "delay_ms": lag_ms, "gcc_peak_over_median": peak,
           "ref_peak_db": float(20 * np.log10(np.abs(r).max() + 1e-9)), "tgt_peak_db": float(20 * np.log10(np.abs(b).max() + 1e-9))}
    out = config.data_dir() / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"latency_{a.label}.json").write_text(json.dumps(res, indent=1))
    print(f"latency {a.label}: {lag_ms:.1f} ms  (GCC-PHAT peak/median {peak:.1f}; a value near 1 means no clear peak)")


if __name__ == "__main__":
    main()
