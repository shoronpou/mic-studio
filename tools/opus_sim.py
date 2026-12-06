"""Round-trip rendered WAVs through the Opus codec to hear / measure what a voice-chat service does to them.

    python tools/opus_sim.py <render_dir> [--kbps 64] [--application voip|audio]

Needs ffmpeg with libopus on PATH. Writes <render_dir>_op<kbps>/. Mono, 48 kHz, 20 ms frames.
Jitter buffering and packet loss are not simulated: this only shows how the codec changes the timbre.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def opus_roundtrip(x, sr, kbps, application="voip"):
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (Path(td) / n for n in ("in.wav", "mid.opus", "out.wav"))
        sf.write(a, x.astype(np.float32), sr, subtype="FLOAT")
        ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(ff + ["-i", str(a), "-c:a", "libopus", "-b:a", f"{kbps}k", "-ac", "1", "-ar", "48000",
                             "-application", application, "-frame_duration", "20", str(b)], check=True)
        subprocess.run(ff + ["-i", str(b), "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", str(c)], check=True)
        y, _ = sf.read(c, dtype="float64")
    return y[:len(x)] if len(y) >= len(x) else np.concatenate([y, np.zeros(len(x) - len(y))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("render_dir", type=Path)
    ap.add_argument("--kbps", type=int, default=64)
    ap.add_argument("--application", default="voip", choices=["voip", "audio"])
    a = ap.parse_args()
    out = a.render_dir.with_name(f"{a.render_dir.name}_op{a.kbps}")
    out.mkdir(exist_ok=True)
    wavs = sorted(a.render_dir.glob("*.wav"))
    if not wavs:
        sys.exit(f"no WAV files in {a.render_dir}")
    for p in wavs:
        x, sr = sf.read(p, dtype="float64")
        x = x if x.ndim == 1 else x[:, 0]
        sf.write(out / p.name, opus_roundtrip(x, sr, a.kbps, a.application).astype(np.float32), sr, subtype="FLOAT")
    print(out)


if __name__ == "__main__":
    main()
