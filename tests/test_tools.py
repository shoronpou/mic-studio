"""The evaluation helpers, on synthetic data (no NISQA, no audio devices)."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from conftest import RATE

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_bootstrap_detects_a_real_improvement_and_a_non_difference():
    cmp_ = load_tool("nisqa_compare")
    rng = np.random.default_rng(0)
    base = pd.Series(4.0 + rng.normal(0, 0.2, 26), index=[f"s{i}" for i in range(26)])
    better = base + 0.3 + rng.normal(0, 0.05, 26)
    same = base + rng.normal(0, 0.05, 26)
    assert cmp_.paired(base, better)[4] == "better"
    assert cmp_.paired(base, same)[4] == "no difference"
    assert cmp_.paired(base, base - 0.3)[4] == "worse"


def test_gcc_phat_recovers_a_known_delay():
    lat = load_tool("latency")
    rng = np.random.default_rng(3)
    ref = rng.standard_normal(RATE * 3)
    delay = int(0.0425 * RATE)  # 42.5 ms
    tgt = np.concatenate([np.zeros(delay), ref])[:len(ref)] * 0.1 + rng.standard_normal(len(ref)) * 0.01
    ms, peak = lat.gcc_phat_lag_ms(ref, tgt)
    assert ms == pytest.approx(42.5, abs=0.1) and peak > 10


def test_ab_page_is_blind_loudness_matched_and_has_an_answer_key(tmp_path):
    ab = tmp_path / "ab"
    wavs = []
    for i, level in enumerate([-30, -12]):
        p = tmp_path / f"chain{i}.wav"
        t = np.arange(RATE * 8) / RATE
        sf.write(p, (10 ** (level / 20) * np.sin(2 * np.pi * (200 + 50 * i) * t)).astype(np.float32), RATE)
        wavs.append(str(p))
    subprocess.run([sys.executable, str(TOOLS / "ab_page.py"), str(ab), *wavs, "--start", "0", "--seconds", "6", "--seed", "1"],
                   check=True, capture_output=True)
    html = (ab / "index.html").read_text(encoding="utf-8")
    assert "chain0" in html and "chain1" in html          # present only in the hidden answer spans...
    assert html.count('class="ans"') == 2
    key = json.loads((ab / "answer.json").read_text())
    assert sorted(key) == ["A", "B"] and sorted(key.values()) == ["chain0", "chain1"]
    import pyloudnorm as pyln
    levels = [pyln.Meter(RATE).integrated_loudness(sf.read(ab / f"chain{i}.wav")[0]) for i in range(2)]
    assert levels[0] == pytest.approx(levels[1], abs=0.2)


def _have_libopus():
    if not shutil.which("ffmpeg"):
        return False
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return "libopus" in r.stdout


@pytest.mark.skipif(not _have_libopus(), reason="ffmpeg with libopus not available")
def test_opus_roundtrip_keeps_length_and_a_voiced_tone():
    opus = load_tool("opus_sim")
    t = np.arange(RATE * 2) / RATE
    x = 0.3 * np.sin(2 * np.pi * 300 * t)
    y = opus.opus_roundtrip(x, RATE, 64)
    assert len(y) == len(x)
    spec = np.abs(np.fft.rfft(y[RATE // 2:]))
    assert abs(np.fft.rfftfreq(len(y[RATE // 2:]), 1 / RATE)[np.argmax(spec)] - 300) < 5


def test_ab_page_keeps_same_named_files_from_different_folders_apart(tmp_path):
    wavs = []
    for d, f0 in (("raw", 200), ("chat_thick", 300)):
        (tmp_path / d).mkdir()
        t = np.arange(RATE * 4) / RATE
        sf.write(tmp_path / d / "talk.wav", (0.1 * np.sin(2 * np.pi * f0 * t)).astype(np.float32), RATE)
        wavs.append(str(tmp_path / d / "talk.wav"))
    subprocess.run([sys.executable, str(TOOLS / "ab_page.py"), str(tmp_path / "ab"), *wavs, "--start", "0", "--seconds", "3"],
                   check=True, capture_output=True)
    key = json.loads((tmp_path / "ab" / "answer.json").read_text())
    assert sorted(key.values()) == ["chat_thick_talk", "raw_talk"]
    assert (tmp_path / "ab" / "raw_talk.wav").exists() and (tmp_path / "ab" / "chat_thick_talk.wav").exists()
