from pathlib import Path
import json

import numpy as np
import pytest
import soundfile as sf

from conftest import RATE, synthetic_speech
from micstudio import cli, config, dsp


def test_data_dir_defaults_inside_the_repo(monkeypatch):
    monkeypatch.delenv("MIC_STUDIO_DATA", raising=False)
    assert config.data_dir() == config.REPO_ROOT / "data"


def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MIC_STUDIO_DATA", str(tmp_path))
    assert config.data_dir() == tmp_path.resolve()
    assert config.dpdfnet_dir() == tmp_path.resolve() / "models" / "dpdfnet"


def test_user_chains_in_the_data_dir_are_found_and_listed(monkeypatch, tmp_path):
    (tmp_path / "chains").mkdir()
    (tmp_path / "chains" / "mine.json").write_text(json.dumps({"stages": []}))
    monkeypatch.setenv("MIC_STUDIO_DATA", str(tmp_path))
    assert "mine" in config.list_chains()
    assert config.load_chain("mine") == {"stages": []}


def test_unknown_chain_has_a_clear_error():
    with pytest.raises(FileNotFoundError, match="chain not found"):
        config.load_chain("does-not-exist")


@pytest.mark.parametrize("name", [n for n in config.list_chains()])
def test_every_shipped_chain_is_valid(name):
    cfg = config.load_chain(name)
    for s in cfg["stages"]:
        assert s["type"] in dsp.STAGE_TYPES
    # build everything except the neural stage (needs weights; covered in test_models.py)
    dsp.build({"stages": [s for s in cfg["stages"] if s["type"] != "model"]})


def test_chain_files_carry_no_personal_notes():
    for p in config.CHAINS_DIR.glob("*.json"):
        text = p.read_text(encoding="utf-8")
        assert text.isascii(), p


def test_cli_chains(capsys):
    cli.main(["chains"])
    out = capsys.readouterr().out.split()
    assert set(out) == {"raw", "starter"}


def test_cli_render_and_calibrate_roundtrip(tmp_path, capsys):
    noisy, _ = synthetic_speech(12.0)
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(src, noisy.astype(np.float32), RATE, subtype="FLOAT")
    cli.main(["render", str(src), str(dst), "--chain", str(Path(__file__).parent / "fixtures" / "no_model.json")])
    y, sr = sf.read(dst)
    assert sr == RATE and len(y) == len(noisy) and np.all(np.isfinite(y))
    assert "rtf=" in capsys.readouterr().out
    cli.main(["calibrate", str(src), "--chain", str(Path(__file__).parent / "fixtures" / "no_model.json"), "--target-lufs", "-20"])
    assert "Add " in capsys.readouterr().out


def test_render_resamples_other_rates(tmp_path):
    from micstudio.render import read_mono48k
    x = np.sin(2 * np.pi * 440 * np.arange(44100) / 44100).astype(np.float32)
    sf.write(tmp_path / "a.wav", x, 44100)
    y = read_mono48k(tmp_path / "a.wav")
    assert abs(len(y) - 48000) <= 1
