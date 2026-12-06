"""Paths and environment. Nothing in this repo points outside of it by default.

Data root (downloaded models, your own recordings, renders, logs):
    $MIC_STUDIO_DATA, or ``./data`` inside the repository (git-ignored).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAINS_DIR = REPO_ROOT / "chains"
RATE = 48000          # everything runs at 48 kHz
BLOCK = 480           # 10 ms, one DPDFNet hop


def data_dir() -> Path:
    """Directory for models and user data. Created on demand by the callers that write."""
    env = os.environ.get("MIC_STUDIO_DATA")
    return Path(env).expanduser().resolve() if env else REPO_ROOT / "data"


def models_dir() -> Path:
    return data_dir() / "models"


def dpdfnet_dir() -> Path:
    return models_dir() / "dpdfnet"


def nisqa_dir() -> Path:
    """NISQA checkout (code + weights). Override with $NISQA_DIR."""
    env = os.environ.get("NISQA_DIR")
    return Path(env).expanduser().resolve() if env else models_dir() / "NISQA"


def resolve_chain(name_or_path: str) -> Path:
    """A chain is a JSON file. Accepts a path, or a name looked up in <data>/chains then ./chains."""
    p = Path(name_or_path)
    if p.suffix == ".json" and p.exists():
        return p
    for base in (data_dir() / "chains", CHAINS_DIR):
        cand = base / f"{name_or_path}.json"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"chain not found: {name_or_path!r} (looked in {data_dir() / 'chains'} and {CHAINS_DIR})")


def load_chain(name_or_path: str) -> dict:
    """Load a chain config: {"stages": [...]}. The name ``raw`` is the empty chain (pass-through)."""
    if name_or_path == "raw":
        return {"stages": []}
    with open(resolve_chain(name_or_path), encoding="utf-8") as fh:
        return json.load(fh)


def list_chains() -> list[str]:
    names = {p.stem for p in CHAINS_DIR.glob("*.json")}
    user = data_dir() / "chains"
    if user.is_dir():
        names |= {p.stem for p in user.glob("*.json")}
    return sorted(names | {"raw"})
