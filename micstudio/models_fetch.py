"""Download third-party weights into the data directory. Nothing here is ever committed (see .gitignore).

DPDFNet   Apache-2.0 (code and weights)           https://github.com/ceva-ip/DPDFNet
NISQA     code MIT, weights CC BY-NC-SA 4.0       https://github.com/gabrielmittag/NISQA   (evaluation only, non-commercial)
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from . import config

DPDF_MODEL = "dpdfnet2_48khz_hr"
NISQA_ZIP = "https://github.com/gabrielmittag/NISQA/archive/refs/heads/master.zip"
NISQA_NOTICE = (
    "The NISQA model weights (weights/nisqa.tar) are licensed CC BY-NC-SA 4.0: non-commercial use only, "
    "attribution required, derivatives must be shared alike. Re-run with --accept-nisqa-license to confirm.")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def download_dpdfnet() -> int:
    config.dpdfnet_dir().mkdir(parents=True, exist_ok=True)
    os.environ["DPDFNET_MODEL_DIR"] = str(config.dpdfnet_dir())  # download target (default would be a per-user cache)
    import dpdfnet
    dpdfnet.download(DPDF_MODEL, quiet=False)
    path = config.dpdfnet_dir() / f"{DPDF_MODEL}.onnx"
    print(f"DPDFNet {DPDF_MODEL}: {path}  sha256={_sha256(path)}")
    return 0


def download_nisqa(accept: bool) -> int:
    if not accept:
        print(NISQA_NOTICE)
        return 2
    dest = config.nisqa_dir()
    if (dest / "weights" / "nisqa.tar").exists():
        print(f"NISQA already present: {dest}")
        return 0
    print(f"downloading {NISQA_ZIP}")
    with urllib.request.urlopen(NISQA_ZIP, timeout=120) as r:  # noqa: S310 - fixed https URL
        data = r.read()
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(td)  # zipfile strips absolute paths and ".." components
        root = next(Path(td).iterdir())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, dest)
    print(f"NISQA: {dest}  weights sha256={_sha256(dest / 'weights' / 'nisqa.tar')}")
    print("NISQA also needs torch and pandas: pip install -r requirements-eval.txt")
    return 0


def download(which: str, accept_nisqa_license: bool = False) -> int:
    rc = 0
    if which in ("dpdfnet", "all"):
        rc |= download_dpdfnet()
    if which in ("nisqa", "all"):
        rc |= download_nisqa(accept_nisqa_license)
    return rc


def check() -> int:
    """Print what is present. Exit code 0 when the live chain's model is available."""
    d = config.dpdfnet_dir() / f"{DPDF_MODEL}.onnx"
    n = config.nisqa_dir() / "weights" / "nisqa.tar"
    print(f"data dir : {config.data_dir()}")
    print(f"DPDFNet  : {'present' if d.exists() else 'MISSING'}  {d}")
    print(f"NISQA    : {'present' if n.exists() else 'missing (optional, evaluation only)'}  {n}")
    return 0 if d.exists() else 1
