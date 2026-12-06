"""Score rendered WAVs with NISQA (full-band weights) in 8 s segments.

    python tools/nisqa_score.py <render_dir> [<render_dir> ...] [--python /path/to/eval/python]

Every ``*.wav`` in a render dir is cut into non-overlapping 8 s segments, silent segments are dropped
and each segment is normalised to -26 LUFS first, so loudness differences between chains do not move
the score. Per-segment scores go to <render_dir>/nisqa_segments.csv (used for paired comparison by
tools/nisqa_compare.py) and means to <render_dir>/nisqa.json.

NISQA needs torch + pandas (requirements-eval.txt) and its checkout/weights (CC BY-NC-SA 4.0):
    python -m micstudio models download nisqa --accept-nisqa-license
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from micstudio import config  # noqa: E402

SEG_SECONDS = 8
LUFS = -26.0
COLS = ["mos_pred", "noi_pred", "dis_pred", "col_pred", "loud_pred"]


def make_segments(render_dir: Path, tmp: Path) -> set:
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.wav"):  # segments of a previous run must not be scored again
        old.unlink()
    made = set()
    for p in sorted(render_dir.glob("*.wav")):
        x, sr = sf.read(p)
        if x.ndim > 1:
            x = x[:, 0]
        seg = SEG_SECONDS * sr
        for k in range(0, len(x) - seg + 1, seg):
            y = x[k:k + seg]
            if np.sqrt(np.mean(y ** 2)) < 1e-4:
                continue
            loud = pyln.Meter(sr).integrated_loudness(y)
            if not np.isfinite(loud):
                continue
            y = y * 10 ** ((LUFS - loud) / 20)
            name = f"{p.stem}_{k // seg:02d}.wav"
            made.add(name)
            sf.write(tmp / name, y.astype(np.float32), sr)
    return made


def score(render_dir: Path, py: str, nisqa: Path) -> dict:
    tmp = render_dir / "nisqa_seg"
    made = make_segments(render_dir, tmp)
    if not made:
        raise SystemExit(f"{render_dir}: no non-silent 8 s segments (need >= 8 s of signal per file)")
    subprocess.run([py, str(nisqa / "run_predict.py"), "--mode", "predict_dir", "--pretrained_model",
                    str(nisqa / "weights" / "nisqa.tar"), "--data_dir", str(tmp), "--num_workers", "0",
                    "--bs", "8", "--output_dir", str(tmp)], cwd=nisqa, check=True, capture_output=True)
    df = pd.read_csv(tmp / "NISQA_results.csv")
    df = df[df["deg"].isin(made)].sort_values("deg")
    df.to_csv(render_dir / "nisqa_segments.csv", index=False)
    res = {c: round(float(df[c].mean()), 3) for c in COLS}
    res["n_segments"] = len(df)
    (render_dir / "nisqa.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("render_dirs", nargs="+", type=Path)
    ap.add_argument("--python", default=sys.executable, help="interpreter that has torch and pandas (default: this one)")
    ap.add_argument("--nisqa-dir", type=Path, default=config.nisqa_dir())
    a = ap.parse_args()
    for d in a.render_dirs:
        r = score(d, a.python, a.nisqa_dir)
        print(f"nisqa {d.name}: MOS={r['mos_pred']} NOI={r['noi_pred']} DIS={r['dis_pred']} "
              f"COL={r['col_pred']} LOUD={r['loud_pred']} n={r['n_segments']}")


if __name__ == "__main__":
    main()
