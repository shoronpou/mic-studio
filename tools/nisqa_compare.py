"""Paired comparison of two scored render directories (see tools/nisqa_score.py).

    python tools/nisqa_compare.py <baseline_dir> <candidate_dir> [<candidate_dir> ...]

The same 8 s segment is scored under both chains; we report the mean of the per-segment differences
and a 95 % bootstrap interval (5000 resamples). If the interval contains 0 the verdict is "no difference".
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def segments(d: Path, col="mos_pred") -> pd.Series:
    return pd.read_csv(d / "nisqa_segments.csv").set_index("deg")[col]


def paired(base: pd.Series, cand: pd.Series, seed=0, n_boot=5000):
    d = (cand - base).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d, len(d)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    verdict = "better" if lo > 0 else "worse" if hi < 0 else "no difference"
    return d.mean(), lo, hi, len(d), verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidates", nargs="+", type=Path)
    a = ap.parse_args()
    base = segments(a.baseline)
    for c in a.candidates:
        s = segments(c)
        mean, lo, hi, n, verdict = paired(base, s)
        print(f"{c.name:24s} vs {a.baseline.name}: MOS {s.mean():.3f}  diff {mean:+.3f}  CI95 [{lo:+.3f}, {hi:+.3f}]  n={n}  {verdict}")


if __name__ == "__main__":
    main()
