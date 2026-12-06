"""Build a blind A/B listening page from rendered WAVs.

    python tools/ab_page.py <out_dir> <wav> [<wav> ...] [--start 20] [--seconds 15] [--lufs -20] [--label id=Name ...]

Cuts the same excerpt from every file, matches loudness (default -20 LUFS, so louder never wins by being
louder), shuffles the order and writes index.html plus answer.json (letter -> file). Listen first,
write down your pick, then press "Show answers". Open index.html locally; do not upload voice recordings.
"""
import argparse
import html
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind A/B</title><style>
:root{{--bg:#fff;--fg:#1a1a1a;--mut:#666}}@media (prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#e8e8e8;--mut:#9a9a9a}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,sans-serif;max-width:720px;margin:24px auto;padding:0 16px}}
.r{{display:flex;align-items:center;gap:12px;margin:10px 0}}.r b{{width:1.5em;font-size:20px}}audio{{flex:1;min-width:0}}
.ans{{display:none;color:var(--mut);font-size:14px}}.show .ans{{display:inline}}button{{font:inherit;padding:6px 14px}}p{{color:var(--mut)}}
</style><body><h1>Blind A/B</h1>
<p>The same {seconds:g} seconds, processed differently, loudness matched. The order is random each time.<br>
{question} Then press the button to reveal which is which.</p>
{rows}
<p><button onclick="document.body.classList.toggle('show')">Show / hide answers</button></p></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("wavs", nargs="+", type=Path)
    ap.add_argument("--start", type=float, default=20.0, help="excerpt start in seconds")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--lufs", type=float, default=-20.0)
    ap.add_argument("--label", action="append", default=[], metavar="ID=NAME", help="friendly name shown after reveal (ID = file stem, or <folder>_<stem> when stems repeat)")
    ap.add_argument("--question", default="Pick the one that sounds best to you (write the letter down).")
    ap.add_argument("--seed", type=int, help="fix the shuffle (for tests)")
    a = ap.parse_args()
    if len(a.wavs) > 8:
        sys.exit("at most 8 files per page")
    labels = dict(x.split("=", 1) for x in a.label)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stems = [p.stem for p in a.wavs]
    ident = {p: (p.stem if stems.count(p.stem) == 1 else f"{p.parent.name}_{p.stem}") for p in a.wavs}  # renders/raw/x.wav vs renders/b/x.wav
    items = []
    for p in a.wavs:
        x, sr = sf.read(p)
        x = x if x.ndim == 1 else x[:, 0]
        x = x[int(a.start * sr):int((a.start + a.seconds) * sr)]
        if len(x) < a.seconds * sr * 0.5:
            sys.exit(f"{p}: shorter than the requested excerpt")
        x = x * 10 ** ((a.lufs - pyln.Meter(sr).integrated_loudness(x)) / 20)
        x = x / max(1.0, np.max(np.abs(x)) / 0.89)  # keep peaks below ~-1 dBFS after matching
        fn = f"{ident[p]}.wav"
        sf.write(a.out_dir / fn, x.astype(np.float32), sr, subtype="PCM_24")
        items.append((ident[p], fn))
    random.Random(a.seed).shuffle(items)
    letters = "ABCDEFGH"
    rows = "".join(f'<div class="r"><b>{letters[i]}</b><audio controls preload="auto" src="{html.escape(fn)}"></audio>'
                   f'<span class="ans">{html.escape(labels.get(stem, stem))}</span></div>' for i, (stem, fn) in enumerate(items))
    (a.out_dir / "index.html").write_text(PAGE.format(seconds=a.seconds, question=html.escape(a.question), rows=rows), encoding="utf-8")
    (a.out_dir / "answer.json").write_text(json.dumps({letters[i]: stem for i, (stem, _) in enumerate(items)}, indent=1))
    print(a.out_dir / "index.html")


if __name__ == "__main__":
    main()
