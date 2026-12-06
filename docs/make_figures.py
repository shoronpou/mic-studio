"""Regenerate docs/chain.svg and docs/ab-results.png (needs matplotlib: pip install matplotlib).

    python docs/make_figures.py

Every number in the bar chart is copied from the measurement log summarised in docs/DESIGN.md
(paired NISQA MOS differences, 95 % bootstrap intervals). Nothing here is computed from audio.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (label, difference, ci_low, ci_high): each row is compared with the baseline named in its label
ROWS = [
    ("DPDFNet-2 chain `game`  vs  raw mic", +0.466, +0.36, +0.59),
    ("offline ClearVoice SE+SR  vs  raw mic", -0.50, -0.67, -0.33),
    ("`chat_vt100` (EQ toward streamer spectrum)  vs  `game`", -0.069, -0.117, -0.023),
    ("`chat_thick` (+3 dB at 200 Hz)  vs  `chat_vt100`", +0.073, +0.046, +0.104),
    ("`game_rich` (+saturation, parallel comp)  vs  `chat_thick`", -0.11, -0.14, -0.09),
    ("NVIDIA Studio Voice (Default)  vs  `chat_thick`", +0.05, -0.01, +0.12),
    ("NVIDIA noise removal + same EQ, no DPDFNet  vs  `chat_thick`", -0.61, -0.73, -0.50),
    ("NVIDIA Studio Voice (Full) + harmonics  vs  `chat_thick`", -0.18, -0.24, -0.11),
]


def chain_svg() -> str:
    boxes = [
        ("Microphone", "WASAPI shared", "48 kHz, 10 ms blocks"),
        ("Personal EQ", "RBJ biquads", "high-pass 75 Hz + fit"),
        ("DPDFNet-2", "ONNX, CPU, 1 thread", "AI denoise, 11.7 ms"),
        ("De-esser", "4 - 9.5 kHz band", "3:1 above -36 dB"),
        ("Compressor", "3:1 above -32 dB", "8 ms / 120 ms"),
        ("Gain + limiter", "about -20 LUFS", "ceiling -2.5 dBFS"),
        ("Virtual cable", "e.g. VB-CABLE", "output device"),
        ("Voice chat", "Discord, Zoom,", "OBS, games"),
    ]
    bw, bh, gap, x0, y0 = 118, 74, 22, 24, 64
    width = x0 * 2 + len(boxes) * bw + (len(boxes) - 1) * gap
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 232" width="{width}" height="232" '
           'font-family="system-ui, Segoe UI, Helvetica, Arial, sans-serif">',
           '<title>mic-studio signal chain</title>',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0 0 L10 5 L0 10 z" fill="#5b6472"/></marker></defs>',
           f'<rect width="{width}" height="232" rx="10" fill="#f7f8fa"/>',
           f'<text x="{x0}" y="36" font-size="17" font-weight="600" fill="#1b2330">Cheap headset mic in, studio-style voice out: one 10 ms block at a time</text>']
    for i, (t, l1, l2) in enumerate(boxes):
        x = x0 + i * (bw + gap)
        fill = "#e8f0fe" if t == "DPDFNet-2" else "#ffffff"
        stroke = "#2f6fdb" if t == "DPDFNet-2" else "#9aa3b2"
        out.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        out.append(f'<text x="{x + bw / 2}" y="{y0 + 26}" font-size="14" font-weight="600" text-anchor="middle" fill="#1b2330">{t}</text>')
        out.append(f'<text x="{x + bw / 2}" y="{y0 + 46}" font-size="11" text-anchor="middle" fill="#4a5361">{l1}</text>')
        out.append(f'<text x="{x + bw / 2}" y="{y0 + 61}" font-size="11" text-anchor="middle" fill="#4a5361">{l2}</text>')
        if i:
            out.append(f'<line x1="{x - gap + 2}" y1="{y0 + bh / 2}" x2="{x - 2}" y2="{y0 + bh / 2}" stroke="#5b6472" '
                       'stroke-width="1.6" marker-end="url(#a)"/>')
    x_end = x0 + 7 * (bw + gap) - gap
    # bracket over the processing stages (boxes 2..6)
    xb0, xb1 = x0 + 1 * (bw + gap), x0 + 5 * (bw + gap) + bw
    out.append(f'<path d="M{xb0} {y0 + bh + 18} v8 H{xb1} v-8" fill="none" stroke="#2f6fdb" stroke-width="1.5"/>')
    out.append(f'<text x="{(xb0 + xb1) / 2}" y="{y0 + bh + 46}" font-size="12.5" text-anchor="middle" fill="#1b2330">'
               'dsp.py + models.py: the same code runs live and offline  |  about 3 ms median per 10 ms block (one core)</text>')
    out.append(f'<text x="{x0}" y="{y0 + bh + 82}" font-size="12.5" fill="#4a5361">Chains are JSON files. Shipped variants: '
               '<tspan font-weight="600">chat_vt100</tspan>, <tspan font-weight="600">chat_thick</tspan> (+3 dB body at 200 Hz), '
               '<tspan font-weight="600">game_rich</tspan> (+saturation, parallel compression).</text>')
    del x_end
    out.append('</svg>')
    return "\n".join(out) + "\n"


def results_png(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = ROWS[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=150)
    ys = range(len(rows))
    for y, (label, d, lo, hi) in zip(ys, rows):
        sig = lo > 0 or hi < 0
        color = ("#2f9e5b" if d > 0 else "#d1495b") if sig else "#8a93a2"
        ax.barh(y, d, color=color, height=0.58, zorder=2)
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], color="#1b2330", capsize=3, lw=1.2, zorder=3)
        ax.text(0.80 if d <= 0.7 else 0, y, f"{d:+.2f}", va="center", ha="left", fontsize=9, color="#1b2330")
    ax.axvline(0, color="#1b2330", lw=1)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0].replace("`", "") for r in rows], fontsize=9)
    ax.set_xlim(-0.85, 1.0)
    ax.set_xlabel("NISQA MOS difference, same 8 s segments (bars: mean, whiskers: 95 % bootstrap interval)", fontsize=9)
    fig.suptitle("Objective A/B: what each change did to predicted speech quality (one voice, one headset)",
                 fontsize=11, x=0.012, ha="left")
    ax.grid(axis="x", color="#e3e6eb", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.012, "green/red: interval excludes 0; grey: no detectable difference. Each row is relative to the baseline named in its label.",
             fontsize=8, color="#4a5361")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path)


if __name__ == "__main__":
    (HERE / "chain.svg").write_text(chain_svg(), encoding="utf-8")
    results_png(HERE / "ab-results.png")
    print("wrote", HERE / "chain.svg", HERE / "ab-results.png")
