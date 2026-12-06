# mic-studio

> Real-time voice processing that makes a cheap headset microphone sound closer to a studio chain: AI denoising, personal EQ, de-esser and compressor on 10 ms blocks, sent to a virtual cable for Discord, Zoom or OBS.

[日本語](README.ja.md)

![Signal chain: microphone, EQ, DPDFNet-2 denoiser, de-esser, compressor, gain and limiter, virtual cable, voice chat app](docs/chain.svg)

## What it is, and why

Gaming-headset microphones pick up a boxy 400-630 Hz resonance, nothing above 10 kHz, fan and room
noise, and a level that swings with distance. `mic-studio` takes the headset microphone, runs it
through a small chain in real time, and writes the result to a virtual audio cable that any chat or
recording app can use as its microphone.

- **Light enough to run next to a game.** 33 % of one CPU core (1.5 % of a 22-thread laptop), no GPU, 201 MB.
- **One code path.** The live engine and the offline renderer run the same Python stages, so a render of a recording is what the live chain would have produced.
- **Chosen by measurement, then by ear.** Candidates were scored with NISQA and DNSMOS on paired segments with bootstrap intervals, and the close calls went to a blind listening test. The failed ideas are documented too ([docs/DESIGN.md](docs/DESIGN.md)).
- **Chains are plain JSON.** Reorder stages, swap the denoiser, or write your own EQ without touching code.

## Results

Measured on one speaker and one headset (Razer Barracuda X Chroma). The experiments used EQ fitted to
the author's voice (`game`, `chat_vt100`, `chat_thick`, `game_rich`); those personal chains are not
shipped. The repository ships one neutral chain, `starter`, for you to fit your own EQ on. Each quality row is a paired
difference in NISQA MOS over the same 26 eight-second segments, against the baseline named in the row,
with a 95 % bootstrap interval.

| Comparison | NISQA MOS difference |
|---|---|
| `game` chain (DPDFNet-2) vs raw microphone | **+0.466** [+0.36, +0.59] (4.299 to 4.765) |
| Offline ClearVoice (SE + super-resolution) vs raw microphone | -0.50 [-0.67, -0.33] |
| `chat_thick` vs `chat_vt100` | +0.073 [+0.046, +0.104] |
| `game_rich` vs `chat_thick` | -0.11 [-0.14, -0.09] |
| NVIDIA Studio Voice (Default) vs `chat_thick` | +0.05 [-0.01, +0.12] (no difference) |

| Cost / check | Value |
|---|---|
| DNSMOS P.835 OVRL, raw vs `game` | 3.32 vs 3.34 (not worse) |
| Gap between speech and pauses, raw vs `game` | 38 dB vs 51 dB |
| Silent room after processing | -124 dBFS |
| Time per 10 ms block | median 2.8 ms, p99 5-6 ms |
| CPU / memory | 33 % of one core (1.5 % of the machine) / 201 MB |
| Latency, microphone callback to output, from PortAudio timestamps | 2-block buffer: median 30-35 ms, p95 34-37 ms. Shipped 3-block buffer under game + chat load: p50 31.4 ms, p95 41.5 ms. **Lower bounds**: acoustic latency was not measured; expect roughly 30-85 ms |

The cost rows come from the original live run and were not re-measured for this snapshot.

![Paired NISQA differences with 95 % intervals](docs/ab-results.png)

These are one author's measurements on one voice; the recordings are not published. Full tables,
the method, the stopping rule and everything that did not work are in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start (Windows 10/11)

You need Python 3.11 or newer and a virtual audio cable such as
[VB-CABLE](https://vb-audio.com/Cable/) (a separate donationware driver, not included).

```powershell
git clone https://github.com/shoronpou/mic-studio.git
cd mic-studio
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m micstudio models download      # DPDFNet-2 weights (Apache-2.0) into ./data/models
python -m micstudio devices              # find your microphone and "CABLE Input"
python -m micstudio live --input "Razer Barracuda X" --output "CABLE Input" --chain starter
```

Then pick **CABLE Output** as the microphone in Discord / Zoom / OBS and turn the app's own noise
suppression, echo cancellation and automatic gain off. Press Ctrl+C to stop; if you stop it, the
cable goes silent, so switch the app back to your headset microphone.

`--input` and `--output` accept a device index or part of the name (case-insensitive; WASAPI devices
are preferred). The Razer headset is only the tested example.

Try it without touching any audio device:

```powershell
python -m micstudio render noisy.wav clean.wav --chain starter
python -m micstudio calibrate noisy.wav --chain starter     # suggests the output gain for -20 LUFS
python -m pytest                                            # synthetic signals only
```

On the first start the model takes about a second to initialise and may cause one short gap.

## How it works

```text
mic (WASAPI shared, 48 kHz, 10 ms) -> EQ -> DPDFNet-2 (ONNX, CPU) -> de-esser -> compressor
    -> gain -> limiter -> 3-block queue -> output device (virtual cable)
```

- `micstudio/dsp.py`: the stages (RBJ biquad EQ, split-band de-esser, soft-knee compressor, look-ahead-free limiter, expander, saturator, parallel compressor, exciter). All are causal and carry state across blocks.
- `micstudio/models.py`: the streaming DPDFNet-2 wrapper. It never downloads silently; missing weights raise an error that says how to fetch them.
- `micstudio/live.py`: `Bridge`, the PortAudio-free queue and clock-drift logic (unit-tested), and `run_live`, which opens the two devices.
- `micstudio/render.py`: offline rendering and loudness calibration.
- `tools/`: NISQA scoring and paired comparison, the blind A/B page generator, a codec (Opus) round-trip, and an acoustic latency probe.

## Configuration

| Setting | How |
|---|---|
| Data directory (models, your chains, results) | `MIC_STUDIO_DATA` or `--data`; default `./data` (git-ignored) |
| Chain | `--chain <name or path.json>`. Names are looked up in `<data>/chains/` then `./chains/`. `raw` is pass-through |
| Output buffer | `--target-q 3` (blocks of 10 ms). Lower is less delay and more risk of gaps |
| Live reload | the chain file is re-read when it changes; `--no-watch` turns this off |
| Statistics | `--status-file stats.json` writes underflows, drops, block times and latency every second |
| NISQA checkout | `NISQA_DIR` (default `<data>/models/NISQA`) |

A chain is a list of stages:

```json
{"stages": [
  {"type": "eq", "filters": [["HP", 80, 0, 0.707], ["PK", 200, 3.0, 0.9]]},
  {"type": "model", "name": "dpdf"},
  {"type": "deess", "lo": 4000, "hi": 9500, "thresh_db": -36, "ratio": 3.0},
  {"type": "comp", "thresh_db": -32, "ratio": 3.0, "attack_ms": 8, "release_ms": 120},
  {"type": "gain", "db": 12.0},
  {"type": "lim", "ceiling_db": -2.5, "release_ms": 60}
]}
```

EQ filters are `[kind, frequency_Hz, gain_dB, Q]` with kind `HP`, `LP`, `PK`, `LSC` or `HSC`; the maths is the
RBJ cookbook, identical to Equalizer APO's filters. One chain ships: `starter` (high-pass, DPDFNet-2,
de-esser, compressor, gain, limiter; no microphone-specific EQ). Copy it into `./data/chains/`, run
`calibrate` on a recording of your voice, and add your own EQ stages; the method is in
[docs/DESIGN.md](docs/DESIGN.md).

## Limitations

- Measured on one voice and one headset. Fit and evaluation share two of the four recordings.
- NISQA is a predictor, and the final picks came from a single listener.
- Latency is a lower bound; the acoustic path was not measured. Game FPS impact, behaviour after a reboot and long-run stability were not tested in this repository.
- There is no watchdog: if the process stops, the output goes silent. (The author's own setup had a supervisor that switched back to the raw mic; it depended on other software and is not included.)
- Windows-only for live audio. Offline rendering and the tests do not need Windows.
- Nothing can add the "air" above 10 kHz that the headset microphone never captured; generating it lowered the quality score.
- The live loop was not run against real audio hardware while preparing this repository; it is covered by unit tests of the queue logic and by offline runs of the same chains.

## Third-party models and licenses

No model weights or recordings are stored in this repository (`*.onnx`, `*.tar`, `*.wav` and `data/` are git-ignored).
Licenses were read from the official repositories.

| Component | Used for | License | Notes |
|---|---|---|---|
| [DPDFNet](https://github.com/ceva-ip/DPDFNet) (Ceva IP), ONNX weights from [Hugging Face](https://huggingface.co/Ceva-IP/DPDFNet) | live denoising | Apache-2.0 (code, and the model card on Hugging Face) | downloaded by `models download`, `dpdfnet2_48khz_hr` |
| [NISQA](https://github.com/gabrielmittag/NISQA) code | evaluation only | MIT | fetched on request |
| NISQA model weights (`nisqa.tar`) | evaluation only | **CC BY-NC-SA 4.0: non-commercial, share-alike** | not needed to run the chain; `models download nisqa` requires `--accept-nisqa-license`; do not use scores from it in a commercial product |
| [DNSMOS P.835](https://github.com/microsoft/DNS-Challenge) | the guard metric behind the numbers above | repository: code MIT, content CC BY 4.0; no separate licence file for the ONNX weights | **not bundled and not needed**; the weights' own terms are inferred from the repository notice, not stated per file |
| ClearVoice (ClearerVoice-Studio) | one offline comparison in the design notes | not used by this code | cited only |
| Python packages | numpy, scipy, sounddevice, soundfile, pyloudnorm, pandas, onnxruntime, librosa | BSD / MIT / ISC | installed from PyPI |
| [VB-CABLE](https://vb-audio.com/Cable/) | virtual cable | donationware, VB-Audio | installed by you, not redistributed |

## License

[MIT](LICENSE), Copyright (c) 2026 shoronpou. Third-party components keep their own licenses, listed above.
