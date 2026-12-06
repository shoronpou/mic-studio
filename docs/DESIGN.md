# Design notes

How the chain is built, why each stage is there, what it costs, and how the choices were made.
All measured numbers come from one measurement log kept while the chain was developed; the
recordings behind them are one person's voice on one headset and are not published (see
[Limitations](#6-limitations-and-threats-to-validity)).

![signal chain](chain.svg)

## 1. The problem

A wireless gaming headset (tested: Razer Barracuda X Chroma, 2.4 GHz dongle, 48 kHz / 16-bit,
microphone specified for 100 Hz - 10 kHz) is a convenient microphone and a poor one: boxy
400-630 Hz resonance, nothing above 10 kHz, a steady noise floor, and level that swings with
distance. The aim was a voice that sounds like a decent condenser microphone through an audio
interface **in real time**, inside a voice chat, **while a game is running**. So the budget is
tight on CPU (no GPU), on latency (conversation), and on risk (anything that glitches is worse than
doing nothing).

## 2. The chain

Everything runs at 48 kHz in 10 ms blocks (480 samples). 10 ms is the hop of the denoiser, 48 kHz is
the native rate of the dongle and of Opus (what voice-chat apps use), so the chain never resamples.

| # | Stage | Settings in the shipped chains | Why it is there | What was measured |
|---|-------|-------------------------------|-----------------|-------------------|
| 1 | Capture | WASAPI shared mode, 48 kHz, mono, 10 ms blocks | Shared mode keeps other apps working; exclusive mode was slower (43 ms vs 22 ms reported output latency) | - |
| 2 | Personal EQ | RBJ biquads: 75 Hz high-pass, low/high shelves, 5-7 peaking filters | Fixes this headset's boxiness and tilts the spectrum toward a target speech curve. Placed **before** the denoiser (+0.03 NISQA vs after) | Strong EQ lowers NISQA, weak EQ raises it; DNSMOS prefers the opposite (section 5) |
| 3 | Denoise | DPDFNet-2, 48 kHz model (`dpdfnet2_48khz_hr`), ONNX Runtime on CPU, 1 thread | Removes fan, keyboard and room noise without the "underwater" artefacts of spectral gating | The step that matters most: with it +0.39 over raw (first round), EQ + compression without it **-0.70** because they lift the noise |
| 4 | De-esser | split-band 4-9.5 kHz, threshold -36 dB, 3:1, 1 ms / 40 ms | The EQ and the denoiser leave sibilants sharp | No NISQA difference on or off; kept as a guard once the EQ was pushed toward a brighter target |
| 5 | Compressor | -32 dB, 3:1, 8 ms attack / 120 ms release, soft knee | Evens out distance changes | 2:1 no difference, 4:1 -0.07 |
| 6 | Gain + limiter | gain to about -20 LUFS, limiter ceiling -2.5 dBFS, 60 ms release | Predictable level for the listener; leaves room for shouting without clipping | -18 LUFS scored 0.02-0.03 below -20 LUFS, intervals excluding 0 (the limiter works harder) |
| 7 | Output | 3-block (30 ms) queue to a virtual cable | The mic clock and the cable's clock drift; the queue absorbs jitter and quiet blocks are dropped when it grows | 2 blocks gave ~4 gaps per minute under game + chat load; 3 blocks about 0.3 per minute |

The stage code is in [`micstudio/dsp.py`](../micstudio/dsp.py) and [`micstudio/models.py`](../micstudio/models.py).
Every stage is causal and keeps its state between blocks, so rendering a WAV offline
(`python -m micstudio render`) gives the same samples as the live path
(max difference at floating-point rounding level, checked by `tests/test_blocks.py`; on the real
live path the author measured -95 dB residual, i.e. 32-bit float rounding).

### Variants used in the experiments (personal EQ, not shipped)

These chains were fitted to the author's voice and headset. They are named here because the results
below refer to them; the repository ships only `starter`.

| Chain | Difference | Role in the experiments |
|-------|-----------|--------------|
| `game` | weak, warm EQ (20 % of the way toward an average male speech spectrum) | the headline measurement row |
| `chat_vt100` | EQ moved all the way toward the averaged spectrum of commercial streamers' speech | the direction the listener picked in a blind test |
| `chat_thick` | `chat_vt100` + 3 dB peak at 200 Hz (Q 0.9) | body without muddiness |
| `game_rich` | `chat_thick` + low-mid saturation (100-600 Hz, harmonics only) + parallel compression, gentler 7 kHz lift | the listener's final pick, although NISQA ranks it lower |
### Shipped chain

`starter`: high-pass, DPDFNet-2, de-esser, compressor, gain and limiter, with no microphone-specific EQ.
Start there, run `calibrate`, and fit your own EQ with the method below.

### What the EQ fit did

Target: the long-term average speech spectrum (Byrne et al., 1994, male speech) for `game`, later the
averaged spectrum of four commercial streamers (spectrum only; not redistributed). Third-octave levels
of the user's speech relative to 1 kHz were fitted with one high-pass, two shelves and six peaking
filters by least squares, boosts capped to bands where the signal-to-noise ratio is high enough
(a band with 25 dB SNR or less is not boosted), cuts limited to 12 dB, plus a penalty on filter gains
to stop large opposing peaks from cancelling. The fitting script is not part of this repository.

## 3. Results

Segments are 8 s long, cut from four recordings (read speech, free talk, shouting, quiet speech) of
one speaker, loudness-normalised to -26 LUFS before scoring. 26 segments per chain.

### Quality, paired against a stated baseline

Differences are means of per-segment differences with 95 % bootstrap intervals (5000 resamples).
Intervals do not add up across rows: each row has its own baseline.

| Comparison | NISQA MOS difference | Reading |
|-----------|---------------------|---------|
| `game` vs raw microphone | **+0.466** [+0.36, +0.59] (4.299 -> 4.765) | clear improvement |
| offline ClearVoice (MossFormer2 SE 48K + SR 48K) vs raw | -0.50 [-0.67, -0.33] | the strongest offline model made this voice worse (noise between words came up) |
| `chat_vt100` vs `game` | -0.069 [-0.117, -0.023] | a small cost for the streamer-like EQ |
| `chat_thick` vs `chat_vt100` | +0.073 [+0.046, +0.104] | the 200 Hz body helps |
| `game_rich` vs `chat_thick` | -0.11 [-0.14, -0.09] | saturation + parallel compression lower the score |
| NVIDIA Studio Voice (Default) + level vs `chat_thick` | +0.05 [-0.01, +0.12] | no detectable difference |
| NVIDIA noise removal + same EQ and no DPDFNet vs `chat_thick` | -0.61 [-0.73, -0.50] | the lighter denoiser is clearly worse |
| NVIDIA Studio Voice (Full) + harmonics vs `chat_thick` | -0.18 [-0.24, -0.11] | worse |

![paired NISQA differences](ab-results.png)

Guard metric, `game` vs raw, same 26 segments:

| Metric | raw | `game` |
|--------|-----|--------|
| DNSMOS P.835 OVRL (16 kHz) | 3.32 | 3.34 (not worse) |
| Gap between speech and pauses (10th percentile vs median of 20 ms frames) | 38 dB | 51 dB (speech about +12 dB, pauses not raised) |
| Silent room after processing | - | -124 dBFS (target was <= -65) |
| Loudness / true peak / clipped samples | - | -20.3 LUFS / -2.35 dBTP / 0 |

### Cost, measured live on a 22-logical-core laptop during normal use

These figures come from the original live measurement. They were not re-measured for this repository snapshot: the machine used to prepare it was busy with other work (the denoiser alone took a median of 14 ms per block there, so the numbers below cannot be reproduced under that load). Re-run `python -m micstudio live --seconds 60 --input ... --output ...` on an idle machine to get your own.

| What | Value |
|------|-------|
| CPU of the processing thread | 33 % of one core (1.5 % of the whole machine) |
| GPU | not used |
| Memory | 201 MB |
| Time per 10 ms block | median 2.8 ms, p99 5-6 ms |
| Latency, microphone callback to output device, from PortAudio timestamps (includes the 11.7 ms model delay), **2-block buffer**, quiet machine | median 30-35 ms, p95 34-37 ms |
| Same measurement with the **3-block buffer** (shipped default), game and chat client running | p50 31.4 ms, p95 41.5 ms (2-block buffer under the same load: p50 33.9 ms, p95 43.8 ms) |
| With a game and a chat client running (CPU 68 %) | p99 block time 10-16 ms, which is why the output queue is 3 blocks, not 2 |
| First second after start | p99 155 ms (first inference): one audible gap at start |

The latency rows are **lower bounds**. With the 2-block (20 ms) buffer the arithmetic floor was 20 ms +
11.7 ms model delay = 31.7 ms, which is what the timestamps showed. The shipped 3-block buffer raises
that floor by 10 ms to 41.7 ms; the timestamps did not show a clear increase (the two runs were not under
identical load). The 22 ms shared-mode input and output latencies that PortAudio reports do not seem to
be included in the timestamps, so the real added delay was estimated at 30-75 ms for the 2-block buffer,
plausibly 10 ms more for the 3-block default. It was **not measured acoustically** (the headset
microphone was silent during the measurement session). `tools/latency.py` is the acoustic method
(GCC-PHAT between a reference microphone and the chain output); it has not been run for the numbers in
this document.

### Compression by the voice-chat codec

Rendered output passed through libopus (mono, 20 ms frames, 64 kbps, `voip`): 5-8 kHz drops by about
3 dB (-0.6 -> -3.5 dB); at 96 kbps, or in `audio` mode, every band from 80 Hz to 20 kHz stays within
+-0.1 dB. The low-frequency body is unchanged at 64 kbps. So the room's bitrate matters more than any
post-compensation, and none was added.

## 4. How the choices were made

### Objective scoring

1. Process the recordings with a candidate chain offline, in 10 ms blocks, with the live code.
2. Normalise loudness to -20 LUFS (the gain stage, found automatically per chain) and add the limiter.
3. Cut 8 s segments, normalise each to -26 LUFS, and score them with **NISQA** (full-band weights,
   `nisqa.tar`). NISQA was chosen as the primary metric because it scores up to 20 kHz; DNSMOS P.835
   resamples to 16 kHz and the raw recording's background score was already saturated (4.18), so it
   was used as a guard: a candidate must not lose more than 0.03 OVRL against raw.
4. Compare candidates by **paired** per-segment differences and a bootstrap interval
   (`tools/nisqa_compare.py`). An interval that contains 0 is reported as "no difference".
5. **Stopping rule**: stop when the best update has been smaller than the decision width for two
   rounds in a row. Decision width: NISQA +0.05, DNSMOS +0.03 (the other must not drop). The search
   stopped after four rounds and 28 candidates: round 3 gave NISQA +0.050 / DNSMOS -0.011, round 4
   +0.027 / +0.011.
6. What remained was the amount of EQ, where the two metrics disagree: NISQA prefers a weak EQ,
   DNSMOS a strong one. That is a question of taste and went to a listening test.

Candidate gate for anything running live: streamable on Windows, p99 block time under 8 ms, algorithmic
delay of at most 30 ms, free.

### Blind listening test (`tools/ab_page.py`)

The same 15 s excerpt is cut from each candidate render, loudness-matched to -20 LUFS so the louder
one does not win, shuffled onto labels A-H, and shown on a local HTML page whose answers are hidden
until a button is pressed. The author listened with headphones and wrote the pick down before looking.
Outcomes, each a single listener:

- Chose the streamer-direction EQ (`chat_vt100`) over `game`, despite its -0.07 NISQA.
- Chose `game_rich` over the NVIDIA Studio Voice (Full) version: sibilants were harder to hear with Studio Voice.
- Later chose a version of `game_rich` with the 7 kHz lift halved (+0.037 [+0.019, +0.057] NISQA over the
  previous pick) - the author's final `game_rich` (not shipped).

Taste decides where the metrics are indifferent or disagree; the metric decides everything else.

## 5. Things that did not work

| Idea | Result |
|------|--------|
| EQ + compression without a denoiser | -0.70 NISQA: the compressor and make-up gain lift the noise |
| Larger denoiser (`dpdfnet8`) | -0.13 and 5.5 ms per block instead of ~3 |
| Capping suppression at 15 dB | DNSMOS 2.96, worse; at 12 dB the room noise rose from -116 to -65 dBFS |
| Boosting 5-12 kHz (+4 dB) | -0.17; full-band boost -0.42: the microphone does not capture these bands, so only noise rises |
| Offline ClearVoice super-resolution | -0.50, noise between words came up |
| Harmonic exciter for 10-16 kHz (`Exciter`) | brought the spectrum within 1.6 dB of the target but lowered NISQA by 0.5-0.6 (distortion and colouration sub-scores fall) |
| Parallel compression or tube-style saturation for "thickness" | -0.04 to -0.10 against `chat_vt100`, though some listeners like the sound |
| Raising the recording format of the virtual cable to 192 kHz | no change in bandwidth (every stage is 48 kHz), extra conversions, and apps opening at 48 kHz failed |
| Lighter NVIDIA noise removal in place of DPDFNet | -0.61 |

Above 10 kHz the microphone captures nothing usable (band SNR is 32 dB at 10 kHz, 25 dB at 12.5 kHz,
15 dB at 16 kHz), and generating it made the score worse. The "air" of a studio microphone is the one
thing this software cannot add. Replacing the microphone is the lever that remains.

## 6. Limitations and threats to validity

- **One voice, one headset.** The EQ values and the measured numbers are not claims about other microphones or voices.
- **Fit and evaluation overlap.** The EQ was fitted to two of the four recordings that are also scored (read speech, free talk); the shouting and quiet-speech recordings were not used for fitting. The loudness gain was fitted on free talk only.
- **NISQA is a predictor**, trained on telephony and conferencing data; a higher score is not "better to a person". That is why the final choices went to a listener, who is one person.
- **Latency is a lower bound** and the acoustic path was not measured.
- **No watchdog in this repository.** In the author's own deployment a supervisor process routed the raw microphone back whenever the processing stopped. That part depends on mixing software (Voicemeeter) and is not included; here, if `live` stops, the output goes silent.
- **Windows-first.** The live path uses PortAudio's WASAPI backend. Offline rendering and the tests run anywhere Python and the dependencies do; macOS and Linux live use is untested.
- **Voice-chat clients may add their own processing** (noise suppression, echo cancellation, automatic gain). Turn those off for the cable input or they will fight the chain.
- **Not tested here**: playback over an actual call, FPS impact in games, behaviour after reboot, other headsets.

## 7. Reproducing

```text
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m micstudio models download                     # DPDFNet weights, Apache-2.0
python -m pytest                                        # synthetic signals only
python -m micstudio render in.wav out.wav --chain starter

# objective scoring (optional; NISQA weights are CC BY-NC-SA 4.0, non-commercial)
pip install -r requirements-eval.txt                    # in a separate environment
python -m micstudio models download nisqa --accept-nisqa-license
python tools/nisqa_score.py renders/raw renders/starter
python tools/nisqa_compare.py renders/raw renders/starter
python tools/ab_page.py ab renders/raw/talk.wav renders/starter/talk.wav
```

References: DPDFNet (Ceva IP; [github.com/ceva-ip/DPDFNet](https://github.com/ceva-ip/DPDFNet)); NISQA
(Mittag et al., Interspeech 2021; [github.com/gabrielmittag/NISQA](https://github.com/gabrielmittag/NISQA));
DNSMOS P.835 (Reddy et al., ICASSP 2022; [github.com/microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge));
RBJ Audio EQ Cookbook; Byrne et al., "An international comparison of long-term average speech spectra", JASA 96(4), 1994.
