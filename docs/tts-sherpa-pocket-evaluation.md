# Sherpa-ONNX Pocket TTS Evaluation

Status: explicit cloned-voice backend accepted, 2026-12-09

## Decision

Sherpa-ONNX Pocket TTS supports reference-conditioned English speech. Keep
Piper as the default because it has a much smaller memory footprint, and use
Pocket only through explicit `TTS_ENGINE=sherpa_pocket`. Chatterbox remains an
explicit legacy adapter.

Pocket TTS fits the existing `StreamingTextToSpeech` port. The turn service,
`tts_start` sample-rate event, PCM16 framing, sentence streaming, playback,
cancellation, and barge-in contracts are unchanged.

## Sources

- [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx)
- [Pocket TTS documentation](https://k2-fsa.github.io/sherpa/onnx/tts/pocket.html)
- [Official Python example](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/pocket-tts.py)

Pocket TTS is an English zero-shot model that accepts reference audio without a
reference transcript. The official INT8 package is about 189 MB and carries a
CC BY 4.0 model-weight license.

## Current Chatterbox Failure

The real Chatterbox warmup failed before synthesis:

```text
RuntimeError: cannot cache function '_zc_wrapper':
no locator available for file '.../librosa/core/audio.py'
```

The failure occurs in the installed Chatterbox -> librosa -> Numba stack.
Chatterbox is therefore not selected by `TTS_ENGINE=auto`.

## Pocket TTS Test

Test setup:

- reference: `voice/reference-clone.wav`, 15 seconds, mono, 24 kHz;
- model limit: first 10 seconds of the reference;
- `TTS_NUM_STEPS=5`;
- two CPU threads;
- development host: macOS ARM64.

The first run produced valid 24 kHz PCM and generated 7.92 seconds of audio in
1.57 seconds. A separate faster-whisper recognition pass recovered the intended
sentence, confirming that the output was intelligible.

Occasional generation did not emit end-of-speech and ran to a 40-second cap.
Because that behavior varied by seed, the adapter:

1. limits reference conditioning to 10 seconds;
2. tries deterministic seeds, starting with `1`;
3. rejects audio longer than a conservative text-length estimate;
4. retries before surfacing a typed provider error.

With step 5 and seed 1, a four-sentence seed matrix reached an average word
overlap of 0.936. Increasing or decreasing the step count did not remove the
failure mode.

## Text-Fidelity Investigation

An early eight-sentence round-trip test exposed word changes:

```text
expected: I can see a man sitting at a desk in a home office.
actual:   can see a man sitting at the desk in her home office.

expected: Your next reminder is at three o'clock.
actual:   So next reminder, is that three o'clock.
```

The trim was not cutting through speech, but it retained only 60 ms before the
first voiced frame. Pocket is sensitive to that boundary. A controlled test
with 100 ms and 250 ms leading guards raised four-sentence word overlap from
0.936 to 1.000.

After preserving a 250 ms leading guard and regenerating the reference, all
eight sentences recovered with semantic word overlap of 1.000. The only textual
difference was `three` recognized as the equivalent digit `3`.

## Reference Conditioning Check

The configured reference path resolves through `Settings.voice_audio` into
`SherpaPocketTTS` and is assigned to
`GenerationConfig.reference_audio` for every generation.

To verify that Pocket actually conditions on it, the same text, seed, and
number of steps were generated with three references. The outputs had different
durations, hashes, and waveforms:

| Reference | Duration | SHA-256 prefix |
|---|---:|---|
| raw `reference-clone.wav` | 1.955 s | `1a520cdf6e5d` |
| Official Bria sample | 1.680 s | `28f6bd5a3db9` |
| Official Loona sample | 1.620 s | `7d91913ede4d` |

This rules out the reference being ignored.

The missed quality step was conditioning preparation. The original generated
reference began with roughly two seconds of silence and contained multiple long
pauses. The adapter now:

- selects the mono channel;
- trims silence while preserving 250 ms at both speech boundaries;
- limits conditioning to the configured window;
- peak-normalizes to 0.9;
- rejects non-finite samples.

`scripts/prepare_voice_reference.py` applies the same preparation. The current
prepared reference is 12.80 seconds and the adapter uses its first 10 seconds
for Pocket conditioning.

Measured peak RSS was approximately 630-750 MB. This is lower than loading a
separate PyTorch TTS stack only if PyTorch is not already resident, but it is
still significant beside Chromium and Sherpa STT on a 2 GB device.

## Operational Configuration

```dotenv
TTS_ENGINE=sherpa_pocket
TTS_CPU_THREADS=2
TTS_NUM_STEPS=5
TTS_MAX_REFERENCE_SECONDS=10
TTS_SHERPA_MODEL=models/sherpa-onnx/pocket-tts-int8-2026-01-26
VOICE_AUDIO=voice/reference-clone.wav
```

Use `TTS_ENGINE=sherpa_pocket` for cloned speech after preparing the reference
with the current script. Use `TTS_ENGINE=piper` when memory is constrained.

## Remaining Gate

Run a real five-minute conversation on the Cortex-A53 and record:

- first PCM latency;
- TTS real-time factor;
- peak RSS with Chromium and STT loaded;
- runaway-retry frequency;
- speaker similarity, intelligibility, and exact text fidelity.

The low-memory production fallback remains `TTS_ENGINE=piper`. Regression tests
must prepare references with the 250 ms guard before evaluating Pocket.
