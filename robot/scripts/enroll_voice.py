"""Enroll a cloned voice for TTS_ENGINE=vieneu_clone.

Reads a short clip of one person speaking, extracts a VieNeu-TTS voice profile
(speaker embedding + reference codes) and writes it to
``data/voice/clone_profile.json``. The recording itself is not copied. Run it
once, on any machine with ``requirements-voice-clone.txt`` installed; copy the
profile to the device.

    python robot/scripts/enroll_voice.py data/my_voice.wav --consent \\
        --segments 0-6.4,14.1-16.1 --preview "Xin chào! Hello, I'm DORA."

The reference is cut to speech only: long pauses and clipped frames are
removed and the level is normalized, because silence makes the clone slow and
weakens the likeness. Use ``--segments`` to keep only the parts where the
voice owner speaks (leave out other people and noises). The denoiser is off by
default: on a quiet recording it also strips the voice's timbre.

Only clone a voice whose owner agreed to it (for a child's voice, a parent).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import wave
from contextlib import suppress
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutor.adapters.tts.vieneu_clone import (
    PROFILE_FORMAT,
    SAMPLE_RATES,
    _create_engine,
    load_voice_profile,
)

DEFAULT_OUT = Path("data/voice/clone_profile.json")
SPEECH_RMS_THRESHOLD = 0.01
FRAME_SECONDS = 0.02
MAX_PAUSE_SECONDS = 0.12
CLIPPED_LEVEL = 0.99
TARGET_SPEECH_DBFS = -20.0


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("Use a 16-bit PCM WAV reference clip.")
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    audio = samples.astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def speech_window(
    audio: np.ndarray,
    rate: int,
    *,
    start: float | None,
    seconds: float,
) -> np.ndarray:
    """Pick the clip to enroll: from --start, or from the first speech."""
    if start is None:
        frame = int(0.05 * rate)
        energies = [
            float(np.sqrt(np.mean(audio[i : i + frame] ** 2)))
            for i in range(0, max(len(audio) - frame, 1), frame)
        ]
        first = next(
            (i for i, rms in enumerate(energies) if rms >= SPEECH_RMS_THRESHOLD),
            None,
        )
        if first is None:
            raise ValueError("The reference clip contains no audible speech.")
        start = max(0.0, first * 0.05 - 0.2)
    begin = int(start * rate)
    clip = audio[begin : begin + int(seconds * rate)]
    if float(np.sqrt(np.mean(clip**2))) < SPEECH_RMS_THRESHOLD / 2:
        raise ValueError("The selected window is mostly silence; pass --start.")
    return clip


def parse_segments(value: str) -> list[tuple[float, float]]:
    """``"0-6.4,14.1-16.1"`` -> [(0.0, 6.4), (14.1, 16.1)]."""
    segments: list[tuple[float, float]] = []
    for part in value.split(","):
        try:
            start_text, end_text = part.strip().split("-")
            start, end = float(start_text), float(end_text)
        except ValueError as exc:
            raise ValueError(
                f"Bad segment {part!r}; use START-END in seconds."
            ) from exc
        if not 0 <= start < end:
            raise ValueError(f"Bad segment {part!r}; START must be before END.")
        segments.append((start, end))
    return segments


def compact_speech(audio: np.ndarray, rate: int) -> np.ndarray:
    """Drop clipped frames and shorten every pause to MAX_PAUSE_SECONDS."""
    frame = max(int(FRAME_SECONDS * rate), 1)
    frames = [audio[i : i + frame] for i in range(0, len(audio) - frame + 1, frame)]
    if not frames:
        return audio[:0]
    levels = np.array([20 * np.log10(np.sqrt(np.mean(f**2)) + 1e-9) for f in frames])
    # Voiced: within 30 dB of the loudest frame and above a -45 dBFS floor.
    voiced = levels > max(-45.0, float(levels.max()) - 30.0)
    max_pause = int(MAX_PAUSE_SECONDS * rate)
    kept: list[np.ndarray] = []
    pause = 0
    for samples, is_voiced in zip(frames, voiced, strict=True):
        if np.abs(samples).max() >= CLIPPED_LEVEL:
            continue
        pause = 0 if is_voiced else pause + frame
        if pause <= max_pause:
            kept.append(samples)
    return np.concatenate(kept) if kept else audio[:0]


def normalize_level(audio: np.ndarray) -> np.ndarray:
    """Scale speech to TARGET_SPEECH_DBFS RMS without clipping."""
    audible = audio[np.abs(audio) > 1e-4]
    if audible.size == 0:
        return audio
    gain = 10 ** (TARGET_SPEECH_DBFS / 20) / float(np.sqrt(np.mean(audible**2)))
    return np.clip(audio * gain, -0.98, 0.98).astype(np.float32)


def change_tempo(audio: np.ndarray, rate: int, tempo: float) -> np.ndarray:
    """Speed speech up (or down) without changing its pitch (FFmpeg atempo)."""
    if abs(tempo - 1.0) < 1e-3 or audio.size == 0:
        return audio
    import av

    graph = av.filter.Graph()
    source = graph.add_abuffer(format="flt", sample_rate=rate, layout="mono")
    stretch = graph.add("atempo", f"{tempo:.3f}")
    sink = graph.add("abuffersink")
    source.link_to(stretch)
    stretch.link_to(sink)
    graph.configure()
    frame = av.AudioFrame.from_ndarray(
        audio.astype(np.float32).reshape(1, -1), format="flt", layout="mono"
    )
    frame.sample_rate = rate
    source.push(frame)
    source.push(None)
    parts: list[np.ndarray] = []
    while True:
        try:
            parts.append(sink.pull().to_ndarray().reshape(-1))
        except (av.error.EOFError, av.error.BlockingIOError):
            break
    return np.concatenate(parts).astype(np.float32) if parts else audio[:0]


def reference_clip(
    audio: np.ndarray,
    rate: int,
    *,
    start: float | None,
    seconds: float,
    segments: list[tuple[float, float]] | None = None,
    tempo: float = 1.0,
) -> np.ndarray:
    """Speech-only reference: chosen segments (or from the first speech), compacted."""
    if segments:
        gap = np.zeros(int(MAX_PAUSE_SECONDS * rate), dtype=np.float32)
        pieces: list[np.ndarray] = []
        for begin, end in segments:
            pieces += [
                compact_speech(audio[int(begin * rate) : int(end * rate)], rate),
                gap,
            ]
        speech = np.concatenate(pieces)
    else:
        # Look past the window so cut pauses are replaced by later speech.
        window = speech_window(audio, rate, start=start, seconds=seconds * 3 * tempo)
        speech = compact_speech(window, rate)
    # The clone copies the reference's pace, so a slow speaker gives a slow voice.
    speech = change_tempo(speech, rate, tempo)[: int(seconds * rate)]
    if len(speech) < 3 * rate:
        raise ValueError(
            f"Only {len(speech) / rate:.1f} s of speech found; VieNeu needs at "
            "least 3 s. Record more or widen --segments."
        )
    return normalize_level(speech)


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, help="WAV of one person speaking")
    parser.add_argument(
        "--consent",
        action="store_true",
        help="Confirm the voice owner (or their parent) agreed to cloning.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(SAMPLE_RATES),
        default="v3turbo",
        help="v3turbo (default): clearest English and Vietnamese, ~1.4 GB RSS. "
        "v3nano: ~0.4 GB for 2 GB boards, Vietnamese only.",
    )
    parser.add_argument("--start", type=float, default=None, help="Clip start (s)")
    parser.add_argument("--seconds", type=float, default=8.0, help="Clip length (s)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--segments",
        help="Only these parts, in seconds, e.g. 0-6.4,14.1-16.1 (skip other voices)",
    )
    parser.add_argument(
        "--tempo",
        type=float,
        default=1.0,
        help="Speed the reference up (e.g. 1.4) so the clone talks faster; "
        "pitch is kept",
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Denoise the reference first (for noisy rooms; lowers the likeness)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--preview", help="Also speak this text to <out>.preview.wav")
    args = parser.parse_args()

    if not args.consent:
        parser.error(
            "pass --consent to confirm the voice owner agreed to cloning "
            "(a parent for a child's voice)"
        )
    if not 3.0 <= args.seconds <= 10.0:
        parser.error("--seconds must be between 3 and 10 (VieNeu uses up to 8 s)")

    try:
        segments = parse_segments(args.segments) if args.segments else None
    except ValueError as exc:
        parser.error(str(exc))
    audio, rate = read_wav(args.reference)
    if not 0.5 <= args.tempo <= 2.0:
        parser.error("--tempo must be between 0.5 and 2.0")
    clip = reference_clip(
        audio,
        rate,
        start=args.start,
        seconds=args.seconds,
        segments=segments,
        tempo=args.tempo,
    )
    engine = _create_engine(args.model, args.threads, 16)
    with tempfile.TemporaryDirectory() as temp_dir:
        reference = Path(temp_dir) / "reference.wav"
        write_wav(reference, clip, rate)
        speaker_emb, codes = engine.encode_reference(
            str(reference),
            denoise=args.denoise,
        )

    profile = {
        "format": PROFILE_FORMAT,
        "mode": args.model,
        "created": date.today().isoformat(),
        "reference_seconds": round(len(clip) / rate, 2),
        "speaker_emb": np.asarray(speaker_emb, dtype=np.float32).reshape(-1).tolist(),
        "codes": np.asarray(codes).tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(args.out.parent, 0o700)
    args.out.write_text(json.dumps(profile), encoding="utf-8")
    with suppress(OSError):
        os.chmod(args.out, 0o600)
    print(f"profile={args.out} model={args.model} clip_seconds={len(clip) / rate:.1f}")

    if args.preview:
        voice = load_voice_profile(args.out).engine_voice()
        parts = list(engine.infer_stream(args.preview, voice=voice))
        preview = args.out.with_suffix(".preview.wav")
        write_wav(preview, np.concatenate(parts), SAMPLE_RATES[args.model])
        print(f"preview={preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
