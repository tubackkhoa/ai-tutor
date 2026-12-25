"""Voice styles inside the Chotu graph: pitch, pitch range and speed.

The graph predicts each phoneme's log duration and each frame's log f0, then
scales them with constants stored in the file. Declaring those constants as
graph inputs lets one session use other values for a sentence; without them it
uses the stored ones, so the normal voice is unchanged to the last bit. The
vocoder then renders the new pitch itself: timbre stays, nothing is resampled,
and there is no extra processing, delay or seam.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from tutor.ports.tts import VoiceStyle

LOG_F0_MEAN = "pred.lf0_mean"
LOG_F0_STD = "pred.lf0_std"
LOG_DURATION_BIAS = "pred.dur_head.2.bias"
CONTROLS = (LOG_F0_MEAN, LOG_F0_STD, LOG_DURATION_BIAS)
# The usual pitch of vn_clone, around which the pitch range is widened. Another
# voice only shifts slightly: a quarter of its distance at the widest range.
VOICE_F0_HZ = 115.0
_KNEE = 0.9


@dataclass(frozen=True, slots=True)
class Prosody:
    semitones: float = 0.0
    # Of the pitch movement. Tones carry meaning, so it is hardly narrowed.
    pitch_range: float = 1.0
    # Kept within 0.85 to 1.15.
    speed: float = 1.0
    gain_db: float = 0.0


# Gentle is soft and unhurried but not lower or flatter: that would sound sad.
PROSODY: dict[VoiceStyle, Prosody] = {
    VoiceStyle.HAPPY: Prosody(1.5, 1.15, 1.04, 1.0),
    VoiceStyle.EXCITED: Prosody(2.5, 1.25, 1.10, 2.0),
    VoiceStyle.CURIOUS: Prosody(1.0, 1.25, 0.97, 0.0),
    VoiceStyle.GENTLE: Prosody(0.3, 1.0, 0.91, -2.5),
    VoiceStyle.SERIOUS: Prosody(-1.2, 0.92, 0.95, 0.5),
}


def with_controls(model: bytes) -> tuple[bytes, dict[str, float]] | None:
    """The model with its prosody constants as inputs, and their stored values.

    None if this export does not have them. Serialized protobuf messages merge
    when joined, so the inputs are declared by appending a few bytes.
    """
    stored = {name: _scalar(model, name) for name in CONTROLS}
    values = {name: value for name, value in stored.items() if value is not None}
    if len(values) != len(CONTROLS):
        return None
    float_tensor = _field(2, _field(1, b"\x08\x01"))  # TypeProto, elem_type FLOAT
    inputs = b"".join(
        _field(11, _field(1, name.encode()) + float_tensor) for name in CONTROLS
    )
    return model + _field(7, inputs), values


def feeds_for(style: VoiceStyle, stored: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Graph inputs for ``style``; none for the normal voice."""
    prosody = PROSODY.get(style)
    if prosody is None:
        return {}
    width = prosody.pitch_range
    mean = (
        width * stored[LOG_F0_MEAN]
        + (1 - width) * math.log(VOICE_F0_HZ)
        + prosody.semitones * math.log(2) / 12
    )
    bias = stored[LOG_DURATION_BIAS] - math.log(prosody.speed)
    return {
        LOG_F0_MEAN: np.array(mean, np.float32),
        LOG_F0_STD: np.array(width * stored[LOG_F0_STD], np.float32),
        LOG_DURATION_BIAS: np.array([bias], np.float32),
    }


def apply_gain(audio: np.ndarray, style: VoiceStyle) -> np.ndarray:
    """Louder or softer; peaks near full scale are rounded off, not clipped."""
    prosody = PROSODY.get(style)
    if prosody is None:
        return audio
    louder = audio * np.float32(10 ** (prosody.gain_db / 20))
    level = np.abs(louder)
    rounded = _KNEE + (1 - _KNEE) * np.tanh((level - _KNEE) / (1 - _KNEE))
    return np.where(level > _KNEE, np.sign(louder) * rounded, louder)


def _scalar(model: bytes, name: str) -> float | None:
    """The single float stored under ``name``: TensorProto name, then raw_data."""
    stored = re.search(
        re.escape(_field(8, name.encode())) + rb"\x4a\x04(.{4})", model, re.DOTALL
    )
    return struct.unpack("<f", stored.group(1))[0] if stored else None


def _field(number: int, payload: bytes) -> bytes:
    """One length-delimited protobuf field."""
    length, size = b"", len(payload)
    while size > 127:
        length += bytes([size & 127 | 128])
        size >>= 7
    return bytes([number << 3 | 2]) + length + bytes([size]) + payload
