from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.identity import FaceReading

MAX_SIDE = 640
MIN_FACE_PIXELS = 40
MAX_FACES = 6
EXPRESSIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


class OpenCvFaceEmbedder:
    """YuNet detection, SFace embeddings, expressions: small local ONNX models."""

    def __init__(
        self,
        detector_path: Path,
        recognizer_path: Path,
        expression_path: Path | None = None,
    ) -> None:
        self._detector_path = detector_path
        self._recognizer_path = recognizer_path
        self._expression_path = expression_path
        self._models: tuple[Any, Any, Any] | None = None
        self._lock = threading.Lock()

    def read_faces(self, image: bytes) -> list[FaceReading]:
        with self._lock:
            detector, recognizer, expression = self._load()
            import cv2

            picture = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
            if picture is None:
                raise ValueError("The picture could not be read.")
            height, width = picture.shape[:2]
            scale = MAX_SIDE / max(height, width)
            if scale < 1:
                picture = cv2.resize(picture, None, fx=scale, fy=scale)
                height, width = picture.shape[:2]
            detector.setInputSize((width, height))
            _, found = detector.detect(picture)
            faces = [
                face
                for face in (found if found is not None else [])
                if min(face[2], face[3]) >= MIN_FACE_PIXELS
            ]
            faces.sort(key=lambda face: float(face[2] * face[3]), reverse=True)
            crops = [recognizer.alignCrop(picture, face) for face in faces[:MAX_FACES]]
            return [
                FaceReading(
                    embedding=tuple(
                        float(value) for value in recognizer.feature(crop).reshape(-1)
                    ),
                    expressions=_expressions(expression, crop),
                    turn=_turn(face),
                )
                for face, crop in zip(faces, crops)  # crops may be fewer
            ]

    def _load(self) -> tuple[Any, Any, Any]:
        if self._models is None:
            for path in (self._detector_path, self._recognizer_path):
                if not path.exists():
                    raise ProviderUnavailableError(f"Missing face model {path}")
            try:
                import cv2
            except ImportError as exc:
                raise ProviderUnavailableError(
                    "Face recognition needs opencv-python-headless."
                ) from exc
            cv2.setNumThreads(1)
            self._models = (
                cv2.FaceDetectorYN.create(
                    str(self._detector_path), "", (320, 320), score_threshold=0.8
                ),
                cv2.FaceRecognizerSF.create(str(self._recognizer_path), ""),
                (
                    cv2.dnn.readNet(str(self._expression_path))
                    if self._expression_path and self._expression_path.exists()
                    else None
                ),
            )
        return self._models


def _turn(face: np.ndarray) -> float:
    """From YuNet's landmarks: the person's right eye, left eye, then nose."""
    right_eye, left_eye, nose = face[4:10].reshape(3, 2).astype(float)
    eyes = left_eye - right_eye
    # Measured along the line of the eyes, so tilting the head changes nothing.
    return float(np.dot(nose - (left_eye + right_eye) / 2, eyes) / np.dot(eyes, eyes))


def _expressions(network: Any, crop: np.ndarray) -> dict[str, float]:
    """The aligned 112x112 BGR crop SFace uses fits the expression model too."""
    if network is None:
        return {}
    rgb = crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    network.setInput(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
    scores = network.forward().reshape(-1)
    weights = np.exp(scores - scores.max())
    return dict(zip(EXPRESSIONS, (weights / weights.sum()).tolist(), strict=True))
