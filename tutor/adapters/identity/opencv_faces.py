from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.identity import Embedding

MAX_SIDE = 640
MIN_FACE_PIXELS = 40
MAX_FACES = 6


class OpenCvFaceEmbedder:
    """YuNet face detection and SFace embeddings, both local ONNX models."""

    def __init__(self, detector_path: Path, recognizer_path: Path) -> None:
        self._detector_path = detector_path
        self._recognizer_path = recognizer_path
        self._models: tuple[Any, Any] | None = None
        self._lock = threading.Lock()

    def embed_faces(self, image: bytes) -> list[Embedding]:
        with self._lock:
            detector, recognizer = self._load()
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
            return [
                tuple(
                    float(value)
                    for value in recognizer.feature(
                        recognizer.alignCrop(picture, face)
                    ).reshape(-1)
                )
                for face in faces[:MAX_FACES]
            ]

    def _load(self) -> tuple[Any, Any]:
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
            )
        return self._models
