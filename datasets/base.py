from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np

from core.window_table import Reference

# (RGB uint8 frame, True when the source frame differs from the previous one)
Frames = Iterator[Tuple[np.ndarray, bool]]


@dataclass(frozen=True)
class Recording:
    video_id: str
    subject_id: str
    source: Path
    condition: str = ""


class Dataset(ABC):
    def __init__(self, settings: Dict[str, Any]) -> None:
        self.settings = settings
        self.name: str = settings["name"]
        self.root = Path(settings["root"])

    @abstractmethod
    def recordings(self) -> List[Recording]: ...

    @abstractmethod
    def frames(self, recording: Recording) -> Frames: ...

    @abstractmethod
    def reference(self, recording: Recording, n_frames: int) -> Reference: ...


def video_frames(path: Path) -> Iterator[np.ndarray]:
    import cv2 

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot read {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
