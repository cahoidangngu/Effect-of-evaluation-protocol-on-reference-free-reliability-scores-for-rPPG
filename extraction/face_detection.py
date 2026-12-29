from __future__ import annotations

import sys
import types
from typing import Optional, Tuple

import numpy as np

from core import config

Detection = Tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


def add_toolbox_to_path() -> None:
    if not config.TOOLBOX_DIR.joinpath("evaluation").is_dir():
        raise FileNotFoundError("rPPG-Toolbox is missing: run third_party/setup_toolbox.sh")
    if str(config.TOOLBOX_DIR) not in sys.path:
        sys.path.insert(0, str(config.TOOLBOX_DIR))


class FaceDetector:
    def __init__(self, device: str) -> None:
        add_toolbox_to_path()
        for name in ("dataset", "dataset.data_loader"):  # skip the loader imports of the package __init__
            if name not in sys.modules:
                stub = types.ModuleType(name)
                stub.__path__ = [str(config.TOOLBOX_DIR / name.replace(".", "/"))]
                sys.modules[name] = stub
        from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face

        self._model = YOLO5Face(backend="Y5F", device="cuda:0" if device == "cuda" else device)  # needs an index

    def detect(self, frame_rgb: np.ndarray) -> Optional[Detection]:
        found = self._model.detect_face(frame_rgb.copy())
        if found is None:
            return None
        return tuple(int(v) for v in found)
