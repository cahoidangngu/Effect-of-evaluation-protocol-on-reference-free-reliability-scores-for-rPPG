from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from core import config
from datasets.base import Frames

from .face_detection import Detection, FaceDetector

Box = Tuple[int, int, int, int]  # x, y, width, height


def _square(detection: Detection) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = detection
    side = max(x2 - x1, y2 - y1)
    centre_x, centre_y = x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2
    return centre_x - side // 2, centre_y - side // 2, side, side


def toolbox_box(detection: Optional[Detection], height: int, width: int, previous: Optional[Box], scale: float) -> Box:
    box = [float(v) for v in (_square(detection) if detection else (0, 0, height, width))]
    box[0] = max(0.0, box[0] - (scale - 1.0) / 2 * box[2])
    box[1] = max(0.0, box[1] - (scale - 1.0) / 2 * box[3])
    box[2], box[3] = scale * box[2], scale * box[3]
    return tuple(int(v) for v in box)


def centred_box(detection: Optional[Detection], height: int, width: int, previous: Optional[Box], scale: float) -> Box:
    if detection:
        x, y, w, h = _square(detection)
    elif previous is not None:
        x, y, w, h = previous
    else:
        side = min(height, width)
        x, y, w, h = (width - side) // 2, (height - side) // 2, side, side
    centre_x, centre_y = x + w / 2, y + h / 2
    w, h = w * scale, h * scale
    x, y = centre_x - w / 2, centre_y - h / 2
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(width, int(round(x + w))), min(height, int(round(y + h)))
    if x1 <= x0 or y1 <= y0:
        return 0, 0, width, height
    return x0, y0, x1 - x0, y1 - y0


RULES = {"toolbox": toolbox_box, "centred_clip": centred_box}


def crop(frame: np.ndarray, box: Box, size: int) -> np.ndarray:
    x, y, w, h = box
    height, width = frame.shape[:2]
    face = frame[max(y, 0) : min(y + h, height), max(x, 0) : min(x + w, width)]
    return cv2.resize(face if face.size else frame, (size, size), interpolation=cv2.INTER_AREA)


def face_crops(frames: Frames, detector: FaceDetector, rule: str, size: int) -> np.ndarray:
    settings = config.datasets()["face"]
    make_box = RULES[rule]
    box: Optional[Box] = None
    crops = []
    for index, (frame, is_new) in enumerate(frames):
        if is_new and (box is None or index % settings["redetect_every_frames"] == 0):
            box = make_box(detector.detect(frame), *frame.shape[:2], box, settings["box_scale"])
        crops.append(crop(frame, box, size).astype(np.float32))
    return np.stack(crops)
