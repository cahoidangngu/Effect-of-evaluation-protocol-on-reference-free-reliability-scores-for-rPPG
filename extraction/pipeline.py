from __future__ import annotations

import os
from typing import Dict

import numpy as np

from core import config
from core.signals import Signals
from datasets.base import Dataset, Recording

from .face_crops import face_crops
from .face_detection import FaceDetector
from .neural import build, run_neural
from .unsupervised import run_unsupervised


def set_torch_flags(settings: Dict[str, bool]) -> None:
    import torch

    deterministic, tf32 = settings["deterministic"], settings["tf32"]
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = tf32 and not deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


class Extractor:
    def __init__(self, dataset: Dataset, device: str) -> None:
        set_torch_flags(dataset.settings["torch"])
        self.dataset, self.device = dataset, device
        detector_device = "cpu" if device == "cpu" else dataset.settings["detector_device"]
        self.detector = FaceDetector(detector_device)
        self.specs = config.extractors()
        self.nets = {name: build(name, spec, device) for name, spec in self.specs.items() if "architecture" in spec}

    def run(self, recording: Recording) -> Signals:
        sizes = {spec["size"] for spec in self.specs.values()}
        crops = {
            size: face_crops(self.dataset.frames(recording), self.detector, self.dataset.settings["crop_rule"], size)
            for size in sizes
        }
        length = len(next(iter(crops.values())))
        minimum = self.dataset.settings.get("minimum_frames", 0)
        if length < minimum:
            raise ValueError(f"{recording.video_id}: {length} frames, {minimum} needed")
        bvp: Dict[str, np.ndarray] = {}
        for name, spec in self.specs.items():
            if name in self.nets:
                bvp[name] = run_neural(self.nets[name], spec, crops[spec["size"]], self.device)
            else:
                bvp[name] = run_unsupervised(spec["method"], crops[spec["size"]])
        return Signals(recording.subject_id, recording.video_id, bvp)
