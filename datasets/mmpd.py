from __future__ import annotations

import re
from typing import List

import numpy as np
import scipy.io

from core.window_table import Reference
from heart_rate.reference import waveform_reference

from .base import Dataset, Frames, Recording

MAT_NAME = re.compile(r"p(\d+)_(\d+)\.mat$")


class MMPD(Dataset):
    def recordings(self) -> List[Recording]:
        excluded = set(self.settings["excluded_recordings"])
        found = []
        for path in self.root.glob("subject*/p*_*.mat"):
            match = MAT_NAME.search(path.name)
            if match and f"subject{int(match.group(1))}/{path.stem}" not in excluded:
                found.append((int(match.group(1)), int(match.group(2)), path))
        return [Recording(f"subject{s}/v{k}", f"subject{s}", path) for s, k, path in sorted(found)]

    def frames(self, recording: Recording) -> Frames:
        video = scipy.io.loadmat(str(recording.source), variable_names=["video"])["video"]
        for frame in np.asarray(np.round(video * 255), dtype=np.uint8):
            yield frame, True

    def reference(self, recording: Recording, n_frames: int) -> Reference:
        mat = scipy.io.loadmat(str(recording.source), variable_names=["GT_ppg"])
        ppg = np.asarray(mat["GT_ppg"]).T.reshape(-1).astype(float)[:n_frames]
        return Reference(
            waveform=lambda bounds, length_s: waveform_reference(ppg, bounds), n_waveform=len(ppg), ppg=ppg
        )
