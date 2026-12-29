from __future__ import annotations

from typing import List

import numpy as np

from core.window_table import Reference
from heart_rate.reference import resample_by_index, waveform_reference

from .base import Dataset, Frames, Recording, video_frames


class UBFCrPPG(Dataset):
    def recordings(self) -> List[Recording]:
        folders = [p for p in self.root.glob("subject*") if (p / "vid.avi").is_file()]
        folders.sort(key=lambda p: int(p.name[len("subject") :]))
        return [Recording(p.name, p.name, p) for p in folders]

    def frames(self, recording: Recording) -> Frames:
        for frame in video_frames(recording.source / "vid.avi"):
            yield frame, True

    def reference(self, recording: Recording, n_frames: int) -> Reference:
        series = np.loadtxt(recording.source / "ground_truth.txt")
        ppg = resample_by_index(series[0], n_frames)
        device = resample_by_index(series[1], n_frames)
        return Reference(
            waveform=lambda bounds, length_s: waveform_reference(ppg, bounds),
            n_waveform=n_frames,
            device=device,
            file_device=device,
        )
