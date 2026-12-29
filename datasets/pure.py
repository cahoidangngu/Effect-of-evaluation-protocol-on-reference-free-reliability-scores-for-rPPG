from __future__ import annotations

import json
import re
from typing import List

import numpy as np

from core.window_table import Reference
from heart_rate.reference import resample_by_index, timed_waveform_reference

from .base import Dataset, Frames, Recording

SESSION = re.compile(r"\d{2}-\d{2}")


class PURE(Dataset):
    def recordings(self) -> List[Recording]:
        folders = sorted(p for p in self.root.iterdir() if p.is_dir() and SESSION.fullmatch(p.name))
        return [Recording(p.name, p.name.split("-")[0], p) for p in folders]

    def frames(self, recording: Recording) -> Frames:
        import cv2  # only needed to read video

        for image in sorted(recording.source.glob("*.png")):
            yield cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB), True

    def reference(self, recording: Recording, n_frames: int) -> Reference:
        record = json.loads((recording.source.parent / f"{recording.source.name}.json").read_text())
        package = record["/FullPackage"]
        ppg = np.array([e["Value"]["waveform"] for e in package], float)
        pulse = np.array([e["Value"]["pulseRate"] for e in package], float)
        pulse_times = np.array([e["Timestamp"] for e in package], float)
        image_times = np.array([e["Timestamp"] for e in record["/Image"]], float)[:n_frames]
        return Reference(
            # timestamps are in nanoseconds; the waveform keeps its own sampling rate (60 Hz)
            waveform=lambda bounds, length_s: timed_waveform_reference(
                image_times / 1e9, bounds, pulse_times / 1e9, ppg, length_s
            ),
            n_waveform=n_frames,
            device=np.interp(image_times, pulse_times, pulse),
            file_device=resample_by_index(pulse, n_frames),
        )
