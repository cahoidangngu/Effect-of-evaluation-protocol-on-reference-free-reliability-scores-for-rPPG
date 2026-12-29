from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd

from core import config
from core.window_table import Reference
from heart_rate.reference import timed_waveform_reference

from .base import Dataset, Frames, Recording


@dataclass
class TimedSignals:
    frame_times: np.ndarray
    ppg_times: np.ndarray
    ppg: np.ndarray
    heart_rate: np.ndarray


def _column(table: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    for name in names:
        if name in table.columns:
            return pd.to_numeric(table[name], errors="coerce").to_numpy(float)
    raise KeyError(f"none of {list(names)} in {list(table.columns)}")


def read_timed_signals(folder: Path) -> TimedSignals:
    ppg_table = pd.read_csv(folder / "ppg.csv")
    frame_table = pd.read_csv(folder / "frame_timestamps.csv")
    frame_times = _column(frame_table, ("timestamp", "Timestamp", "time"))
    times = _column(ppg_table, ("Timestamp", "timestamp", "time"))
    values = _column(ppg_table, ("PPG", "BVP", "pulse"))
    rate = _column(ppg_table, ("HR", "heart_rate", "heart rate"))
    finite = np.isfinite(times) & np.isfinite(values) & np.isfinite(rate)
    frame_times = frame_times[np.isfinite(frame_times)]
    times, values, rate = times[finite], values[finite], rate[finite]
    if len(frame_times) < 10 or len(times) < 10:
        raise ValueError("not enough numeric samples in the timestamp files")
    frame_order, ppg_order = np.argsort(frame_times), np.argsort(times)
    return TimedSignals(frame_times[frame_order], times[ppg_order], values[ppg_order], rate[ppg_order])


class TSPR(Dataset):
    def _subjects(self) -> List[str]:
        listed = self.settings.get("subjects_file")
        if listed:
            return sorted(line.strip() for line in Path(listed).read_text().splitlines() if line.strip())
        return sorted({p.stem for c in self.settings["conditions"] for p in (self.root / c / "videos").glob("*.mkv")})

    def recordings(self) -> List[Recording]:
        subjects = self._subjects()
        pseudonyms = {code: f"S{i + 1:02d}" for i, code in enumerate(subjects)}
        return [
            Recording(f"{condition}_{pseudonyms[code]}", pseudonyms[code], self.root / condition / code, condition)
            for condition in sorted(self.settings["conditions"])
            for code in subjects
        ]

    def _grid(self, signals: TimedSignals) -> tuple:
        rate = config.protocol()["sampling_rate_hz"]
        start = max(signals.frame_times[0], signals.ppg_times[0])
        end = min(signals.frame_times[-1], signals.ppg_times[-1])
        if end - start < max(2.0, self.settings["minimum_frames"] / rate):
            raise ValueError("video and PPG timestamps do not overlap long enough")
        times = np.arange(start, end, 1.0 / rate, dtype=float)
        frame_times = signals.frame_times
        right = np.searchsorted(frame_times, times, side="left")
        left = np.maximum(right - 1, 0)
        right = np.minimum(right, len(frame_times) - 1)
        nearest = np.where(np.abs(frame_times[right] - times) < np.abs(frame_times[left] - times), right, left)
        return times, nearest

    def frames(self, recording: Recording) -> Frames:
        import cv2 

        _, nearest = self._grid(read_timed_signals(recording.source))
        wanted = np.bincount(nearest)
        video = recording.source.parent / "videos" / f"{recording.source.name}.mkv"
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV cannot read the video of {recording.video_id}")
        try:
            for index in range(len(wanted)):
                ok, frame = capture.read()
                if not ok:
                    return
                if wanted[index]:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    for repeat in range(wanted[index]):
                        yield rgb, repeat == 0
        finally:
            capture.release()

    def reference(self, recording: Recording, n_frames: int) -> Reference:
        signals = read_timed_signals(recording.source)
        times, _ = self._grid(signals)
        device = np.interp(times, signals.ppg_times, signals.heart_rate).astype(np.float32)[:n_frames]
        return Reference(
            waveform=lambda bounds, length_s: timed_waveform_reference(
                times, bounds, signals.ppg_times, signals.ppg, length_s
            ),
            n_waveform=len(device),
            device=device.astype(float),
        )
