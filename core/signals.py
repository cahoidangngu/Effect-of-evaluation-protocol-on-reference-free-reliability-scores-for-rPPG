from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np

from core import config


@dataclass
class Signals:
    subject_id: str
    video_id: str
    bvp: Dict[str, np.ndarray]


def file_name(video_id: str) -> str:
    return video_id.replace("/", "__") + ".npz"


def save(path: Path, signals: Signals) -> None:
    rows = config.extractor_names()
    lengths = [len(signals.bvp[name]) for name in rows]
    padded = np.full((len(rows), max(lengths)), np.nan)
    for i, name in enumerate(rows):
        padded[i, : lengths[i]] = signals.bvp[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        bvp_processed=padded,
        n_samples=np.asarray(lengths, np.int64),
        extractors=np.asarray(rows),
        fs=np.float64(config.protocol()["sampling_rate_hz"]),
        subject_id=np.asarray(signals.subject_id),
        video_id=np.asarray(signals.video_id),
        cap_s=np.int64(config.protocol()["analysis_span_seconds"]),
    )


def load(path: Path) -> Signals:
    with np.load(path) as z:
        rows, lengths, data = z["extractors"], z["n_samples"], z["bvp_processed"].astype(float)
        bvp = {str(name): data[i, : lengths[i]] for i, name in enumerate(rows)}
        return Signals(str(z["subject_id"]), str(z["video_id"]), bvp)
