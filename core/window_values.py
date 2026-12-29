from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

from core import config
from core.signals import Signals
from core.windows import grid_length_step, window_bounds
from heart_rate.alternatives import GRID_READOUTS, READOUTS
from heart_rate.default import default_heart_rate
from scores.features import FEATURE_NAMES, window_features
from scores.snr import snr_db
from scores.sqi import signal_quality


def _window_row(segment: np.ndarray, grid: str, readouts: Iterable[str]) -> dict:
    estimate = GRID_READOUTS.get(grid, default_heart_rate)(segment)
    row = {f"hr_estimate__{grid}": estimate, f"snr_db__{grid}": snr_db(segment, estimate)}
    if grid == "default":
        for name, readout in READOUTS.items():
            alternative = readout(segment) if name in readouts else float("nan")
            row[f"hr_estimate__{name}"] = alternative
            row[f"snr_db__{name}"] = snr_db(segment, alternative)
    length_s, _ = grid_length_step(grid)
    minimum = int(length_s * config.protocol()["sampling_rate_hz"])
    row["n_sqi"], row["k_sqi"] = signal_quality(segment, minimum)
    return row


def signal_rows(
    signals: Signals, grid: str, n_samples: dict, readouts: Iterable[str]
) -> Tuple[pd.DataFrame, List[Tuple[int, int]]]:
    rows, all_bounds = [], []
    length_s, step_s = grid_length_step(grid)
    for extractor, bvp in signals.bvp.items():
        n = n_samples[extractor]
        bounds = window_bounds(grid, n)
        if not bounds:
            continue
        # trajectory features compare each window with all windows, also those past the analysis span
        features = window_features(bvp, window_bounds(grid, n, capped=False))
        for w, (start, end) in enumerate(bounds):
            row = {
                "subject_id": signals.subject_id,
                "video_id": signals.video_id,
                "extractor": extractor,
                "window_index": w,
                "t_start_s": w * step_s,
                "t_end_s": w * step_s + length_s,
                **_window_row(bvp[start:end], grid, readouts),
                **{f"feat_{name}": features[w][name] for name in FEATURE_NAMES},
            }
            rows.append(row)
            all_bounds.append((start, end))
    return pd.DataFrame(rows), all_bounds
