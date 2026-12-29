from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core import config, names
from core.labels import label_for_level
from core.signals import Signals
from core.window_values import signal_rows
from core.windows import grid_length_step
from heart_rate.reference import in_reference_range
from scores.frame_motion import MOTION_NAMES, window_motion

Bounds = Sequence[Tuple[int, int]]


@dataclass
class Reference:
    waveform: Callable[[Bounds, float], List[float]]
    n_waveform: int
    device: Optional[np.ndarray] = None
    file_device: Optional[np.ndarray] = None
    ppg: Optional[np.ndarray] = None

    @property
    def n_usable(self) -> int:
        return self.n_waveform if self.device is None else min(self.n_waveform, len(self.device))


def _longest_flat(x: np.ndarray) -> int:
    if len(x) == 0:
        return 0
    change = np.r_[True, np.diff(x) != 0, True]
    return int(np.max(np.diff(np.flatnonzero(change))))


def _usable_reference(reference: Reference, start: int, end: int, limits: Mapping) -> bool:
    if "window_end_limit_frames" not in limits:
        return True
    segment = reference.ppg[start:end]
    if end > limits["window_end_limit_frames"] or np.isnan(segment).any():
        return False
    return _longest_flat(segment) < limits["maximum_flat_reference_samples"]


def recording_table(
    signals: Signals,
    grid: str,
    reference: Reference,
    motion: Optional[dict],
    limits: Mapping,
    readouts: Sequence[str],
) -> pd.DataFrame:
    n_samples = {name: min(len(bvp), reference.n_usable) for name, bvp in signals.bvp.items()}
    table, bounds = signal_rows(signals, grid, n_samples, readouts)
    if table.empty:
        return table
    length_s, _ = grid_length_step(grid)
    unique = sorted(set(bounds))
    waveform = dict(zip(unique, reference.waveform(unique, float(length_s))))
    extra = []
    for start, end in bounds:
        row = {
            "hr_reference_waveform": float(waveform[(start, end)]),
            "hr_reference_device": float("nan"),
            "reference_ok_device": False,
            "usable_reference": _usable_reference(reference, start, end, limits),
            **window_motion(motion, start, end),
        }
        if reference.device is not None:
            device = reference.device[start:end]
            row["hr_reference_device"] = float(np.mean(device))
            row["reference_ok_device"] = in_reference_range(device)
        row["reference_ok_waveform"] = in_reference_range(row["hr_reference_waveform"])
        extra.append(row)
    table = pd.concat([table, pd.DataFrame(extra)], axis=1)
    return table.rename(columns={name: f"feat_{name}" for name in MOTION_NAMES})


def reference_windows(signals: Signals, reference: Reference) -> pd.DataFrame:
    n_samples = {name: min(len(bvp), reference.n_waveform) for name, bvp in signals.bvp.items()}
    table, bounds = signal_rows(signals, "default", n_samples, [])
    length_s, _ = grid_length_step("default")
    table["hr_reference_waveform"] = reference.waveform(bounds, float(length_s))
    table["hr_reference_device"] = [float(np.mean(reference.file_device[s:e])) for s, e in bounds]
    columns = ["subject_id", "video_id", "extractor", "window_index"]
    columns += ["hr_reference_waveform", "hr_reference_device", "hr_estimate__default"]
    return table.loc[np.isfinite(table.hr_estimate__default), columns]


def common_windows(table: pd.DataFrame, grid: str) -> pd.DataFrame:
    finite = np.isfinite(table[f"hr_estimate__{grid}"].to_numpy(float))
    keys = ["video_id", "window_index"]
    count = table[finite].groupby(keys).extractor.nunique()
    complete = count[count == len(config.extractors())].index
    return table[pd.MultiIndex.from_frame(table[keys]).isin(complete)].reset_index(drop=True)


def _level_label(table: pd.DataFrame, level: str, reference: str, readout: str) -> np.ndarray:
    hr = table[f"hr_estimate__{readout}"].to_numpy(float)
    truth = table[f"hr_reference_{reference}"].to_numpy(float)
    needed = ["n_sqi", "k_sqi", *[f"feat_{name}" for name in MOTION_NAMES]]
    valid = np.isfinite(hr) & np.isfinite(truth) & np.isfinite(table[f"snr_db__{readout}"].to_numpy(float))
    valid &= np.isfinite(table[needed].to_numpy(float)).all(axis=1)
    if level == "after_babac":
        valid &= table[f"reference_ok_{reference}"].to_numpy(bool)
    label = label_for_level(level, np.abs(hr - truth), truth, config.protocol()["labels"])
    return np.where(valid, label, np.nan)


def add_labels(table: pd.DataFrame, grid: str, has_device: bool) -> pd.DataFrame:
    table = table.reset_index(drop=True)
    references = list(names.REFERENCES)
    added: Dict[str, np.ndarray] = {}
    levels = {grid: grid}
    if grid == "default":
        levels.update({level: "default" for level in names.LABEL_LEVELS})
        levels.update({level: level for level in names.READOUTS})
    for reference in references:
        available = reference == "waveform" or has_device
        for level, readout in levels.items():
            values = _level_label(table, level, reference, readout) if available else np.full(len(table), np.nan)
            added[f"label__{level}__{reference}"] = values
        added[f"in_cell_{reference}"] = np.isfinite(added[f"label__{grid}__{reference}"]).astype(int)
    estimate = table[f"hr_estimate__{grid}"]
    for reference, column in (("waveform", "abs_error_waveform"), ("device", "abs_error_device")):
        added[column] = (estimate - table[f"hr_reference_{reference}"]).abs().to_numpy()
    error = added["abs_error_waveform"]
    if grid in ("after_babac", "after_arevalillo"):
        if grid == "after_babac":
            dropped = ~table.reference_ok_waveform.to_numpy(bool)
        else:
            params = config.protocol()["labels"]
            dropped = np.isnan(label_for_level(grid, np.nan_to_num(error), error, params))
        added["excluded_by_variation"] = (np.isfinite(error) & dropped).astype(int)
    return table.assign(**added)


def finish(table: pd.DataFrame, grid: str, dataset: str) -> pd.DataFrame:
    table = table.drop(columns=[c for c in table.columns if c.startswith(("reference_ok_", "usable_"))])
    table = table.assign(
        dataset=dataset, trained_on_target=[config.is_trained_on(name, dataset) for name in table.extractor]
    )
    lead = ["dataset", "subject_id", "video_id", "extractor", "trained_on_target", "window_index"]
    table = table[lead + [c for c in table.columns if c not in lead]]
    return names.to_file(table, grid)


def order(table: pd.DataFrame) -> pd.DataFrame:
    return table.sort_values(["extractor", "video_id", "window_index"], kind="mergesort").reset_index(drop=True)
