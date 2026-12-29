from __future__ import annotations

from multiprocessing.pool import Pool
from pathlib import Path
from typing import List, Optional

import pandas as pd

from core import names, signals, window_table
from datasets.base import Dataset
from heart_rate.alternatives import READOUTS

PUBLIC = ("PURE", "UBFC-rPPG")


def _readouts(elgendi: bool) -> List[str]:
    return [name for name in READOUTS if elgendi or name != "elgendi_peaks"]


def _recording_tables(job: tuple) -> tuple:
    from extraction.motion_features import motion_features

    dataset, recording, path, readouts = job
    values = signals.load(path)
    motion = motion_features(dataset.frames(recording))
    reference = dataset.reference(recording, len(motion["TI"]))
    tables = {
        grid: window_table.recording_table(values, grid, reference, motion, dataset.settings, readouts)
        for grid in names.GRID_FILES
    }
    windows = None if reference.file_device is None else window_table.reference_windows(values, reference)
    return tables, windows


def _selected(dataset: Dataset, signal_dir: Path, only: Optional[List[str]], readouts: List[str]) -> List[tuple]:
    jobs = []
    for recording in dataset.recordings():
        if only and recording.video_id not in only:
            continue
        path = Path(signal_dir) / dataset.name / signals.file_name(recording.video_id)
        if not path.exists():
            raise FileNotFoundError(f"run step 1 first: no signals of {recording.video_id}")
        jobs.append((dataset, recording, path, readouts))
    return jobs


def build_dataset(
    dataset: Dataset,
    signal_dir: Path,
    output: Path,
    pool: Pool,
    only: Optional[List[str]] = None,
    elgendi: bool = True,
) -> None:
    results = pool.map(_recording_tables, _selected(dataset, signal_dir, only, _readouts(elgendi)), chunksize=1)
    folder = Path(output) / dataset.name
    folder.mkdir(parents=True, exist_ok=True)
    has_device = bool(dataset.settings["device_reference"])
    for grid, suffix in names.GRID_FILES.items():
        table = pd.concat([tables[grid] for tables, _ in results], ignore_index=True)
        if dataset.name in PUBLIC:
            table = window_table.common_windows(table, grid)
        table = window_table.order(table[table.usable_reference].reset_index(drop=True))
        table = window_table.add_labels(table, grid, has_device)
        table = window_table.finish(table, grid, dataset.name)
        _write(table, folder / f"{dataset.name}_windows{suffix}.csv")
    if dataset.name in PUBLIC:
        windows = window_table.order(pd.concat([w for _, w in results], ignore_index=True))
        _write(names.to_file(windows, "default"), folder / f"{dataset.name}_reference_windows.csv")


def _write(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, na_rep="NA", float_format="%.17g")
