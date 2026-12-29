from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from core import config, names

FLOAT_PRECISION = "round_trip"  # near-ties of some scores depend on the last digits


def read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(
        path,
        na_values=["NA"],
        dtype={"subject_id": str, "video_id": str},
        float_precision=FLOAT_PRECISION,
        **kwargs,
    )


def grid_of(level: str) -> str:
    return level if level in names.GRID_FILES else "default"


def readout_of(level: str) -> str:
    return level if level in names.READOUTS else grid_of(level)


@dataclass
class DatasetTables:
    dataset: str
    by_grid: Dict[str, Dict[str, pd.DataFrame]]

    @property
    def subjects(self) -> list:
        found: set = set()
        for tables in self.by_grid.values():
            for table in tables.values():
                found |= set(table.subject_id.unique())
        return sorted(found)

    def table(self, level: str, extractor: str) -> pd.DataFrame:
        return self.by_grid[grid_of(level)][extractor]


def load_tables(directory: Path, dataset: str, scores: Optional[Path] = None) -> DatasetTables:
    by_grid = {}
    for grid, suffix in names.GRID_FILES.items():
        table = names.to_internal(read_csv(Path(directory) / dataset / f"{dataset}_windows{suffix}.csv"), grid)
        if scores is not None:
            table = _replace_scores(table, Path(scores) / dataset / f"{dataset}_scores{suffix}.csv.gz")
        # a pretrained model is not evaluated on its own training dataset
        table = table[~table.extractor.map(lambda name: config.is_trained_on(name, dataset)).astype(bool)]
        by_grid[grid] = {name: part.reset_index(drop=True) for name, part in table.groupby("extractor")}
    return DatasetTables(dataset, by_grid)


def _replace_scores(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    keys = ["extractor", "video_id", "window_index"]
    trained = read_csv(path)
    columns = [c for c in trained.columns if c not in keys]
    merged = table.drop(columns=[c for c in columns if c in table.columns]).merge(trained, on=keys, how="left")
    if len(merged) != len(table):
        raise ValueError(f"{path}: scores do not match the windows one to one")
    return merged


def cell_rows(table: pd.DataFrame, reference: str, level: str) -> pd.DataFrame:
    label = table[f"label__{level}__{reference}"]
    keep = label.notna()
    if level not in names.READOUTS:
        keep &= table[f"in_cell_{reference}"] == 1
    rows = table[keep].reset_index(drop=True)
    return rows.assign(label=label[keep].to_numpy().astype(int))


def has_reference(dataset: str, reference: str) -> bool:
    if reference == "waveform":
        return True
    ids = {config.dataset_name(i): i for i in config.DATASET_IDS}
    return bool(config.datasets()[ids[dataset]]["device_reference"])


def largest_difference(old: np.ndarray, new: np.ndarray) -> float:
    different = old != new
    return float(np.abs(old[different] - new[different]).max()) if different.any() else 0.0
