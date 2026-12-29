from __future__ import annotations

from multiprocessing.pool import Pool
from pathlib import Path

import pandas as pd

from core import cells, names

from .training import KEYS, levels_of_grid, score_level


def _job(job: tuple) -> pd.DataFrame:
    table, level, reference = job
    return score_level(table, level, reference)


def retrain_dataset(tables_dir: Path, dataset: str, output: Path, pool: Pool) -> None:
    data = cells.load_tables(tables_dir, dataset)
    folder = Path(output) / dataset
    folder.mkdir(parents=True, exist_ok=True)
    references = [r for r in names.REFERENCES if cells.has_reference(dataset, r)]
    for grid, suffix in names.GRID_FILES.items():
        jobs = [
            (table, level, reference)
            for table in data.by_grid[grid].values()
            for level in levels_of_grid(grid)
            for reference in references
        ]
        parts = pool.map(_job, jobs, chunksize=1)
        keys = pd.concat([t[KEYS] for t in data.by_grid[grid].values()], ignore_index=True)
        columns: dict = {}
        for (_, level, reference), part in zip(jobs, parts):
            columns.setdefault((level, reference), []).append(part)
        for pieces in columns.values():
            keys = keys.merge(pd.concat(pieces, ignore_index=True), on=KEYS, how="left")
        keys.to_csv(folder / f"{dataset}_scores{suffix}.csv.gz", index=False, na_rep="NA", float_format="%.17g")
