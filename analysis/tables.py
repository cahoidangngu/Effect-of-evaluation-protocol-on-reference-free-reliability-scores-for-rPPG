from __future__ import annotations

from pathlib import Path

import pandas as pd

from core import cells, config

from . import descriptive, reversals


def make_tables(tables_dir: Path, output: Path) -> None:
    output = Path(output)
    datasets = config.present_datasets(tables_dir)
    tables = {name: cells.load_tables(tables_dir, name) for name in datasets}
    windows = {name: descriptive.reference_windows(tables_dir, tables[name]) for name in datasets}
    results = {
        "task_difficulty": descriptive.task_difficulty(windows),
        "reference_agreement": descriptive.reference_agreement(windows),
        "reference_label_flips": descriptive.reference_label_flips(windows),
        "error_threshold_points": descriptive.error_threshold_points(windows),
        "label_changes": descriptive.label_changes(tables, windows, tables_dir),
        "error_rates": descriptive.error_rates(tables),
        "reversals": reversals.reversal_table(pd.read_csv(output / "pairwise_shifts.csv")),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print("tables written:", ", ".join(results))
