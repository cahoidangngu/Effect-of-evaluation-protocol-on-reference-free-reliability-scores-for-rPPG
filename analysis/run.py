from __future__ import annotations

import warnings
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from core import cells, config, names

from .bootstrap import SubjectBootstrap, percentile_interval
from .comparisons import SCORE_ORDER, CellKey, CellResult, all_levels, score_cell, shift_tables

_TABLES: Dict[str, cells.DatasetTables] = {}
_BOOTSTRAPS: Dict[str, SubjectBootstrap] = {}


def _score(key: CellKey) -> Optional[CellResult]:
    dataset, reference, level, extractor = key
    return score_cell(_TABLES[dataset], _BOOTSTRAPS[dataset], reference, level, extractor)


def evaluate(tables_dir: Path, output: Path, scores_dir: Optional[Path] = None, workers: int = 8) -> pd.DataFrame:
    params = config.protocol()["evaluation"]
    datasets = config.present_datasets(tables_dir)
    extractors = config.extractor_names()
    for dataset in datasets:
        _TABLES[dataset] = cells.load_tables(tables_dir, dataset, scores_dir)
        _BOOTSTRAPS[dataset] = SubjectBootstrap(_TABLES[dataset].subjects, params["bootstrap_draws"], params["seed"])
    keys = [
        (dataset, reference, level, extractor)
        for dataset in datasets
        for reference in names.REFERENCES
        for level in all_levels()
        for extractor in extractors
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # fork so that the workers inherit the loaded tables
        with get_context("fork").Pool(workers) as pool:
            found = [result for result in pool.map(_score, keys, chunksize=1) if result]
    results = {(r.dataset, r.reference, r.level, r.extractor): r for r in found}
    individual, pairwise, excluded = shift_tables(results, datasets, extractors)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _auroc_table(found).to_csv(output / "auroc_cells.csv", index=False)
    individual.to_csv(output / "individual_shifts.csv", index=False)
    pairwise.to_csv(output / "pairwise_shifts.csv", index=False)
    excluded.to_csv(output / "excluded_cells.csv", index=False)
    print(
        f"cells {len(found)}, individual shifts {len(individual)}, comparisons {len(pairwise)}, "
        f"sign changes {int(pairwise.sign_change.sum())}, supported reversals {int(pairwise.supported_reversal.sum())}"
    )
    return pairwise


def _auroc_table(results: List[CellResult]) -> pd.DataFrame:
    percentiles = config.protocol()["evaluation"]["ci_percentiles"]
    levels = config.protocol()["levels"]
    records = []
    for result in results:
        if not result.auroc:
            continue
        for score in SCORE_ORDER:
            point, draws = result.auroc[score]
            low, high = percentile_interval(draws, percentiles)
            records.append(
                {
                    "dataset": result.dataset,
                    "reference": result.reference,
                    "factor": levels.get(result.level, "default"),
                    "level": result.level,
                    "extractor": result.extractor,
                    "n_windows": result.n_windows,
                    "n_errors": result.n_errors,
                    "score": score,
                    "auroc": point,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(records)
