from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core import cells, config, names

from .auroc import make_finite
from .bootstrap import SubjectBootstrap, percentile_interval, two_sided_p
from .multiple_testing import benjamini_hochberg

BASE_SCORES = ("composite", "snr", "n_sqi", "k_sqi", "frame_motion")
ADDED_SCORES = ("spectral_subset", "conformal_half_width")
SCORE_ORDER = BASE_SCORES + ADDED_SCORES
PAIRS = (
    ("composite", "snr"),
    ("spectral_subset", "snr"),
    ("n_sqi", "k_sqi"),
    ("n_sqi", "snr"),
    ("frame_motion", "snr"),
    ("n_sqi", "frame_motion"),
    ("spectral_subset", "composite"),
    ("conformal_half_width", "composite"),
)
DEVICE_REFERENCE = "device_reference@"
CellKey = Tuple[str, str, str, str]  # dataset, reference, level, extractor


@dataclass
class CellResult:
    dataset: str
    reference: str
    level: str
    extractor: str
    n_windows: int
    n_errors: int
    trained_on_target: bool = False
    auroc: Optional[Dict[str, Tuple[float, np.ndarray]]] = field(default=None)

    @property
    def too_few(self) -> bool:
        minimum = config.protocol()["evaluation"]["minimum_windows_per_class"]
        return self.n_errors < minimum or self.n_windows - self.n_errors < minimum


def all_levels() -> List[str]:
    return ["default", *config.protocol()["levels"]]


def score_cell(
    tables: cells.DatasetTables, bootstrap: SubjectBootstrap, reference: str, level: str, extractor: str
) -> Optional[CellResult]:
    if not cells.has_reference(tables.dataset, reference):
        return None
    if config.is_trained_on(extractor, tables.dataset):
        return None
    rows = cells.cell_rows(tables.table(level, extractor), reference, level)
    if len(rows) == 0:
        return None
    label = rows.label.to_numpy(int)
    subject = rows.subject_id.astype(str).to_numpy()
    result = CellResult(
        tables.dataset, reference, level, extractor, len(rows), int(label.sum()), bool(rows.trained_on_target.iloc[0])
    )
    if label.sum() == 0 or label.sum() == len(label) or len(set(subject)) < 2:
        return result
    result.auroc = {}
    draws = config.protocol()["evaluation"]["bootstrap_draws"]
    for score, values in cell_scores(rows, reference, level).items():
        if np.isfinite(values).any():
            result.auroc[score] = bootstrap.auroc(label, make_finite(values), subject)
        else:
            result.auroc[score] = (np.nan, np.full(draws, np.nan))
    return result


def cell_scores(rows: pd.DataFrame, reference: str, level: str) -> Dict[str, np.ndarray]:
    values = {
        "snr": -rows[f"snr_db__{cells.readout_of(level)}"].to_numpy(float),
        "n_sqi": rows.n_sqi.to_numpy(float),
        "k_sqi": rows.k_sqi.to_numpy(float),
    }
    for score in names.TRAINED_SCORES:
        values[score] = rows[f"{score}__{level}__{reference}"].to_numpy(float)
    return {score: values[score] for score in SCORE_ORDER}


@dataclass(frozen=True)
class Comparison:
    factor: str
    level: str
    reference: str
    base: Tuple[str, str]  # (reference, level)
    varied: Tuple[str, str]


def comparisons() -> List[Comparison]:
    levels = config.protocol()["levels"]
    found = []
    for reference in names.REFERENCES:
        for level, factor in levels.items():
            found.append(Comparison(factor, level, reference, (reference, "default"), (reference, level)))
    found.append(
        Comparison("reference", DEVICE_REFERENCE + "default", "device", ("waveform", "default"), ("device", "default"))
    )
    label_levels = ["default", *names.LABEL_LEVELS]
    for level in label_levels:
        found.append(
            Comparison(
                "reference_all_labels",
                DEVICE_REFERENCE + level,
                "device",
                ("waveform", level),
                ("device", level),
            )
        )
    return found


class PairFamilies:
    def __init__(self, results: Dict[CellKey, CellResult], extractors: List[str]) -> None:
        self.results = results
        self.extractors = extractors
        self.cache: Dict[Tuple[str, str, str, Tuple[str, str]], Dict[str, Dict[str, Any]]] = {}

    def get(self, dataset: str, reference: str, level: str, pair: Tuple[str, str]) -> Dict[str, Dict[str, Any]]:
        key = (dataset, reference, level, pair)
        if key not in self.cache:
            self.cache[key] = self._family(dataset, reference, level, pair)
        return self.cache[key]

    def _family(self, dataset: str, reference: str, level: str, pair: Tuple[str, str]) -> Dict[str, Dict[str, Any]]:
        params = config.protocol()["evaluation"]
        first, second = pair
        members = []
        for extractor in self.extractors:
            result = self.results.get((dataset, reference, level, extractor))
            if result is None or not result.auroc:
                continue
            difference = np.asarray(result.auroc[first][1], float) - np.asarray(result.auroc[second][1], float)
            low, high = percentile_interval(difference, params["ci_percentiles"])
            finite = difference[np.isfinite(difference)]
            members.append(
                {
                    "extractor": extractor,
                    "gap": result.auroc[first][0] - result.auroc[second][0],
                    "ci_low": low,
                    "ci_high": high,
                    "p": two_sided_p(finite) if len(finite) else np.nan,
                }
            )
        adjusted = benjamini_hochberg([member["p"] for member in members])
        for member, value in zip(members, adjusted):
            member["p_adjusted"] = float(value)
            rejected = bool(np.isfinite(value) and value <= params["fdr_q"])
            member["state"] = gap_state(
                member["ci_low"], member["ci_high"], rejected, member["gap"], params["equivalence_margin"]
            )
        return {member["extractor"]: member for member in members}


def gap_state(low: float, high: float, rejected: bool, gap: float, margin: float) -> str:
    if not (np.isfinite(low) and np.isfinite(high)):
        return "not_computable"
    if low > -margin and high < margin:
        return "equivalent"
    if rejected:
        return "better" if gap > 0 else "worse"
    return "undecided"


def shift_tables(
    results: Dict[CellKey, CellResult], datasets: List[str], extractors: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    individual: List[Dict[str, Any]] = []
    pairwise: List[Dict[str, Any]] = []
    excluded: List[Tuple[str, str, str, str, str, str]] = []
    families = PairFamilies(results, extractors)
    for dataset in datasets:
        for item in comparisons():
            if not cells.has_reference(dataset, item.reference):
                continue
            for extractor in extractors:
                if config.is_trained_on(extractor, dataset):
                    continue
                base = results.get((dataset, *item.base, extractor))
                varied = results.get((dataset, *item.varied, extractor))
                where = (dataset, item.reference, item.factor, item.level, extractor)
                if base is None or varied is None:
                    excluded.append((*where, "missing cell"))
                    continue
                if base.too_few or varied.too_few:
                    excluded.append((*where, "low_count"))
                    continue
                if not base.auroc or not varied.auroc:
                    excluded.append((*where, "AUROC not computable"))
                    continue
                row = dict(zip(("dataset", "reference", "factor", "level", "extractor"), where))
                individual += _individual_rows(row, base, varied, item.factor)
                if item.factor == "reference":
                    continue
                for pair in PAIRS:
                    record = _pairwise_row(row, base, varied, pair, families, item)
                    if record is None:
                        excluded.append((*where, f"AUROC is NaN ({pair[0]} - {pair[1]})"))
                    else:
                        pairwise.append(record)
    columns = ["dataset", "reference", "factor", "level", "extractor", "reason"]
    return pd.DataFrame(individual), pd.DataFrame(pairwise), pd.DataFrame(excluded, columns=columns)


def _individual_rows(row: Dict[str, str], base: CellResult, varied: CellResult, factor: str) -> List[Dict[str, Any]]:
    percentiles = config.protocol()["evaluation"]["ci_percentiles"]
    records = []
    for score in SCORE_ORDER:
        if score in ADDED_SCORES and factor == "reference":
            continue
        default, default_draws = base.auroc[score]
        value, value_draws = varied.auroc[score]
        low, high = percentile_interval(np.asarray(value_draws) - np.asarray(default_draws), percentiles)
        records.append(
            {
                **row,
                "score": score,
                "auroc_default": default,
                "auroc_variation": value,
                "delta_auroc": value - default,
                "delta_ci_low": low,
                "delta_ci_high": high,
                "n_error_default": base.n_errors,
                "n_nonerror_default": base.n_windows - base.n_errors,
                "n_error_variation": varied.n_errors,
                "n_nonerror_variation": varied.n_windows - varied.n_errors,
            }
        )
    return records


def _pairwise_row(
    row: Dict[str, str],
    base: CellResult,
    varied: CellResult,
    pair: Tuple[str, str],
    families: PairFamilies,
    item: Comparison,
) -> Optional[Dict[str, Any]]:
    first, second = pair
    default_gap = base.auroc[first][0] - base.auroc[second][0]
    varied_gap = varied.auroc[first][0] - varied.auroc[second][0]
    if np.isnan(default_gap) or np.isnan(varied_gap):
        return None
    before = families.get(row["dataset"], *item.base, pair)[row["extractor"]]
    after = families.get(row["dataset"], *item.varied, pair)[row["extractor"]]
    return {
        **row,
        "pair": f"{first} - {second}",
        "gap_default": default_gap,
        "gap_variation": varied_gap,
        "gap_change": varied_gap - default_gap,
        "sign_change": bool(default_gap * varied_gap < 0),
        "state_default": before["state"],
        "state_variation": after["state"],
        "supported_reversal": {before["state"], after["state"]} == {"better", "worse"},
        "variation_ci_low": after["ci_low"],
        "variation_ci_high": after["ci_high"],
        "variation_p_adjusted": after["p_adjusted"],
    }
