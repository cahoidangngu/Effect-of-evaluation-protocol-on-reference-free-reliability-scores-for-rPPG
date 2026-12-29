from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from core import cells, config, names
from core.labels import label_for_level

from .bootstrap import SubjectBootstrap, percentile_interval

ReferenceWindows = Dict[str, pd.DataFrame]
RATE_ROWS = [
    ("Default", "default"),
    ("Uninterpolated spectral peak", "uninterpolated_peak"),
    ("Welch spectral peak", "welch_peak"),
    ("Unconstrained peak detection", "unconstrained_peaks"),
    ("Elgendi peak detection", "elgendi_peaks"),
    ("6 s", "window_6s"),
    ("8 s", "window_8s"),
    ("12 s", "window_12s"),
    ("After Babac et al.", "after_babac"),
    ("After Arevalillo-Herraez et al.", "after_arevalillo"),
]


def _default_threshold() -> float:
    return config.protocol()["labels"]["default_threshold_bpm"]


def _too_few(n_errors: int, n_windows: int) -> bool:
    minimum = config.protocol()["evaluation"]["minimum_windows_per_class"]
    return n_errors < minimum or n_windows - n_errors < minimum


def reference_windows(directory: Path, tables: cells.DatasetTables) -> pd.DataFrame:
    dataset = tables.dataset
    default = pd.concat(tables.by_grid["default"].values(), ignore_index=True)
    path = Path(directory) / dataset / f"{dataset}_reference_windows.csv"
    if path.exists():
        windows = names.to_internal(cells.read_csv(path), "default")
    else:
        columns = ["subject_id", "video_id", "extractor", "window_index", "hr_estimate__default"]
        windows = default[columns + ["hr_reference_waveform", "hr_reference_device"]].copy()
    trained = default.drop_duplicates("extractor").set_index("extractor").trained_on_target
    windows = windows[windows.extractor.isin(trained.index)].copy()
    windows["trained_on_target"] = windows.extractor.map(trained).astype(bool)
    for reference in names.REFERENCES:
        difference = windows.hr_estimate__default - windows[f"hr_reference_{reference}"]
        windows[f"abs_error_{reference}"] = difference.abs()
    return windows


def task_difficulty(windows: ReferenceWindows) -> pd.DataFrame:
    records = []
    for dataset, table in windows.items():
        for reference in names.REFERENCES:
            if not cells.has_reference(dataset, reference):
                continue
            for extractor, group in table.groupby("extractor"):
                error = group[f"abs_error_{reference}"].dropna()
                records.append(
                    {
                        "dataset": dataset,
                        "reference": reference,
                        "extractor": extractor,
                        "trained_on_target": bool(group.trained_on_target.iloc[0]),
                        "n_windows": len(error),
                        "n_errors": int((error >= _default_threshold()).sum()),
                        "mae_bpm": float(error.mean()),
                    }
                )
    return pd.DataFrame(records)


def _bootstrap(subjects: np.ndarray) -> SubjectBootstrap:
    params = config.protocol()["evaluation"]
    return SubjectBootstrap(subjects, params["bootstrap_draws"], params["seed"])


def _percentage(boot: SubjectBootstrap, flags: np.ndarray, subject: np.ndarray) -> tuple:
    point, draws = boot.ratio(flags.astype(float), np.ones(len(flags)), subject)
    low, high = percentile_interval(draws, config.protocol()["evaluation"]["ci_percentiles"])
    return 100 * point, 100 * low, 100 * high


def reference_agreement(windows: ReferenceWindows) -> pd.DataFrame:
    records = []
    for dataset, table in windows.items():
        if not cells.has_reference(dataset, "device"):
            continue
        unique = table.drop_duplicates(["video_id", "window_index"])
        unique = unique[unique.hr_reference_waveform.notna()]
        gap = (unique.hr_reference_device - unique.hr_reference_waveform).abs().to_numpy()
        differs = gap >= _default_threshold()
        share, low, high = _percentage(_bootstrap(table.subject_id.unique()), differs, unique.subject_id.to_numpy())
        records.append(
            {
                "dataset": dataset,
                "n_windows": len(unique),
                "n_differ": int(differs.sum()),
                "pct_differ": share,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(records)


def reference_label_flips(windows: ReferenceWindows) -> pd.DataFrame:
    records = []
    for dataset, table in windows.items():
        if not cells.has_reference(dataset, "device"):
            continue
        boot = _bootstrap(table.subject_id.unique())
        for extractor, group in table.groupby("extractor"):
            device = (group.abs_error_device >= _default_threshold()).to_numpy()
            waveform = (group.abs_error_waveform >= _default_threshold()).to_numpy()
            subject = group.subject_id.to_numpy()
            record = {
                "dataset": dataset,
                "extractor": extractor,
                "n_windows": len(group),
                "trained_on_target": bool(group.trained_on_target.iloc[0]),
            }
            changes = {
                "changed": device != waveform,
                "to_error": device & ~waveform,  # non-error (waveform) -> error (device)
                "to_nonerror": ~device & waveform,
            }
            for name, flags in changes.items():
                share, low, high = _percentage(boot, flags, subject)
                record.update(
                    {
                        f"n_{name}": int(flags.sum()),
                        f"pct_{name}": share,
                        f"{name}_ci_low": low,
                        f"{name}_ci_high": high,
                    }
                )
            record["low_count"] = _too_few(int(device.sum()), len(group))
            records.append(record)
    return pd.DataFrame(records)


def error_threshold_points(windows: ReferenceWindows) -> pd.DataFrame:
    params = config.protocol()["labels"]
    thresholds = sorted([*params["thresholds_bpm"].values(), params["default_threshold_bpm"]])
    records = []
    for dataset, table in windows.items():
        for reference in names.REFERENCES:
            if not cells.has_reference(dataset, reference):
                continue
            for extractor, group in table.groupby("extractor"):
                error = group[f"abs_error_{reference}"].dropna().to_numpy()
                record = {
                    "dataset": dataset,
                    "reference": reference,
                    "extractor": extractor,
                    "trained_on_target": bool(group.trained_on_target.iloc[0]),
                    "n_windows": len(error),
                }
                for threshold in thresholds:
                    record[f"pct_below_{threshold}"] = 100 * float((error < threshold).mean())
                records.append(record)
    return pd.DataFrame(records)


def _labels_of_cell(rows: pd.DataFrame, reference: str, levels: List[str], windows: pd.DataFrame) -> dict:
    if reference == "device" and windows is not None:
        # the device series of the reference-window files (aligned by sample index) defines these labels
        keys = ["extractor", "video_id", "window_index"]
        matched = rows[keys].merge(windows, on=keys, how="left")
        estimate = matched.hr_estimate__default.to_numpy(float)
        device = matched.hr_reference_device.to_numpy(float)
        params = config.protocol()["labels"]
        error = np.abs(estimate - device)
        return {level: label_for_level(level, error, device, params) for level in levels}
    return {level: rows[f"label__{level}__{reference}"].to_numpy(float) for level in levels}


def label_changes(tables: Dict[str, cells.DatasetTables], windows: ReferenceWindows, directory: Path) -> pd.DataFrame:
    variations = list(names.LABEL_LEVELS)
    records = []
    for dataset, data in tables.items():
        has_file = (Path(directory) / dataset / f"{dataset}_reference_windows.csv").exists()
        for reference in names.REFERENCES:
            if not cells.has_reference(dataset, reference):
                continue
            per_extractor = []
            for extractor, table in sorted(data.by_grid["default"].items()):
                rows = table[table[f"in_cell_{reference}"] == 1]
                labels = _labels_of_cell(
                    rows, reference, ["default", *variations], windows[dataset] if has_file else None
                )
                per_extractor.append(_change_shares(extractor, rows, labels, variations))
            per_extractor = pd.DataFrame(per_extractor)
            for level in variations:
                eligible = per_extractor[~per_extractor.trained & ~per_extractor[level + "_low"]]
                records.append(
                    {
                        "dataset": dataset,
                        "reference": reference,
                        "level": level,
                        "kind": "removed" if level.startswith("exclude_") else "changed",
                        "median_pct": float(eligible[level].median()),
                        "min_pct": float(eligible[level].min()),
                        "max_pct": float(eligible[level].max()),
                        "n_eligible": len(eligible),
                        "n_trained_on_target": int(per_extractor.trained.sum()),
                        "n_low_count": int((~per_extractor.trained & per_extractor[level + "_low"]).sum()),
                    }
                )
    return pd.DataFrame(records)


def _change_shares(extractor: str, rows: pd.DataFrame, labels: dict, variations: List[str]) -> dict:
    default = labels["default"]
    n_windows, n_default = len(rows), int(np.nansum(default))
    record = {"extractor": extractor, "trained": bool(rows.trained_on_target.iloc[0])}
    for level in variations:
        label = labels[level]
        kept = np.isfinite(label)
        if level.startswith("exclude_"):
            record[level] = 100 * (1 - kept.sum() / n_windows)
            level_low = _too_few(int(np.nansum(label)), int(kept.sum()))
        else:
            record[level] = 100 * float((label != default).sum()) / n_windows
            level_low = _too_few(int(label.sum()), n_windows)
        record[level + "_low"] = _too_few(n_default, n_windows) or level_low
    return record


def error_rates(tables: Dict[str, cells.DatasetTables]) -> pd.DataFrame:
    records = []
    for dataset, data in tables.items():
        default = {
            extractor: table[table.in_cell_waveform == 1]["label__default__waveform"].dropna()
            for extractor, table in sorted(data.by_grid["default"].items())
        }
        trained = {name: bool(table.trained_on_target.iloc[0]) for name, table in data.by_grid["default"].items()}
        for variation, level in RATE_ROWS:
            if level == "default":
                labels = default
            else:
                labels = {name: data.table(level, name)[f"label__{level}__waveform"].dropna() for name in default}
            rates = [
                float(labels[name].mean())
                for name in default
                if not trained[name]
                and not _too_few(int(default[name].sum()), len(default[name]))
                and not _too_few(int(labels[name].sum()), len(labels[name]))
            ]
            records.append(
                {
                    "dataset": dataset,
                    "variation": variation,
                    "level": level,
                    "n_extractors": len(rates),
                    "median_error_rate_pct": 100 * float(np.median(rates)),
                }
            )
    return pd.DataFrame(records)
