from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from core import config, names

from .common import FONT, plt, save

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # isort: skip

SCORES = [
    "composite",
    "spectral_subset",
    "conformal_half_width",
    "snr",
    "n_sqi",
    "k_sqi",
    "frame_motion",
]
BASE = ["composite", "snr", "n_sqi", "k_sqi", "frame_motion"]
PAIRS = [(a, b) for i, a in enumerate(BASE) for b in BASE[i + 1 :]] + [
    ("spectral_subset", "composite"),
    ("spectral_subset", "snr"),
    ("conformal_half_width", "composite"),
]
# (column group, column label, factor, level, reference of the labels)
COLUMNS = [
    ("Reference", "Device", "reference_all_labels", "device_reference@default", "device"),
    ("Error labelling", "k = 3", "threshold", "threshold_3", "waveform"),
    ("Error labelling", "k = 8", "threshold", "threshold_8", "waveform"),
    ("Error labelling", "k = 10", "threshold", "threshold_10", "waveform"),
    ("Error labelling", "AAMI", "aami", "aami", "waveform"),
    ("Error labelling", "(2, 6)", "borderline_exclusion", "exclude_2_6", "waveform"),
    ("Error labelling", "(3, 7)", "borderline_exclusion", "exclude_3_7", "waveform"),
    ("Error labelling", "(3, 10)", "borderline_exclusion", "exclude_3_10", "waveform"),
    ("HR estimation", "Uninterp.", "heart_rate_readout", "uninterpolated_peak", "waveform"),
    ("HR estimation", "Welch", "heart_rate_readout", "welch_peak", "waveform"),
    ("HR estimation", "Peak det.", "heart_rate_readout", "unconstrained_peaks", "waveform"),
    ("HR estimation", "Elgendi", "heart_rate_readout", "elgendi_peaks", "waveform"),
    ("Windowing", "6 s", "window_length", "window_6s", "waveform"),
    ("Windowing", "8 s", "window_length", "window_8s", "waveform"),
    ("Windowing", "12 s", "window_length", "window_12s", "waveform"),
    ("Published", "Babac", "published_variation", "after_babac", "waveform"),
    ("Published", "Arevalillo", "published_variation", "after_arevalillo", "waveform"),
]
GROUPS = [column[0] for column in COLUMNS]
LABELS = [column[1] for column in COLUMNS]

COLOURS = LinearSegmentedColormap.from_list("diverging", ["#123f78", "#257de0", "#efefef", "#ec4647", "#8f1d1e"])
LIMIT = 0.15
NORM = TwoSlopeNorm(0, -LIMIT, LIMIT)
TICKS = [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]
WHITE_TEXT_ABOVE = 0.09
NEGATIVE, POSITIVE = "#123f78", "#8f1d1e"


def median_shifts(individual: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    individual_cells, pairwise_cells = [], []
    for identifier in config.DATASET_IDS:
        dataset = config.dataset_name(identifier)
        for group, label, factor, level, reference in COLUMNS:
            rows = individual[
                (individual.factor == factor)
                & (individual.level == level)
                & (individual.reference == reference)
                & (individual.dataset == dataset)
            ]
            if rows.empty:
                continue
            wide = rows.pivot(index="extractor", columns="score", values=["auroc_default", "auroc_variation"])
            default, variation = wide["auroc_default"], wide["auroc_variation"]
            cell = {"dataset": dataset, "group": group, "column": label}
            for score in SCORES:
                if score not in default:
                    continue
                delta = (variation[score] - default[score]).dropna()
                individual_cells.append({**cell, "score": score, "n": len(delta), "value": np.median(delta)})
            for first, second in PAIRS:
                gap_default = default[first] - default[second]
                gap_variation = variation[first] - variation[second]
                both = gap_default.notna() & gap_variation.notna()
                pairwise_cells.append(
                    {
                        **cell,
                        "pair": f"{first} - {second}",
                        "n": int(both.sum()),
                        "value": np.median((gap_variation - gap_default)[both]),
                    }
                )
    return pd.DataFrame(individual_cells), pd.DataFrame(pairwise_cells)


def _signed(value: float) -> str:
    rounded = round(value, 2)
    return "0.00" if rounded == 0 else ("+" if rounded > 0 else "−") + f"{abs(rounded):.2f}"


def _matrix(cells: pd.DataFrame, key: str, rows: list, dataset: str) -> np.ndarray:
    matrix = np.full((len(rows), len(COLUMNS)), np.nan)
    for i, row in enumerate(rows):
        for j, label in enumerate(LABELS):
            found = cells[(cells.dataset == dataset) & (cells[key] == row) & (cells.column == label)]
            if len(found):
                matrix[i, j] = found.iloc[0].value
    return matrix


def _draw_values(ax: plt.Axes, matrix: np.ndarray, font_size: float) -> None:
    for (i, j), value in np.ndenumerate(matrix):
        if np.isnan(value):
            ax.add_patch(
                plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor="#bdbdbd", hatch="////", lw=0)
            )
            box = dict(boxstyle="square,pad=0.1", fc="white", ec="none")
            ax.text(j, i, "NA", ha="center", va="center", fontsize=6, color="#6b6b6b", bbox=box)
        else:
            colour = "white" if abs(value) > WHITE_TEXT_ABOVE else "#1a1a1a"
            ax.text(j, i, _signed(value), ha="center", va="center", fontsize=font_size, color=colour)


def _group_starts() -> list:
    return [0] + [j for j in range(1, len(COLUMNS)) if GROUPS[j] != GROUPS[j - 1]] + [len(COLUMNS)]


def _style_panel(ax: plt.Axes, row_labels: list, label_size: float, bottom_panel: bool) -> None:
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=label_size)
    ax.set_xticks(range(len(COLUMNS)))
    if bottom_panel:
        ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=7)
    else:
        ax.set_xticklabels([])
    ax.set_xticks(np.arange(-0.5, len(COLUMNS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels)), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="both", length=0)
    for start in _group_starts()[1:-1]:
        ax.axvline(start - 0.5, color="white", lw=3)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _horizontal_bar(fig: plt.Figure, label: str, arrows: tuple) -> None:
    axis = fig.add_axes([0.30, 0.045, 0.45, 0.013])
    mappable = plt.cm.ScalarMappable(norm=NORM, cmap=COLOURS)
    bar = fig.colorbar(mappable, cax=axis, orientation="horizontal", extend="both", ticks=TICKS)
    bar.set_label(label, fontsize=7.5)
    bar.ax.tick_params(labelsize=6.5)
    y = axis.get_position().y1 + 0.008
    fig.text(0.30, y, arrows[0], ha="left", fontsize=6.5, color=NEGATIVE)
    fig.text(0.75, y, arrows[1], ha="right", fontsize=6.5, color=POSITIVE)


def _vertical_bar(fig: plt.Figure, axes: np.ndarray, right: float, label: str, arrows: tuple) -> None:
    y0, y1 = axes[-1].get_position().y0, axes[0].get_position().y1
    height, centre = 0.5 * (y1 - y0), 0.5 * (y0 + y1)
    axis = fig.add_axes([right + 0.025, centre - height / 2, 0.016, height])
    mappable = plt.cm.ScalarMappable(norm=NORM, cmap=COLOURS)
    bar = fig.colorbar(mappable, cax=axis, orientation="vertical", extend="both", ticks=TICKS)
    bar.set_label(label, fontsize=7.5, labelpad=4)
    bar.ax.tick_params(labelsize=6.5)
    x = right + 0.012
    text = dict(ha="left", fontsize=6.5, linespacing=1.15)
    fig.text(x, centre + height / 2 + 0.022, arrows[1], va="bottom", color=POSITIVE, **text)
    fig.text(x, centre - height / 2 - 0.022, arrows[0], va="top", color=NEGATIVE, **text)


def _panels(cells: pd.DataFrame, key: str, rows: list, row_labels: list, size: tuple, font: float, label_size: float):
    datasets = [d for d in (config.dataset_name(i) for i in config.DATASET_IDS) if d in set(cells.dataset)]
    fig, axes = plt.subplots(len(datasets), 1, figsize=size, gridspec_kw=dict(hspace=0.2), squeeze=False)
    axes = axes[:, 0]
    for k, (ax, dataset) in enumerate(zip(axes, datasets)):
        matrix = _matrix(cells, key, rows, dataset)
        ax.imshow(np.ma.masked_invalid(matrix), cmap=COLOURS, norm=NORM, aspect="auto")
        _draw_values(ax, matrix, font)
        _style_panel(ax, row_labels, label_size, k == len(datasets) - 1)
        if key == "pair":
            ax.axhline(len(BASE) * (len(BASE) - 1) / 2 - 0.5, color="white", lw=5)
        ax.set_title(dataset, fontsize=9, loc="left", fontweight="bold", pad=15 if k == 0 else 4)
        if k == 0:
            starts = _group_starts()
            for a, b in zip(starts[:-1], starts[1:]):
                ax.text((a + b - 1) / 2, -0.75, GROUPS[a], ha="center", va="bottom", fontsize=7, color="#333")
    return fig, axes


def draw_shift_figures(individual: pd.DataFrame, output: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    individual_cells, pairwise_cells = median_shifts(individual)
    shown = names.DISPLAY_SCORES
    with plt.rc_context({"font.family": FONT, "font.size": 7}):
        fig, _ = _panels(individual_cells, "score", SCORES, [shown[s] for s in SCORES], (7.5, 9.4), 6.3, 7.2)
        fig.subplots_adjust(left=0.19, right=0.99, top=0.94, bottom=0.15)
        _horizontal_bar(fig, "Median individual AUROC shift ($\\Delta F$)", ("← AUROC decreased", "AUROC increased →"))
        save(fig, output, "fig_individual_shift", 300)

        rows = [f"{a} - {b}" for a, b in PAIRS]
        labels = [f"{shown[a]} − {shown[b]}" for a, b in PAIRS]
        fig, axes = _panels(pairwise_cells, "pair", rows, labels, (7.5, 9.0), 5.8, 7.0)
        fig.subplots_adjust(left=0.245, right=0.865, top=0.955, bottom=0.075)
        arrows = ("↓ gap moves\ntoward the\nsecond score", "↑ gap moves\ntoward the\nfirst score")
        _vertical_bar(fig, axes, 0.865, "Median pairwise AUROC shift ($\\Delta G$)", arrows)
        save(fig, output, "fig_pairwise_shift", 300)
    return individual_cells, pairwise_cells
