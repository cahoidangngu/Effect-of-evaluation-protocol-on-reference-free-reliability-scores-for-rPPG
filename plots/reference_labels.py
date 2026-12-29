from __future__ import annotations

from pathlib import Path

import pandas as pd

from core import names

from .common import FONT, plt, save

from matplotlib.patches import Patch  # isort: skip
from matplotlib.transforms import blended_transform_factory  # isort: skip

DATASETS = ["PURE", "UBFC-rPPG", "TSPR"]
ORDER = list(names.DISPLAY_EXTRACTORS.values())
LAST_UNSUPERVISED = "CHROM"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#111111", "#555555"


def _panel(ax: plt.Axes, rows: pd.DataFrame, y: dict, title: str) -> None:
    for extractor in ORDER:
        if extractor not in rows.index or bool(rows.loc[extractor, "trained_on_target"]):
            ax.text(0.4, y[extractor], "–", va="center", ha="left", color=MUTED, fontsize=10)
            continue
        up = float(rows.loc[extractor, "pct_to_error"])
        down = float(rows.loc[extractor, "pct_to_nonerror"])
        ax.barh(y[extractor], up, height=0.55, color=BLUE, edgecolor="white", lw=0.6)
        ax.barh(y[extractor], down, left=up, height=0.55, color=ORANGE, edgecolor="white", lw=0.6)
        ax.text(up + down + 0.6, y[extractor], f"{up + down:.1f}", va="center", ha="left", color=MUTED, fontsize=10.5)
    ax.axhline(y[LAST_UNSUPERVISED] - 0.5, color="#888888", lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(0, 34)
    ax.set_xticks([0, 10, 20, 30])
    ax.grid(axis="x", color="#dddddd", lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=4, color=INK)
    ax.set_xlabel("Labels changed (%)", color=MUTED)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13, color=INK, pad=8)


def _annotate(fig: plt.Figure, ax: plt.Axes, y: dict) -> None:
    ax.set_yticks([y[e] for e in ORDER])
    ax.set_yticklabels(ORDER, fontsize=11, color=INK)
    ax.set_ylim(-0.7, len(ORDER) - 0.3)
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    text = dict(transform=transform, rotation=90, va="center", ha="left", color=MUTED, fontsize=11.5)
    fig.text(0.012, (y[ORDER[0]] + y[LAST_UNSUPERVISED]) / 2, "Unsupervised", **text)
    first_supervised = ORDER[ORDER.index(LAST_UNSUPERVISED) + 1]
    fig.text(0.012, (y[first_supervised] + y[ORDER[-1]]) / 2, "Supervised", **text)
    handles = [Patch(color=BLUE, label="Non-error → error"), Patch(color=ORANGE, label="Error → non-error")]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=11.5,
        bbox_to_anchor=(0.55, 1.0),
        handlelength=2.5,
        columnspacing=2.5,
    )


def draw_reference_labels(flips: pd.DataFrame, output: Path) -> None:
    flips = flips.assign(short_name=flips.extractor.map(names.DISPLAY_EXTRACTORS))
    with plt.rc_context({"font.family": FONT, "font.size": 11}):
        fig, axes = plt.subplots(1, len(DATASETS), figsize=(10.5, 4.6), sharey=True, gridspec_kw=dict(wspace=0.08))
        y = {extractor: len(ORDER) - 1 - i for i, extractor in enumerate(ORDER)}
        for ax, dataset in zip(axes, DATASETS):
            rows = flips[flips.dataset == dataset].set_index("short_name")
            _panel(ax, rows, y, dataset if len(rows) else f"{dataset} (not available)")
        _annotate(fig, axes[0], y)
        fig.subplots_adjust(left=0.13, right=0.985, top=0.84, bottom=0.14)
        save(fig, output, "fig_reference_labels", 300)
