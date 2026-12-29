from __future__ import annotations

from pathlib import Path

import pandas as pd

from core import names

from .common import FONT, plt, save

from matplotlib.lines import Line2D  # isort: skip

# family colour, members with their markers
FAMILIES = {
    "Unsupervised": ("#555555", {"OMIT": "o", "LGI": "s", "POS": "^", "CHROM": "D"}),
    "FactorizePhys": ("#257de0", {"PURE-FP": "o", "UBFC-FP": "s", "SCAMPS-FP": "^", "iBVP-FP": "D"}),
    "EfficientPhys": ("#f47230", {"BP4D-EP": "o", "iBVP-EP": "s"}),
    "PhysNet / iBVPNet": ("#00b894", {"BP4D-PN": "o", "PURE-iBN": "s"}),
}
STYLES = {member: (colour, marker) for colour, members in FAMILIES.values() for member, marker in members.items()}
LEGEND_COLUMNS = [["Unsupervised", "EfficientPhys"], ["FactorizePhys", "PhysNet / iBVPNet"]]
REFERENCE_TITLES = [("waveform", "Waveform reference"), ("device", "Device reference")]
DATASETS = ["PURE", "UBFC-rPPG", "TSPR", "MMPD"]
THRESHOLDS = [3, 5, 8, 10]
DEFAULT_THRESHOLD = 5
INK, MUTED = "#222222", "#666666"


def _panel(ax: plt.Axes, rows: pd.DataFrame) -> None:
    for threshold in THRESHOLDS:
        default = threshold == DEFAULT_THRESHOLD
        ax.axvline(
            threshold,
            color="#444" if default else "#b5b5b5",
            lw=1.0 if default else 0.7,
            ls="-" if default else (0, (2, 2)),
            zorder=0,
        )
    for _, row in rows.iterrows():
        colour, marker = STYLES[row.short_name]
        y = 100 - row[[f"pct_below_{t}" for t in THRESHOLDS]].to_numpy(float)
        ax.plot(THRESHOLDS, y, color=colour, lw=1.0, alpha=0.8, zorder=2)
        ax.plot(THRESHOLDS, y, ls="none", marker=marker, ms=5, mfc=colour, mec="white", mew=0.7, zorder=3)
    ax.set_xlim(2, 11)
    ax.set_ylim(0, 100)
    ax.set_xticks(THRESHOLDS)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)


def _legend_handles(families: list) -> list:
    handles = []
    for family in families:
        colour, members = FAMILIES[family]
        handles.append(Line2D([], [], ls="none", label=family))
        handles += [
            Line2D([], [], color=colour, lw=1.0, marker=marker, ms=5, mfc=colour, mec="white", label=member)
            for member, marker in members.items()
        ]
    return handles


def _legend(ax: plt.Axes) -> None:
    for i, families in enumerate(LEGEND_COLUMNS):
        legend = ax.legend(
            handles=_legend_handles(families),
            loc="upper left",
            bbox_to_anchor=(-0.04 + 0.47 * i, 0.98),
            frameon=False,
            fontsize=7.6,
            handlelength=1.6,
            borderaxespad=0,
            labelspacing=0.55,
        )
        for text in legend.get_texts():
            if text.get_text() in FAMILIES:
                text.set_fontweight("bold")
                text.set_x(-28)
        ax.add_artist(legend)
    ax.texts[0].set_position((0.5, 0.08))


def draw_error_threshold(points: pd.DataFrame, output: Path) -> None:
    points = points.assign(short_name=points.extractor.map(names.DISPLAY_EXTRACTORS))
    points = points[~points.trained_on_target.astype(bool)]
    style = {
        "font.family": FONT,
        "font.size": 9,
        "axes.edgecolor": "#999",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": INK,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), sharex=True, sharey=True)
        for column, dataset in enumerate(DATASETS):
            for row, (reference, title) in enumerate(REFERENCE_TITLES):
                ax = axes[row, column]
                rows = points[(points.dataset == dataset) & (points.reference == reference)]
                if rows.empty:
                    ax.set_axis_off()
                    text = dict(ha="center", va="center", transform=ax.transAxes, color=MUTED)
                    note = "No device reference" if dataset in set(points.dataset) else f"{dataset} not available"
                    ax.text(0.5, 0.5, note, **text)
                    continue
                _panel(ax, rows)
                if row == 0:
                    ax.set_title(dataset, fontweight="bold", loc="left", color=INK)
                if column == 0:
                    ax.set_ylabel("Windows with\nerror $\\geq$ x (%)")
                    text = dict(ha="center", va="center", transform=ax.transAxes, color=INK, fontweight="bold")
                    ax.text(-0.42, 0.5, title, rotation=90, **text)
                if row == 1:
                    ax.set_xlabel("Error threshold x (bpm)")
        axes[0, 3].tick_params(labelbottom=True)
        axes[0, 3].set_xlabel("Error threshold x (bpm)")
        _legend(axes[1, 3])
        fig.subplots_adjust(left=0.11, right=0.985, top=0.94, bottom=0.11, wspace=0.08, hspace=0.18)
        save(fig, output, "fig_error_cdf", 200)
