from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt 

FONT = "DejaVu Sans"


def save(fig: plt.Figure, output: Path, name: str, dpi: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=dpi)
    plt.close(fig)
