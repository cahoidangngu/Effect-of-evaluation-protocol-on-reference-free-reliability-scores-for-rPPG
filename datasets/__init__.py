from __future__ import annotations

from pathlib import Path
from typing import Optional

from core import config

from .base import Dataset, Recording
from .mmpd import MMPD
from .pure import PURE
from .tspr import TSPR
from .ubfc_rppg import UBFCrPPG

__all__ = ["Dataset", "Recording", "open_dataset"]

_CLASSES = {"ubfc_rppg": UBFCrPPG, "pure": PURE, "tspr": TSPR, "mmpd": MMPD}


def open_dataset(identifier: str, root: Optional[Path] = None) -> Dataset:
    settings = dict(config.datasets()[identifier])
    if root is not None:
        settings["root"] = str(root)
    if not settings.get("root"):
        raise ValueError(f"set the root folder of {identifier} in configs/datasets.yaml or pass --root")
    return _CLASSES[identifier](settings)
