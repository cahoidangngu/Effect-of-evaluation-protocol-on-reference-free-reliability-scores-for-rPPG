from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TOOLBOX_DIR = ROOT / "third_party" / "rPPG-Toolbox"


@lru_cache(maxsize=None)
def _load(name: str) -> Dict[str, Any]:
    with open(ROOT / "configs" / f"{name}.yaml") as handle:
        return yaml.safe_load(handle)


def protocol() -> Dict[str, Any]:
    return _load("protocol")


def datasets() -> Dict[str, Any]:
    return _load("datasets")


def extractors() -> Dict[str, Any]:
    return _load("extractors")


DATASET_IDS = ("ubfc_rppg", "pure", "tspr", "mmpd")


def dataset_name(dataset_id: str) -> str:
    return datasets()[dataset_id]["name"]


def present_datasets(tables_dir: Path) -> list:
    found = [dataset_name(i) for i in DATASET_IDS if (Path(tables_dir) / dataset_name(i)).is_dir()]
    if not found:
        raise FileNotFoundError(f"no window tables in {tables_dir}: run step 2 first")
    return found


def extractor_names() -> list:
    return sorted(extractors())


def is_trained_on(extractor: str, dataset: str) -> bool:
    return extractors()[extractor].get("trained_on") == dataset
