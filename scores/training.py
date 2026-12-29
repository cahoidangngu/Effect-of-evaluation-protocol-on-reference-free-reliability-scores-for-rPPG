from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from core import cells, config, names

from .composite import BAGGING_SCORES, COMPOSITE_FEATURES, LOGISTIC_SCORES
from .conformal import conformal_half_width

KEYS = ["extractor", "video_id", "window_index"]


def _logistic(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    params = config.protocol()["trained_scores"]
    scaler = StandardScaler()
    model = LogisticRegression(C=params["logistic_c"], penalty="l2", max_iter=params["logistic_max_iter"])
    model.fit(scaler.fit_transform(train_x), train_y)
    return model.predict_proba(scaler.transform(test_x))[:, 1]


def _bagging(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    params = config.protocol()["trained_scores"]
    tree = DecisionTreeClassifier(max_leaf_nodes=params["bagging_max_leaf_nodes"])
    model = BaggingClassifier(tree, n_estimators=params["bagging_trees"], random_state=params["seed"])
    return model.fit(train_x, train_y).predict_proba(test_x)[:, 1]


def _out_of_fold(x: np.ndarray, y: np.ndarray, fold: np.ndarray, fit_predict: Callable) -> np.ndarray:
    result = np.zeros(len(y))
    for k in sorted(set(fold.tolist())):
        train, test = fold != k, fold == k
        result[test] = fit_predict(x[train], y[train], x[test])
    return result


def _features(rows: pd.DataFrame, columns: List[str]) -> np.ndarray:
    values = rows[[f"feat_{name}" for name in columns]].to_numpy(float)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def classifier_scores(rows: pd.DataFrame) -> Dict[str, np.ndarray]:
    y = rows.label.to_numpy(int)
    subjects = rows.subject_id.to_numpy(str)
    names_ = [*LOGISTIC_SCORES, *BAGGING_SCORES]
    result = {name: np.full(len(rows), np.nan) for name in names_}
    if y.sum() in (0, len(y)) or len(set(subjects)) < 2:
        return result
    order = {subject: i for i, subject in enumerate(sorted(set(subjects)))}
    fold = np.asarray([order[s] for s in subjects])
    if any(len(set(y[fold != k].tolist())) < 2 for k in set(fold.tolist())):
        return result
    for name, columns in LOGISTIC_SCORES.items():
        result[name] = _out_of_fold(_features(rows, columns), y, fold, _logistic)
    for name, columns in BAGGING_SCORES.items():
        result[name] = _out_of_fold(_features(rows, columns), y, fold, _bagging)
    return result


def score_level(table: pd.DataFrame, level: str, reference: str) -> pd.DataFrame:
    label = table[f"label__{level}__{reference}"]
    excluding = level in config.protocol()["labels"]["exclusion_bands_bpm"]
    if excluding:
        base = table[table[f"in_cell_{reference}"] == 1]
    else:
        base = cells.cell_rows(table, reference, level)
    if not len(base):
        return pd.DataFrame(columns=KEYS)
    readout = cells.readout_of(level)
    error = (base[f"hr_estimate__{readout}"] - base[f"hr_reference_{reference}"]).abs().to_numpy(float)
    features = base[[f"feat_{name}" for name in COMPOSITE_FEATURES]].to_numpy(float)
    half_width = conformal_half_width(error, features, base.subject_id.to_numpy(str))
    if excluding:
        kept = label.loc[base.index].notna().to_numpy()
        rows = base[kept].assign(label=label.loc[base.index][kept].astype(int))
        half_width = half_width[kept]
    else:
        rows = base
    scores = classifier_scores(rows)
    scores["conformal_half_width"] = half_width
    columns = {f"{name}__{level}__{reference}": values for name, values in scores.items()}
    return rows[KEYS].reset_index(drop=True).assign(**columns)


def levels_of_grid(grid: str) -> List[str]:
    if grid != "default":
        return [grid]
    return ["default", *names.LABEL_LEVELS, *names.READOUTS]
