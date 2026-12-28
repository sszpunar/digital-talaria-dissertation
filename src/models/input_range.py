"""
input_range.py
--------------
At selection, a learned arm reads the inputs fixed before the plan starts, the
runner's description and the candidate plan, only within the range of the rows it fits its statistics on, each
input column against its own training rows. The inputs each arm builds from its own running history are not
bounded: they are consequences of that arm's own picks, so a bound on them would act differently in each arm
through its own policy.

One rule for every learned arm:
- the range is the per-column min and max over the rows the arm fits its statistics on (fit_range);
- it is applied the same way to training, validation and selection rows (clip). On the rows it was fitted on it
  changes nothing, by construction;
- it is saved and loaded with the arm's model (to_json / from_json, or the arm's own model file).

clip returns an array of its input's dtype, and changes only the bounded columns of rows outside the range, so an
in-range input is bit-identical to the unclipped input.

two_tower accepts a column that is exactly constant over its fit rows and passes it
through unscaled: standardization gives it mean 0 and SD 1, so two_tower's (x - mean) / (SD + 1e-8) is x itself in
float32, at training and at selection. Such a column carries no information on the fit rows; a later deviation in it
reaches the towers at its raw value, not multiplied by 1/(0 + 1e-8). Every other column is standardized with its own
mean and SD. Constancy is tested itself (max == min over the fit rows), not by a standard deviation, because a
nonzero constant has a nonzero float32 SD.
"""

from typing import Dict, Iterable, Optional, Tuple

import numpy as np


def fit_range(rows: np.ndarray, columns: Iterable[int]) -> Dict[str, np.ndarray]:
    """The per-column [min, max] of rows over the given columns: {"columns", "lo", "hi"}, lo and hi in float64."""
    X = np.asarray(rows)
    cols = np.array(sorted({int(c) for c in columns}), dtype=np.int64)
    if X.ndim < 2 or X.shape[0] == 0:
        raise ValueError(f"fit_range needs a non-empty 2-D array of rows; got shape {X.shape}")
    sub = X[:, cols].astype(np.float64)
    return {"columns": cols, "lo": sub.min(axis=0), "hi": sub.max(axis=0)}


def clip(x: np.ndarray, rng: Dict[str, np.ndarray]) -> np.ndarray:
    """x with its bounded columns (the last axis) clipped to rng; a new array, of x's dtype."""
    a = np.asarray(x)
    out = np.array(a, copy=True)
    cols = np.asarray(rng["columns"], dtype=np.int64)
    if cols.size:
        out[..., cols] = np.clip(a[..., cols], rng["lo"], rng["hi"])
    return out


def to_json(rng: Dict[str, np.ndarray]) -> Dict[str, list]:
    """The range as JSON-ready lists; each float64 value is written exactly."""
    return {"columns": [int(c) for c in rng["columns"]],
            "lo": [float(v) for v in rng["lo"]],
            "hi": [float(v) for v in rng["hi"]]}


def from_json(d: Optional[dict], where: str) -> Dict[str, np.ndarray]:
    """The range to_json wrote; refuses a missing one."""
    if not d or not {"columns", "lo", "hi"} <= set(d):
        raise ValueError(f"no training range in {where}: saved without one; retrain")
    return {"columns": np.asarray(d["columns"], dtype=np.int64),
            "lo": np.asarray(d["lo"], dtype=np.float64),
            "hi": np.asarray(d["hi"], dtype=np.float64)}




def constant_columns(rows: np.ndarray, label: str) -> np.ndarray:
    """The indices of the columns of rows that are exactly constant over the rows (max == min), ascending."""
    X = np.asarray(rows)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"{label}: needs a non-empty 2-D array of rows; got shape {X.shape}")
    return np.flatnonzero(X.max(axis=0) == X.min(axis=0))


def standardization(rows: np.ndarray, label: str) -> Tuple[np.ndarray, np.ndarray]:
    """two_tower's per-column (mean, SD) over its fit rows, in the rows' dtype, applied as (x - mean) / (SD + 1e-8).

    A column exactly constant over the rows gets mean 0 and SD 1, so it passes through unscaled;
    every other column gets rows.mean(axis=0) and rows.std(axis=0)."""
    X = np.asarray(rows)
    const = constant_columns(X, label)
    mean, sd = X.mean(axis=0), X.std(axis=0)
    mean[const] = 0.0
    sd[const] = 1.0
    return mean, sd
