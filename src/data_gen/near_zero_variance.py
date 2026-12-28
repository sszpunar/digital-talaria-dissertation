"""
near_zero_variance.py
---------------------
Which input columns vary for too few runners
for a model's weights to learn anything from them.

caret's nearZeroVar (the caret package's documentation, `nearZeroVar`) flags a predictor when the frequency of its
most common value over that of its second most common exceeds freqCut and its percent of unique values is below
uniqueCut, or when it has a single value. Its documented defaults are freqCut = 95/5 and uniqueCut = 10. The
comparisons are those of caret's source (R/nearZeroVar.R): freqRatio > freqCut and percentUnique <= uniqueCut
(the help page says only "above" and "below").

The study's training rows are many per runner, and a column that is fixed per runner (a profile feature, a graph
embedding) varies only across runners: counted over rows it looks better supported than it is. So the rule is
applied at the runner level: to the columns constant within every runner, one row per runner
(runner_level_near_zero_variance).

TFN's scorer gives a flagged column scale 0, as it does a zero-variance one (cross_attention_scorer.py). The rule is
implemented in every learned arm that standardizes its inputs: two_tower (both towers), logreg (and logreg's tuning
trial), logreg-interaction, and the sequence encoder (sasrec, transformer). Each computes flagged_scaled_columns on the
rows it fits its statistics on and gives those columns scale 0 (zero_flagged), in training and at selection, as TFN's
scorer does. assert_rule_does_not_fire is kept as the check itself; no arm calls it now. xgb and xgb-fixed are trees and
scale no column.

Imports nothing from src.simulation.
"""

from typing import Iterable

import numpy as np

FREQ_CUT   = 95 / 5   # caret's default freqCut
UNIQUE_CUT = 10.0     # caret's default uniqueCut, in percent


def near_zero_variance(V: np.ndarray) -> np.ndarray:
    """caret's nearZeroVar, with its default cuts, on the columns of V (rows are samples): a boolean mask."""
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 2 or V.shape[0] == 0:
        raise ValueError(f"near_zero_variance needs a non-empty 2-D array, not shape {V.shape}")
    n = V.shape[0]
    flagged = np.zeros(V.shape[1], dtype=bool)
    for j in range(V.shape[1]):
        _, counts = np.unique(V[:, j], return_counts=True)
        if len(counts) == 1:
            flagged[j] = True
            continue
        top = np.sort(counts)[::-1]
        flagged[j] = bool(top[0] / top[1] > FREQ_CUT and 100.0 * len(counts) / n <= UNIQUE_CUT)
    return flagged


def runner_level_near_zero_variance(X: np.ndarray, groups: Iterable) -> np.ndarray:
    """
    The columns of X (rows are training rows, groups each row's runner) that are constant within every runner
    and that near_zero_variance flags over one row per runner: a boolean mask over X's columns. A column that
    varies within any runner is never flagged here.
    """
    X = np.asarray(X, dtype=np.float64)
    g = np.asarray(list(groups) if not isinstance(groups, np.ndarray) else groups).astype(str)
    if X.ndim != 2 or len(g) != X.shape[0] or X.shape[0] == 0:
        raise ValueError(f"X of shape {X.shape} needs one runner per row, not {len(g)}")
    runners, first, inverse = np.unique(g, return_index=True, return_inverse=True)
    lo = np.full((len(runners), X.shape[1]), np.inf)
    hi = np.full((len(runners), X.shape[1]), -np.inf)
    np.minimum.at(lo, inverse, X)
    np.maximum.at(hi, inverse, X)
    constant = np.all(lo == hi, axis=0)
    flagged = np.zeros(X.shape[1], dtype=bool)
    if constant.any():
        flagged[constant] = near_zero_variance(X[first][:, constant])
    return flagged


def flagged_scaled_columns(X: np.ndarray, groups: Iterable) -> np.ndarray:
    """
    The columns of X that the runner-level rule
    flags and whose SD over these rows is above 0, as a boolean mask over X's columns. They are the columns
    assert_rule_does_not_fire names. X must be the rows the arm fits its statistics on. Each arm gives these columns
    scale 0 (zero_flagged). Exactly constant columns are each arm's own zero-variance handling and are not this
    rule's.
    """
    X64 = np.asarray(X, dtype=np.float64)
    return runner_level_near_zero_variance(X64, groups) & (X64.std(axis=0) > 0.0)


def zero_flagged(Z: np.ndarray, flagged) -> np.ndarray:
    """
    Z (standardized inputs; the last axis is the columns) with every flagged column set to 0, that is, scale
    0, as TFN's scorer gives a flagged column. flagged is flagged_scaled_columns' mask, or a saved copy of it (0.0 and
    1.0). Z itself is not changed.
    """
    mask = np.asarray(flagged).astype(bool)
    Z = np.array(Z, copy=True)
    if mask.shape != (Z.shape[-1],):
        raise ValueError(f"the near-zero-variance mask has shape {mask.shape}; the inputs have {Z.shape[-1]} columns")
    Z[..., mask] = 0
    return Z


def assert_rule_does_not_fire(X: np.ndarray, groups: Iterable, arm: str) -> None:
    """
    Fail closed: raise if the runner-level rule flags a column whose SD over these rows is above
    0, a near-constant column the calling arm would scale. Exactly constant columns are each arm's own zero-variance
    handling and are not this rule's. X must be the rows the arm fits its statistics on.
    """
    cols = np.flatnonzero(flagged_scaled_columns(X, groups))
    if cols.size:
        raise RuntimeError(
            f"{arm}: the runner-level near-zero-variance rule flags columns {cols.tolist()}, "
            f"which this arm scales. Implement the rule in this arm before running it.")
