"""
xgb's module docstring states every model input with
its index, and the stated layout is the one the code builds.

The docstring's "idx NN -- name" lines are a structured list, so the check reads
them, not prose: their indices must run 0..width-1, where width is the width of
the rows build_training_data builds from the production generator's logs, and
the last N_PARITY_FEATURES names must be the parity features in parity_vector's
order (the check reads pf.N_PARITY_FEATURES).
xgb-fixed reads xgb's first 28 columns and no history (its own tests); here its
rows' width is checked against its declared N_FIXED_FEATURES.
"""
from __future__ import annotations

import re

from src.data_gen import parity_features as pf
from src.models.xgb import xgb_fixed_recommender as xf
from src.models.xgb import xgb_recommender as xr

IDX = re.compile(r"^\s+idx\s+(\d+) -- (.+?)\s*$", re.MULTILINE)


def _stated():
    return [(int(i), name) for i, name in IDX.findall(xr.__doc__)]


def test_the_stated_layout_is_the_built_width(test_cohort, xgb_training_log_dir):
    X, _ = xr.build_training_data(test_cohort, xgb_training_log_dir)
    stated = _stated()
    assert [i for i, _ in stated] == list(range(X.shape[1]))
    assert X.shape[1] == len(xr._runner_features(test_cohort[0])) + 5 + pf.N_PARITY_FEATURES


def test_the_stated_parity_block_is_parity_vectors_order():
    stated = _stated()
    assert [name for _, name in stated[-pf.N_PARITY_FEATURES:]] == pf.FEATURE_NAMES


def test_xgb_fixed_rows_are_its_declared_28(test_cohort, xgb_training_log_dir):
    Xf, _ = xf.build_training_data(test_cohort, xgb_training_log_dir)
    assert Xf.shape[1] == xf.N_FIXED_FEATURES == 29
