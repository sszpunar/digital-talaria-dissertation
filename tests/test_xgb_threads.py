"""
xgb and xgb-fixed use one thread
count everywhere, n_jobs = 1: the tuning trials, the refit (the arm's own fit on all 48) and the study run's cells.

The one place is `xgb_recommender.XGB_PARAMS["n_jobs"]`: xgb's and xgb-fixed's recommenders build their parameters
from it, the tuning trials score with the arm's own built parameters (`tuning_harness._score_trees`), and a setting may
not name a thread count (the harness adds none in a trial). The trained model and the selections can differ between
thread counts, so the count is fixed, not shown irrelevant. With one count, the tuned-cell check (a tuned cell at
training seed 42 holds the chosen trial's model) is asserted for the tree arms too.
"""

from __future__ import annotations

import pytest

from src.models.xgb import xgb_fixed_recommender as xf
from src.models.xgb import xgb_recommender as xr
from src.tuning import tuning_harness as H
from src.tuning import tuning_spec as S


@pytest.fixture(autouse=True)
def _restore():
    yield
    H.restore()
    H._APPLIED.clear()


def test_the_one_place_holds_one_thread():
    assert xr.XGB_PARAMS["n_jobs"] == 1


def test_both_tree_arms_build_at_one_thread_with_and_without_a_setting():
    assert xr.XGBRecommender()._params["n_jobs"] == 1
    assert xr.XGBRecommender(random_state=1042)._params["n_jobs"] == 1
    assert xf.XGBFixedRecommender()._params["n_jobs"] == 1
    H.apply("xgb", S.setting("xgb", 4))                    # a cell's apply (not a trial)
    assert xr.XGBRecommender()._params["n_jobs"] == 1
    H.apply("xgb-fixed", S.setting("xgb-fixed", 6))
    assert xf.XGBFixedRecommender()._params["n_jobs"] == 1


def test_a_trial_and_a_cell_put_the_same_setting_into_the_hook():
    """One place: the trial adds no thread count of its own, so a trial's and a cell's hook values are equal."""
    H.apply("xgb", S.setting("xgb", 8), trial=True)
    trial_hook = dict(xr.TUNING_SETTING)
    trial_params = dict(xr.XGBRecommender()._params)
    H.restore()
    H._APPLIED.clear()
    H.apply("xgb", S.setting("xgb", 8))
    assert "n_jobs" not in trial_hook
    assert dict(xr.TUNING_SETTING) == trial_hook
    assert dict(xr.XGBRecommender()._params) == trial_params and trial_params["n_jobs"] == 1


def test_a_setting_cannot_name_a_thread_count():
    for n in (1, -1, 4):
        with pytest.raises(ValueError, match="may name only"):
            xr.tuning_params(dict(xr.XGB_PARAMS), {"n_jobs": n})


def test_the_trial_record_reads_the_count_the_arm_builds_with():
    assert H._threads_record("xgb")["xgb_n_jobs"] == xr.XGB_PARAMS["n_jobs"] == 1
    assert H._threads_record("xgb-fixed")["xgb_n_jobs"] == 1


def test_the_model_check_is_asserted_for_the_tree_arms():
    assert {"xgb", "xgb-fixed"} <= set(H.CELL_CHECKED_ARMS)
    for arm in ("xgb", "xgb-fixed"):
        rec = {"arm": arm, "member": "C350-turnover", "mode": "tuned", "draw": 3, "deployed_model_sha256": "abc"}
        H.check_cell(rec, arm, 42, "abc")
        with pytest.raises(H.TuningRefused, match="is not the chosen trial's"):
            H.check_cell(rec, arm, 42, "abd")
