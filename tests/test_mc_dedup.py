"""
test_mc_dedup.py
----------------
The MC-dropout argmax must not decide between duplicate candidates: an (activity, RPE)
offered on several days would get several noisy draws and the max of them. Both
copies of the scoring loop score each distinct (activity, RPE) once, at
its first occurrence:

(1) TFNRecommender.select_plan calls the MC wrapper once per distinct pair;
(2) TFNNoPhysioRecommender.select_plan, its mirror, does the same.

The MC standard deviation stays unread.
Plan features for duplicates are identical by construction
(_plan_features reads the week's own fields plus activity and RPE).
"""

import types

import numpy as np
import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.models.tfn import tfn_recommender as tfr
from src.models.tfn.banister_encoder import BanisterEncoder
from src.models.tfn.graph_encoder import GraphEncoder
from src.simulation import tfn_no_physio_simulation as tnp
from tests.tfn import graph_fixture as gf


class _CountingWrapper:
    """Stands in for MCDropoutWrapper: records each call, returns a distinct mean per call."""

    def __init__(self):
        self.calls = 0

    def predict_with_uncertainty(self, runner_context, plan_features):
        self.calls += 1
        return types.SimpleNamespace(mean_score=1.0 / self.calls)


def _pair(c):
    return (c["prescribed_activity_type"], c["prescribed_rpe_target"])


@pytest.fixture(scope="module")
def pool_with_duplicates(test_cohort):
    for p in test_cohort[:50]:
        for w in range(1, 21):
            pool = [c for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                    if c["prescribed_activity_type"] != "rest"]
            if len({_pair(c) for c in pool}) < len(pool):
                return p, pool
    pytest.fail("no runner-week in the first 50 test-cohort runners offers a duplicated (activity, RPE)")


def test_tfn_scores_each_distinct_action_once(pool_with_duplicates):
    p, pool = pool_with_duplicates
    rec = tfr.TFNRecommender(tfr.TFNConfig.tfn_no_safety(), random_seed=42)
    rec._trained = True
    rec.uq_wrapper = _CountingWrapper()
    rec._profile_features = {p.runner_id: np.zeros(tfr.PROFILE_FEATURE_DIM, np.float32)}   # the zero block the fallback gave silently; a missing one now raises
    gf.zero_graph(rec.graph_encoder, [p.runner_id])   # as the unfitted encoder gave
    sel = rec.select_plan(profile=p, candidates=pool, log_history=[], prev_adherence=1.0)
    assert rec.uq_wrapper.calls == len({_pair(c) for c in pool}) < len(pool)
    first = {}
    for c in pool:
        first.setdefault(_pair(c), c)
    assert sel is first[_pair(sel)], "the pick is not the first occurrence of its action"


def test_no_physio_mirror_scores_each_distinct_action_once(pool_with_duplicates):
    p, pool = pool_with_duplicates
    rec = object.__new__(tnp.TFNNoPhysioRecommender)
    rec._trained = True
    rec._anomaly_detector = None
    rec._contraindication_engine = None
    rec._banister_encoder = BanisterEncoder()
    rec._graph_encoder = gf.zero_graph(GraphEncoder(), [p.runner_id])   # as the unfitted encoder gave
    rec._graph_rows = False
    rec._profile_features = {p.runner_id: np.zeros(tfr.PROFILE_FEATURE_DIM, np.float32)}   # the zero block the fallback gave silently; a missing one now raises
    rec._uq_wrapper = _CountingWrapper()
    rec.select_plan(profile=p, candidates=pool, log_history=[], prev_adherence=1.0)
    assert rec._uq_wrapper.calls == len({_pair(c) for c in pool}) < len(pool)
