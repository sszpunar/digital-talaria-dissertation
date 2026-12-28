"""
The activity TFN's gate fallback returns.

When TFN's safety gate routes rest, TFNRecommender and TFNNoPhysioRecommender return
min(pool, key=(prescribed RPE, not running)) (src/models/tfn/tfn_recommender.py;
src/simulation/tfn_no_physio_simulation.py). With easy_run and long_run both at RPE 4 they tie on that key, so
the catalog's order decides between them in most weeks. The guard changes no behavior.

ASSERTED: on every catalog week (weeks 1-20) of 300 constructed runners outside every cohort, the activity each gate
site returns when the gate routes rest equals the activity returned under the pinned RPE table (easy_run 5,
long_run 6, cross_train 5; long-run scaling live) on the same week by the same key. The pool is the week's catalog without rest,
in catalog order, as the harness hands it over (tfn_simulation.py). The order is shown to decide: under the built table
the key ties between two activities in some weeks.

It fails on a reordered catalog.
NOT COVERED: the gate's rule set (stubbed to route rest every week); a week the harness hands over in another order.
"""
from __future__ import annotations

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.training_load import is_running
from tests import conftest
from tests import leak_harness as LH
from tests.test_tfn_load_ratio_dormant import SITES, STUDY, _site

IDX = range(1_300_000, 1_300_300)   # 300 constructed runners
RESERVED = list(conftest._RESERVED) + [(conftest.TEST_COHORT_START, conftest.TEST_COHORT_START + conftest.TEST_COHORT_SIZE),
                                       LH.CONFIRMATORY]
TREE = {"easy_run": 5, "long_run": 6, "cross_train": 5}   # the pinned RPE_BY_ACTIVITY values


class _RoutesRest:
    """The contraindication engine stubbed to route every week to rest."""
    def evaluate(self, checkin):
        return type("R", (), {"cleared": False})()


def _key(c):
    return (c.get("prescribed_rpe_target", 10), not is_running(c["prescribed_activity_type"]))


def _pool(p, w):
    return [c for c in pc.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
            if c["prescribed_activity_type"] != "rest"]


@pytest.fixture(scope="module")
def weeks():
    assert all(not (lo <= i < hi) for i in IDX for lo, hi in RESERVED), "a constructed index is in a reserved range"
    P = [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[i % len(pg.AGE_DIVISIONS)],
                              gender=pg.GENDERS[i % len(pg.GENDERS)], rng=pg._runner_rng(i),
                              non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD) for i in IDX]
    built = {(p.runner_id, w): _pool(p, w) for p in P for w in range(1, 21)}
    mp = pytest.MonkeyPatch()
    try:
        for a, r in TREE.items():
            mp.setitem(pc.RPE_BY_ACTIVITY, a, r)
        mp.setattr(pc, "LONG_RUN_CEILING_SCALING", True)
        tree = {(p.runner_id, w): min(_pool(p, w), key=_key)["prescribed_activity_type"] for p in P for w in range(1, 21)}
    finally:
        mp.undo()
    return {p.runner_id: p for p in P}, built, tree


@pytest.mark.parametrize("site", SITES)
def test_the_gate_fallback_activity_is_the_trees_on_every_catalog_week(weeks, site):
    P, built, tree = weeks
    rec, eng_attr, _ = _site(site, STUDY)
    setattr(rec, eng_attr, _RoutesRest())
    differ, tied = [], 0
    for (rid, w), pool in built.items():
        got = rec.select_plan(profile=P[rid], candidates=pool, log_history=[], prev_adherence=1.0, wearable=None)
        assert got is not None and got in pool, (rid, w)
        assert got is min(pool, key=_key), (site, rid, w, "the gate did not return the key's minimum")
        if got["prescribed_activity_type"] != tree[(rid, w)]:
            differ.append((rid, w, tree[(rid, w)], got["prescribed_activity_type"]))
        k = _key(got)
        tied += len({c["prescribed_activity_type"] for c in pool if _key(c) == k}) > 1
    assert len(built) == 6000
    assert tied > 0, "no week ties on the key, so the catalog's order decides nothing and the guard tests nothing"
    assert not differ, f"{site}: the fallback activity differs from the tree's on {len(differ)} weeks: {differ[:5]}"
