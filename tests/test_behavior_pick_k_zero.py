"""
The raise on a week with no non-rest action (harness_action_space.behavior_pick) is kept as a tripwire, and k = 0 is
unreachable by construction.

The chain, at every site that hands behavior_pick a pool (eleven: ten simulations'
training-log generators and two_tower_pretrain), each of which hands it build_plan_catalog(week, phase, p) for a
RunnerProfile p:
  1. A RunnerProfile is refused at construction unless 3 <= available_days_per_week <= 7
     (profile_generator.RunnerProfile._validate).
  2. Every phase template has one rest day and six active days, and _resolve_rest_days moves the rest day without
     adding one. _cap_active_days keeps min(6, available_days) >= 3 active days.
  3. _filter_activity maps an active day to an active day: it returns "rest" only for "rest".
  So every pool holds at least three non-rest candidates, and k >= 1.

ASSERTED
  - At every available-days value 3-7, in every week (every phase), on constructed profiles outside every cohort and
    across the preference values the filter reads (every ceiling 5-10, low impact, every activity excluded), the
    pool holds at least min(6, available days) non-rest days, behavior_pick returns a non-rest candidate, and its
    action count k is at least 1.
  - A profile outside 3-7 is refused, at 2 and at 8, at construction and through the on-disk loader.
"""
from __future__ import annotations

import copy
import dataclasses

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.profile_loader import _dict_to_profile
from src.simulation import harness_action_space as has
from tests import conftest
from tests import leak_harness as LH

IDX = range(1_620_000, 1_620_012)
RESERVED = list(conftest._RESERVED) + [(conftest.TEST_COHORT_START, conftest.TEST_COHORT_START + conftest.TEST_COHORT_SIZE),
                                       LH.CONFIRMATORY]
ALL_ACTIVITIES = sorted(pc.RPE_BY_ACTIVITY)


@pytest.fixture(scope="module")
def profiles():
    assert all(not (lo <= i < hi) for i in IDX for lo, hi in RESERVED), "a constructed index is in a reserved range"
    return LH.build_profiles(IDX)


def _with(p, **prefs):
    """p with its preferences changed, through the constructor (so validated)."""
    return dataclasses.replace(p, preferences=dataclasses.replace(p.preferences, **prefs))


def _k(pool):
    return len({(c["prescribed_activity_type"], c["prescribed_rpe_target"]) for c in pool
                if c["prescribed_activity_type"] != "rest"})


@pytest.mark.parametrize("avail", [3, 4, 5, 6, 7])
def test_every_pick_pool_holds_a_non_rest_action_at_every_available_days_value(profiles, avail):
    phases, weeks = set(), 0
    for p in profiles:
        variants = [_with(p, available_days_per_week=avail)]
        variants += [_with(p, available_days_per_week=avail, preferred_max_rpe=m) for m in range(5, 11)]
        variants += [_with(p, available_days_per_week=avail, prefers_low_impact=True),
                     _with(p, available_days_per_week=avail, excluded_activity_types=list(ALL_ACTIVITIES))]
        for q in variants:
            for w, phase in MARATHON_PHASE_SCHEDULE.items():
                pool = pc.build_plan_catalog(w, phase, q)
                active = [c for c in pool if c["prescribed_activity_type"] != "rest"]
                assert len(active) >= min(6, avail) >= 3, (q.runner_id, avail, w, [c["prescribed_activity_type"] for c in pool])
                assert _k(pool) >= 1
                pick = has.behavior_pick(pool, q.runner_id, w)
                assert pick["prescribed_activity_type"] != "rest", (q.runner_id, avail, w)
                phases.add(phase)
                weeks += 1
    assert phases == {"base", "build", "peak", "taper"}, phases
    assert weeks == len(profiles) * 9 * len(MARATHON_PHASE_SCHEDULE)


@pytest.mark.parametrize("avail", [2, 8])
def test_a_profile_outside_three_to_seven_available_days_is_refused(profiles, avail):
    p = profiles[0]
    with pytest.raises(ValueError, match=rf"available_days_per_week={avail} outside \[3, 7\]"):
        _with(p, available_days_per_week=avail)
    d = copy.deepcopy(p.to_dict())
    d["preferences"]["available_days_per_week"] = avail
    with pytest.raises(ValueError, match=rf"available_days_per_week={avail} outside \[3, 7\]"):
        _dict_to_profile(d)
    assert _dict_to_profile(copy.deepcopy(p.to_dict())) == p   # the loader path itself works on an in-range profile
