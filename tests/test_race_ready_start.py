"""Every runner's starting `performance` is exactly 1.0.

A runner counts as less race-ready when their modeled race-day performance is below their own starting performance,
by any amount. The quantity is PhysiologicalState.performance (capacity / economy_factor), the field
SimulatedPhysiology.race_day_state reads at race_speed_kmh. Its starting value, the state on the morning of day 0
before any session, is exactly 1.0 for every runner (capacity 1 + 0 / v, and economy_factor 1
because the initial fill makes K(0) = B). This test checks that on generator-built runners in both worlds, at the race
speed the race-day read uses and at the strength reference speed. No reporting code is built here.
"""
from __future__ import annotations

import pytest

from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp
from tests import leak_harness as LH

IDX = list(range(7_990_000, 7_990_300))


@pytest.fixture(scope="module")
def profiles():
    from tests import conftest as CF
    for lo, hi in CF._RESERVED + ((CF.TEST_COHORT_START, CF.TEST_COHORT_START + CF.TEST_COHORT_SIZE), LH.CONFIRMATORY):
        assert not any(lo <= i < hi for i in IDX), (lo, hi)
    return LH.build_profiles(IDX)


@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_every_runners_starting_performance_is_exactly_one(profiles, world):
    off = []
    for p in profiles:
        phys = rp.SimulatedPhysiology.for_profile(p, world=world)
        for speed in (phys.race_speed_kmh, gt.STRENGTH_SPEED_REFERENCE_KMH):
            s = phys._tracker.state_at(0.0, speed)
            if s.performance != 1.0:
                off.append((p.runner_id, speed, s.performance))
    assert off == [], off[:5]
    assert len(profiles) == 300


def test_the_race_day_read_is_the_same_quantity_at_the_same_speed():
    """race_day_state is state_at(race_day, race_speed_kmh): the start and the race day are one field, at one speed."""
    from src.data_gen.profile_generator import build_profiles
    from src.simulation import race_day as rd
    phys = rp.SimulatedPhysiology.for_profile(build_profiles(1)[0])
    assert phys.race_day_state() == phys._tracker.state_at(rd.RACE_DAY, phys.race_speed_kmh)
