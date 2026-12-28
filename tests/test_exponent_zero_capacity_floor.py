"""
DIMINISHING_RETURNS_EXPONENT = 0 and
STRICT_CAPACITY_FLOOR.

AT-1p is a property test: for each of the 3,000 drawn
records, w* evaluated on records identical except baseline VO2max (32.1, 65.0
and one interior value, the midpoint 48.55) must be BIT-IDENTICAL. Exact
equality on the IEEE-754 bytes, no tolerance.
"""

from __future__ import annotations

import dataclasses
import struct

import numpy as np
import pytest

from src.data_gen.profile_generator import COHORT_SIZE, build_profiles
from src.simulation import ground_truth_physiology as g
from src.simulation import runner_physiology as rp
from src.simulation.ground_truth_physiology import ExecutedSession as S

AT1P_BASELINES = (32.1, 48.55, 65.0)     # the extremes and their midpoint
BASE_VO2 = 45.0                          # fixture value for the floor tests
EASY = 4
RUN_MPS = 2.5


@pytest.fixture(scope="module")
def profiles():
    ps = build_profiles(COHORT_SIZE)
    assert len(ps) == 3000 and ps[0].runner_id == "r00000" and ps[-1].runner_id == "r02999"
    return ps


@pytest.fixture(scope="module")
def records(profiles):
    return [rp.SimulatedPhysiology.for_profile(p).params for p in profiles]


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _at1p_differing_pairs(records) -> int:
    differing = 0
    for q in records:
        b = [_bits(g.steady_state_optimum_au_per_day(
            dataclasses.replace(q, baseline_vo2max_ml_kg_min=v))) for v in AT1P_BASELINES]
        differing += (b[0] != b[1]) + (b[0] != b[2]) + (b[1] != b[2])
    return differing


# --- AT-1p ---------------------------------------------------------------------

def test_at1p_w_star_is_bit_identical_across_baseline(records):
    assert g.DIMINISHING_RETURNS_EXPONENT == 0
    assert len(records) == 3000
    assert _at1p_differing_pairs(records) == 0


def test_at1p_bites_when_the_exponent_is_put_back_to_one(records, monkeypatch):
    monkeypatch.setattr(g, "DIMINISHING_RETURNS_EXPONENT", 1.0)
    assert _at1p_differing_pairs(records) > 0


# --- w* after the change ----------------------------------------------------------

@pytest.mark.parametrize("central", [350.0, 400.0])
def test_w_star_is_proportional_to_the_central_value(profiles, records, central):
    for p, q in zip(profiles, records):
        redrawn = g.draw_runner_physiology(g.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED), p.vo2_proxy,
                                           central_optimum_au_per_day=central)
        w300 = g.steady_state_optimum_au_per_day(q)
        assert g.steady_state_optimum_au_per_day(redrawn) == pytest.approx(w300 * central / 300.0, rel=1e-12)


def test_w_star_heterogeneity_survives(records):
    w = np.array([g.steady_state_optimum_au_per_day(q) for q in records])
    p5, p95 = np.percentile(w, [5, 95])
    print(f"w* at 300 over {w.size} records: p5 {p5:.4f} p95 {p95:.4f} p95/p5 {p95 / p5:.4f}")
    assert np.unique(w).size == w.size
    assert p95 / p5 > 2.0


# --- the capacity floor --------------------------------------------------------------

def _overdose() -> list:
    return [S.run(float(d), 20000.0, EASY, 5.0, RUN_MPS) for d in range(30)]


def test_study_path_is_the_clamp_by_default():
    # The strict mode is set explicitly here.
    assert g.STRICT_CAPACITY_FLOOR is False
    assert g.PhysiologyTracker(g.central_physiology(BASE_VO2))._strict_capacity_floor is False
    assert g.PhysiologyTracker(g.central_physiology(BASE_VO2), strict_capacity_floor=True)._strict_capacity_floor is True


def test_study_default_clamps_the_overdose():
    assert g.compute_state(_overdose(), g.central_physiology(BASE_VO2), 30.0).performance == 0.0


def test_capacity_floor_assertion_raises_rather_than_clamping(monkeypatch):
    monkeypatch.setattr(g, "STRICT_CAPACITY_FLOOR", True)   # the strict mode; the study default is the clamp
    with pytest.raises(AssertionError, match="STRICT_CAPACITY_FLOOR"):
        g.compute_state(_overdose(), g.central_physiology(BASE_VO2), 30.0)


def test_product_path_still_clamps():
    p = g.central_physiology(BASE_VO2)
    tracker = g.PhysiologyTracker(p, strict_capacity_floor=False)
    for s in _overdose():
        tracker.add(s)
    st = tracker.state_at(30.0)
    raw = 1.0 + (st.fitness_low + st.fitness_high - st.fatigue_low - st.fatigue_high) / p.baseline_vo2max_ml_kg_min
    assert raw < 0.0
    assert st.performance == 0.0


def test_module_flag_off_is_the_clamp(monkeypatch):
    monkeypatch.setattr(g, "STRICT_CAPACITY_FLOOR", False)
    assert g.compute_state(_overdose(), g.central_physiology(BASE_VO2), 30.0).performance == 0.0


def test_floor_assertion_changes_nothing_above_the_floor():
    p = g.central_physiology(BASE_VO2)
    log = [S.run(float(d), 300.0, EASY, 5.0, RUN_MPS) for d in range(60)]
    strict = g.PhysiologyTracker(p, strict_capacity_floor=True)   # explicit: the default is the clamp
    clamp = g.PhysiologyTracker(p, strict_capacity_floor=False)
    for s in log:
        strict.add(s)
        clamp.add(s)
    a, b = strict.state_at(60.0), clamp.state_at(60.0)
    assert a.performance > 0.0
    assert dataclasses.astuple(a) == dataclasses.astuple(b)
