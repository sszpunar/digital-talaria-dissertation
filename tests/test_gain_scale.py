"""
The fitness gain's scale k,
heritage_i = k x TN(384, 202, [100, 1000]), with calibrate_responsiveness following the swept mean in k3.

  (i)    at k = 1 every draw and every state is bit-identical to the construction without the scale (the draw: the
         pinned head draw; the states: the pins in tests/test_history_term.py, at k = 1 given explicitly)
  (ii)   the pre-check: across k, a runner's RunnerPhysiology differs only in
         heritage_gain_ml, responsiveness and fatigue_gain_k3, by the factor k (relative 1e-12); every other field
         is byte-equal
  (iii)  the tuple: (96, 192, 384) mL, the main value a grid point, k exact at each point; unwired but for
         the settings-override mechanism, its one src/ reader
  (iv)   w* and the monotone Rs are invariant across k (convention 3), to 1e-12
  (v)    capacity - 1 on a fixed plan scales by k (relative 1e-12)
  (vi)   the threading: PhysiologyCohort -> for_profile -> the draw, the default read at the cohort's construction
The plants each test fails on: a draw that ignores k; the SD-fixed construction; k3 fixed at the unscaled mean;
k = 1 not exact; a tuple without the main value.
Limits: the runners are the declared test cohort's first N_RUNNERS; the plan is 140 days of one cross-training
session a day at 300 AU (a fixed plan).
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest

from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp
from tests.test_c_reaches_the_draw import assert_head_draw
from tests.test_history_term import cohort

ROOT = Path(__file__).resolve().parents[1]
N_RUNNERS = 60
KS = tuple(gt.heritage_gain_scale_of(m) for m in gt.HERITAGE_GAIN_MEAN_ML_SWEEP)
SCALED = ("heritage_gain_ml", "responsiveness", "fatigue_gain_k3")


@pytest.fixture(scope="module")
def runners():
    return cohort(N_RUNNERS)


def drawn(p, k=None):
    rng = gt.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED)
    if k is None:
        return gt.draw_runner_physiology(rng, p.vo2_proxy)
    return gt.draw_runner_physiology(rng, p.vo2_proxy, heritage_gain_scale=k)


# ---------------------------------------------------------------- (i)
def test_i_at_k_1_the_draw_is_bit_identical(runners):
    # The default draw is the default k's; k 1's identity to the construction without k is pinned by the head draw.
    for p in runners:
        assert drawn(p, gt.HERITAGE_GAIN_SCALE) == drawn(p)
    assert_head_draw({p.runner_id: drawn(p, 1.0) for p in runners[:2]})
    assert gt.central_physiology(heritage_gain_scale=gt.HERITAGE_GAIN_SCALE) == gt.central_physiology()
    assert gt.central_fatigue_gain_k3(heritage_gain_scale=gt.HERITAGE_GAIN_SCALE).hex() == gt.central_fatigue_gain_k3().hex()
    assert gt.HERITAGE_GAIN_SCALE == 1.0


# ---------------------------------------------------------------- (ii)
@pytest.mark.parametrize("k", KS[:-1])
def test_ii_the_pre_check_only_the_three_fields_differ_by_k(runners, k):
    for p in runners:
        a, b = dataclasses.asdict(drawn(p, 1.0)), dataclasses.asdict(drawn(p, k))
        assert {f for f in a if a[f] != b[f]} == set(SCALED)
        for f in SCALED:
            assert b[f] / a[f] == pytest.approx(k, rel=1e-12, abs=0.0)
        for f in set(a) - set(SCALED):
            assert repr(a[f]) == repr(b[f])


# ---------------------------------------------------------------- (iii)
def test_iii_the_tuple():
    sweep = gt.HERITAGE_GAIN_MEAN_ML_SWEEP
    assert sweep == (96.0, 192.0, 384.0)
    assert gt.HERITAGE_GAIN_MEAN_ML in sweep and gt.HERITAGE_GAIN_MEAN_ML == 384.0
    assert KS == (0.25, 0.5, 1.0)
    assert gt.heritage_gain_scale_of(gt.HERITAGE_GAIN_MEAN_ML) == 1.0
    assert gt.heritage_gain_scale_of(gt.HERITAGE_GAIN_MEAN_ML) == gt.HERITAGE_GAIN_SCALE == 1.0


def test_iii_the_tuple_is_unwired():
    # The one src/ reader of the tuple is its registry entry in settings_override, and the endpoints it draws k between
    # are the tuple's, as scales.
    readers = []
    for f in (ROOT / "src").rglob("*.py"):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if "HERITAGE_GAIN_MEAN_ML_SWEEP" in line and not line.lstrip().startswith("#") \
                    and not line.startswith("HERITAGE_GAIN_MEAN_ML_SWEEP = "):
                readers.append((f.relative_to(ROOT).as_posix(), line.strip()))
    assert readers == [("src/simulation/settings_override.py",
                        'Constant("HERITAGE_GAIN_SCALE", _GT, "HERITAGE_GAIN_MEAN_ML_SWEEP", "float",')]
    from src.simulation import settings_override as so
    assert so.endpoints("HERITAGE_GAIN_SCALE") == (min(KS), max(KS)) == (0.25, 1.0)


@pytest.mark.parametrize("bad", (0.0, -0.5, math.nan, math.inf))
def test_iii_a_scale_that_is_not_finite_and_positive_is_refused(bad, runners):
    with pytest.raises(ValueError, match="finite and positive"):
        drawn(runners[0], bad)
    with pytest.raises(ValueError, match="finite and positive"):
        rp.PhysiologyCohort(heritage_gain_scale=bad)


# ---------------------------------------------------------------- (iv)
@pytest.mark.parametrize("k", KS[:-1])
def test_iv_w_star_and_rs_are_invariant_across_k(runners, k):
    for p in runners:
        a, b = drawn(p, 1.0), drawn(p, k)
        assert gt.steady_state_optimum_au_per_day(b) == pytest.approx(gt.steady_state_optimum_au_per_day(a),
                                                                      rel=1e-12, abs=0.0)
        assert gt.monotone_gain_saturation(b) == pytest.approx(gt.monotone_gain_saturation(a), rel=1e-12, abs=0.0)
    c1, ck = gt.central_physiology(heritage_gain_scale=1.0), gt.central_physiology(heritage_gain_scale=k)
    assert gt.steady_state_optimum_au_per_day(ck) == pytest.approx(gt.CENTRAL_OPTIMUM_AU_PER_DAY, rel=1e-12)
    assert gt.steady_state_optimum_au_per_day(c1) == pytest.approx(gt.CENTRAL_OPTIMUM_AU_PER_DAY, rel=1e-12)


# ---------------------------------------------------------------- (v)
def _capacity_minus_one(params, world):
    sessions = [gt.ExecutedSession.cross_train(float(d), 300.0, 3.0) for d in range(140)]
    s = gt.compute_state(sessions, params, 140.0, world=world)
    return (s.fitness_low + s.fitness_high - s.fatigue_low - s.fatigue_high) / params.baseline_vo2max_ml_kg_min


@pytest.mark.parametrize("world", ("turnover", "monotone"))
@pytest.mark.parametrize("k", KS[:-1])
def test_v_capacity_minus_one_on_a_fixed_plan_scales_by_k(runners, k, world):
    for params in [gt.central_physiology(heritage_gain_scale=1.0)] + [drawn(p, 1.0) for p in runners[:20]]:
        scaled = dataclasses.replace(params, heritage_gain_ml=params.heritage_gain_ml * k,
                                     responsiveness=params.responsiveness * k,
                                     fatigue_gain_k3=params.fatigue_gain_k3 * k)
        a = _capacity_minus_one(params, world)
        assert a != 0.0
        assert _capacity_minus_one(scaled, world) / a == pytest.approx(k, rel=1e-9, abs=0.0)
    for p in runners[:20]:
        a = _capacity_minus_one(drawn(p, 1.0), world)
        assert _capacity_minus_one(drawn(p, k), world) / a == pytest.approx(k, rel=1e-9, abs=0.0)
    c = _capacity_minus_one(gt.central_physiology(heritage_gain_scale=1.0), world)
    assert _capacity_minus_one(gt.central_physiology(heritage_gain_scale=k), world) / c == pytest.approx(k, rel=1e-9)


# ---------------------------------------------------------------- (vi)
def test_vi_k_is_threaded_and_read_at_the_cohorts_construction(runners, monkeypatch):
    p = runners[0]
    for k in KS:
        assert rp.PhysiologyCohort(heritage_gain_scale=k).of(p).params == drawn(p, k)
        assert rp.SimulatedPhysiology.for_profile(p, heritage_gain_scale=k).params == drawn(p, k)

    cohort_a = rp.PhysiologyCohort()
    assert cohort_a.heritage_gain_scale == 1.0
    monkeypatch.setattr(gt, "HERITAGE_GAIN_SCALE", 0.5)
    assert cohort_a.of(p).params == drawn(p, 1.0)
    assert rp.PhysiologyCohort().of(p).params == drawn(p, 0.5)
