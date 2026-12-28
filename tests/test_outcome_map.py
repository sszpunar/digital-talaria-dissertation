"""
test_outcome_map.py
-------------------
The state-to-outcome map and the old-scale deletions. Every test executes the
code it names.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.data_gen.wearable_data import WearableSimulator
from src.models.tfn import performance_predictor as pp
from src.models.tfn.banister_encoder import BanisterState, DECAY_FATIGUE, DECAY_FITNESS


def _cohort_like(n: int = 400, seed: int = 0):
    """Plausible week-20 states and baseline VDOTs, for calibration tests."""
    rng = np.random.default_rng(seed)
    load = rng.gamma(4.0, 120.0, size=n)
    return load * 40.0, load * 14.0, rng.uniform(20.0, 50.0, size=n)


def test_banister_weights_match_the_encoder_recursion():
    x = np.random.default_rng(1).uniform(0, 600, size=140)
    for tau, decay in ((pp.TAU_FITNESS, DECAY_FITNESS), (pp.TAU_FATIGUE, DECAY_FATIGUE)):
        s = 0.0
        for v in x:
            s = s * decay + v
        assert math.isclose(pp.banister_final(x, tau), s, rel_tol=1e-12)


def test_lags_at_the_reference_cell():
    assert round(pp.break_even_lag(45.0, 15.0), 1) == 15.6
    assert round(pp.peak_lag(45.0, 15.0), 1) == 40.3


def test_candidacy_excludes_inverted_pairs():
    assert all(pp.is_candidate(f, g) for f, g in pp.TAU_PAIR_CELLS)
    assert not pp.is_candidate(14.0, 15.0)
    assert not pp.is_candidate(7.0, 15.0)
    assert not pp.is_candidate(15.0, 15.0)
    with pytest.raises(ValueError):
        pp.derive_outcome_calibration(*_cohort_like(), 14.0, 15.0)


def test_impulse_response_crosses_zero_at_the_break_even_lag():
    for tau_f, tau_g in pp.TAU_PAIR_CELLS:
        t_n = pp.break_even_lag(tau_f, tau_g)
        response = lambda t: (pp.K_FITNESS * math.exp(-t / tau_f)
                              - pp.K_FATIGUE * math.exp(-t / tau_g))
        assert response(0.5 * t_n) < 0.0 < response(1.5 * t_n)


def test_one_scale_in_the_cited_ratio():
    fit, fat, vdots = _cohort_like()
    cal = pp.derive_outcome_calibration(fit, fat, vdots, 45.0, 15.0)
    assert math.isclose(cal.fatigue_divisor / cal.fitness_divisor,
                        pp.K_FITNESS / pp.K_FATIGUE, rel_tol=1e-12)
    v = cal.reference_vdot
    t = lambda dv: pp.daniels.race_time_from_vdot(pp.MARATHON_KM, v + dv)
    lever = (t((cal.fitness.span_lo - cal.fitness.reference) / cal.fitness_divisor)
             - t((cal.fitness.span_hi - cal.fitness.reference) / cal.fitness_divisor))
    assert math.isclose(lever, pp.C4_LEVER_MIN, rel_tol=1e-9)


def test_map_is_baseline_at_both_references():
    fit, fat, vdots = _cohort_like()
    cal = pp.derive_outcome_calibration(fit, fat, vdots, 45.0, 15.0)
    assert math.isclose(pp.predicted_marathon_time(250.0, cal.fitness.reference,
                                                   cal.fatigue.reference, cal), 250.0,
                        rel_tol=1e-9)
    # More fatigue is slower, more fitness faster.
    slow = pp.predicted_marathon_time(250.0, cal.fitness.reference, cal.fatigue.span_hi, cal)
    fast = pp.predicted_marathon_time(250.0, cal.fitness.span_hi, cal.fatigue.reference, cal)
    assert slow > 250.0 > fast


def test_to_array_is_unclipped():
    arr = BanisterState(fitness=12000.0, fatigue=3500.0, readiness=-4000.0).to_array()
    assert arr.tolist() == [12000.0, 3500.0, -4000.0]


def test_injury_fatigue_term_is_held_off(test_cohort):
    """The deleted normalizers leave the term at its no-state value."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
    profile = test_cohort[0]
    history = [PerformanceLog(
        runner_id=profile.runner_id, week_number=w, day_number=d,
        training_phase=MARATHON_PHASE_SCHEDULE[w], prescribed_activity_type="easy_run",
        prescribed_distance_mi=5.0, prescribed_duration_min=50.0, prescribed_rpe_target=5,
        prescribed_weekly_volume_mi=30.0, weekly_volume_at_entry_mi=0.0,
        actual_distance_mi=5.0, actual_duration_min=50.0, actual_rpe_reported=5,
        adherence_status="full", adherence_score=0.9, progressive_overload_compliant=True,
        periodization_compliant=True, ten_percent_rule_compliant=True)
        for w in range(1, 7) for d in range(1, 7)]
    predictor = pp.PerformancePredictor()
    for state in (None, BanisterState(0.0, 0.0, 0.0),
                  BanisterState(20000.0, 9000.0, -5000.0)):
        traj = predictor._predict_injury_trajectory(profile, history, 6, state, [])
        assert traj.explanation["fatigue_risk"] == 0.20


def test_wearable_has_no_strain_and_no_ceiling(test_cohort):
    """No strain score; the 120-minute ceiling is gone, the floor stays."""
    durations = []
    for profile in test_cohort[:300]:
        for week in (1, 20):
            load = WearableSimulator.generate(profile, week_number=week, day_number=2).training_load
            assert load.strain_score is None
            durations.append(load.hr_zone_2_min / 0.40)
    durations = np.array(durations)
    assert durations.min() >= 19.9
    assert (durations > 120.5).any()
