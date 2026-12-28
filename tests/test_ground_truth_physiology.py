"""
Shape tests for the ground-truth physiology.

These check the shapes the literature predicts, not specific numbers. No
simulation run is involved.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.data_gen import profile_generator as pg
from src.data_gen import training_load
from src.simulation import ground_truth_physiology as g
from src.simulation import runner_physiology as rp
from src.simulation.ground_truth_physiology import ExecutedSession as S
from src.simulation.injury_hazard import RunnerHazardParams

BASE_VO2 = 45.0     # mL/kg/min; fixture value only, a profile supplies it at wiring time
HOUR = 1.0 / 24.0
EASY, HARD = 4, 8   # goal RPEs either side of the zone cut
RUN_MPS = 2.5       # fixture run speed: every run carries one


@pytest.fixture(scope="module")
def central() -> g.RunnerPhysiology:
    return g.central_physiology(BASE_VO2)


@pytest.fixture(scope="module")
def drawn() -> list[g.RunnerPhysiology]:
    rng = np.random.default_rng(20261104)
    return [g.draw_runner_physiology(rng, BASE_VO2) for _ in range(25)]


def _steady(load: float, days: int = 140, goal_rpe: float = EASY) -> list[g.ExecutedSession]:
    return [S.run(float(d), load, goal_rpe, 5.0, RUN_MPS) for d in range(days)]


# --- fitness rises with a delay ---------------------------------------------

def test_fitness_rises_with_delay_not_on_the_session(central):
    log = [S.run(10.0, 300.0, EASY, 5.0, RUN_MPS)]
    at_session = g.compute_state(log, central, 10.0)
    assert at_session.fitness == 0.0
    assert at_session.fatigue_metabolic > 0.0                 # fatigue does act at once

    times = np.arange(10.0, 70.0, 0.25)
    fitness = [g.compute_state(log, central, t).fitness for t in times]
    peak = int(np.argmax(fitness))
    assert times[peak] - 10.0 > 2.0                    # a delayed peak, not a jump
    assert fitness[4] < fitness[peak]


def test_fitness_delay_holds_for_every_drawn_runner(drawn):
    for p in drawn:
        k = g.fitness_kernel(np.array([0.0, 1.0, 10.0]), p.tau_fitness_d, p.tau_rise_d)
        assert k[0] == 0.0 and 0.0 < k[1] < k[2]


# --- inverted-U --------------------------------------------------------------

def test_more_load_stops_helping_past_some_point(central):
    # Doses are fractions of THIS runner's own
    # w*, at most 2.0x, staying below where STRICT_CAPACITY_FLOOR is supposed to bind.
    w_star = g.steady_state_optimum_au_per_day(central)
    loads = [f * w_star for f in (0.125, 0.25, 0.5, 1.0, 1.5, 2.0)]
    net = [g.compute_state(_steady(w), central, 140.0) for w in loads]
    net = [s.fitness - s.fatigue_metabolic for s in net]
    best = int(np.argmax(net))
    assert 0 < best < len(loads) - 1                   # interior maximum
    assert net[-1] < net[best]


def test_inverted_u_is_present_for_drawn_runners(drawn):
    # Doses are fractions of each runner's own
    # w*, at most 2.0x.
    for p in drawn[:10]:
        w_star = g.steady_state_optimum_au_per_day(p)
        loads = [f * w_star for f in (0.01, 0.03, 0.1, 0.3, 1.0, 2.0)]
        states = [g.compute_state(_steady(w, days=84), p, 84.0) for w in loads]
        net = [s.fitness - s.fatigue_metabolic for s in states]
        best = int(np.argmax(net))
        assert 0 < best < len(loads) - 1


def test_fatigue_per_unit_load_rises_with_load(central):
    # Busso's direction: fatigue accumulates faster when recent load is high.
    per_unit = [g.compute_state(_steady(w), central, 140.0).fatigue_metabolic / w for w in (50, 200, 800)]
    assert per_unit[0] < per_unit[1] < per_unit[2]


# --- Busso's steady-state optimum: fixed per runner -------------------------

def _steady_net(p: g.RunnerPhysiology, w: float, n: int = 1200,
                prior: list[g.ExecutedSession] | None = None) -> float:
    """Fitness minus metabolic fatigue after n days at w a day, after ``prior``."""
    t0 = 0.0 if not prior else prior[-1].day + 1.0
    log = list(prior or []) + [S.run(t0 + d, w, EASY, 5.0, RUN_MPS) for d in range(n)]
    s = g.compute_state(log, p, t0 + n)
    return s.fitness - s.fatigue_metabolic


@pytest.mark.parametrize("which", ["central", "drawn"])
def test_busso_optimum_identity_is_traced(central, drawn, which):
    # The steady state of the model is exactly k1*S1*w - k3*S2*S3*w^2 (lags
    # 1.. for the stores, 0.. for the gain), so the brute-force argmax over a
    # grid must sit at the formula, with diminishing returns at its declared
    # exponent (not switched off).
    p = central if which == "central" else drawn[3]
    w_star = g.steady_state_optimum_au_per_day(p)
    grid = (0.8, 0.9, 1.0, 1.1, 1.2)
    net = [_steady_net(p, f * w_star) for f in grid]
    assert int(np.argmax(net)) == 2
    s1, s2, s3 = g.lag_sums(p.tau_fitness_d, p.tau_rise_d, p.tau_fatigue_d, p.fatigue_gain_tau_d)
    assert net[2] == pytest.approx(
        p.fitness_gain_k1 * s1 * w_star - p.fatigue_gain_k3 * s2 * s3 * w_star ** 2, rel=1e-6)


def test_optimum_does_not_move_with_training_history(central):
    # A runner who has just finished a heavy 20-week block and the same runner
    # fresh have the same brute-force argmax: the optimum is a property of the
    # runner, not of their current fitness.
    w_star = g.steady_state_optimum_au_per_day(central)
    heavy = [S.run(float(d), 2.0 * w_star, EASY, 8.0, RUN_MPS) for d in range(140)]
    grid = (0.8, 0.9, 1.0, 1.1, 1.2)
    fresh = [_steady_net(central, f * w_star, n=400) for f in grid]
    trained = [_steady_net(central, f * w_star, n=400, prior=heavy) for f in grid]
    assert int(np.argmax(fresh)) == int(np.argmax(trained)) == 2
    # The history adds a w-independent residual and nothing else.
    diffs = np.array(trained) - np.array(fresh)
    assert np.ptp(diffs) <= 1e-9 * max(abs(x) for x in fresh)


def test_optimum_is_invariant_to_baseline_at_the_adopted_exponent(central):
    """w* reads no baseline VO2max at DIMINISHING_RETURNS_EXPONENT = 0.

    The adopted exponent is 0, which removes the (V_REF / V) factor from k1.

    LOAD-BEARING BEYOND THIS FILE: w* reads no profile field. A silent return
    of the factor would falsify that, and test_baseline_machinery_is_still_live
    below is what would catch it.
    """
    assert g.DIMINISHING_RETURNS_EXPONENT == 0.0
    fitter = dataclasses.replace(central, baseline_vo2max_ml_kg_min=2.0 * BASE_VO2)
    assert g.steady_state_optimum_au_per_day(fitter) == pytest.approx(
        g.steady_state_optimum_au_per_day(central))


@pytest.mark.parametrize("exponent,fitter_is_lower", [(0.5, True), (-0.5, False)])
def test_baseline_machinery_is_still_live(central, monkeypatch, exponent,
                                          fitter_is_lower):
    """The constant and the factor are kept, not deleted
    (in ground_truth_physiology.py), so a non-zero exponent must still
    move w*. Without this leg, the invariance test above would pass just as
    well if the factor had been removed from the code outright.

    The exponent is read in the property body at call time, so monkeypatching
    the module constant reaches it. Both values come from
    DIMINISHING_RETURNS_EXPONENT_SWEEP, which is asserted.
    """
    assert exponent in g.DIMINISHING_RETURNS_EXPONENT_SWEEP
    monkeypatch.setattr(g, "DIMINISHING_RETURNS_EXPONENT", exponent)
    fitter = dataclasses.replace(central, baseline_vo2max_ml_kg_min=2.0 * BASE_VO2)
    lower = (g.steady_state_optimum_au_per_day(fitter)
             < g.steady_state_optimum_au_per_day(central))
    assert lower is fitter_is_lower


def test_central_optimum_sits_at_its_declared_value():
    p = g.central_physiology(g.HERITAGE_REFERENCE_BASELINE_ML_KG_MIN)
    assert g.steady_state_optimum_au_per_day(p) == pytest.approx(g.CENTRAL_OPTIMUM_AU_PER_DAY)


def test_central_optimum_follows_its_sweep():
    ref = g.central_physiology(g.HERITAGE_REFERENCE_BASELINE_ML_KG_MIN)
    for w in g.CENTRAL_OPTIMUM_AU_PER_DAY_SWEEP:
        p = dataclasses.replace(ref, fatigue_gain_k3=g.central_fatigue_gain_k3(w))
        assert g.steady_state_optimum_au_per_day(p) == pytest.approx(w)


# --- diminishing returns on baseline: RETIRED at the adopted exponent, and
# --- the machinery kept and still asserted ----------------------------------

def _gains(central, monkeypatch_exponent=None):
    session = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS)]
    fitter = dataclasses.replace(central, baseline_vo2max_ml_kg_min=1.5 * BASE_VO2)
    fittest = dataclasses.replace(central, baseline_vo2max_ml_kg_min=2.0 * BASE_VO2)
    return [g.compute_state(session, p, 15.0).fitness
            for p in (central, fitter, fittest)]


def test_gain_per_unit_dose_is_invariant_to_baseline_at_the_adopted_exponent(central):
    """Per-runner heterogeneity in the fitness amplitude survives through the
    drawn responsiveness alone.
    """
    assert g.DIMINISHING_RETURNS_EXPONENT == 0.0
    gains = _gains(central)
    assert gains[0] > 0.0
    assert gains[1] == pytest.approx(gains[0])
    assert gains[2] == pytest.approx(gains[0])


def test_gain_per_unit_dose_shrinks_as_baseline_rises_at_a_positive_exponent(
        central, monkeypatch):
    """The retired behavior, kept as the factor's liveness check. This is the
    assertion the test above replaced; it belongs here rather than deleted,
    because deleting it would let the factor be removed from the code with
    only a passing invariance test to show for it.
    """
    monkeypatch.setattr(g, "DIMINISHING_RETURNS_EXPONENT", 0.5)
    gains = _gains(central)
    assert gains[0] > gains[1] > gains[2] > 0.0


def test_gain_per_unit_dose_does_not_shrink_with_accumulated_training(central):
    # Diminishing returns reads the fixed baseline, so a session's marginal
    # fitness is the same whether the runner is fresh or 100 days trained.
    fresh = g.compute_state([S.run(0.0, 300.0, EASY, 5.0, RUN_MPS)], central, 15.0).fitness
    block = _steady(300.0, days=100)
    extra = S.run(100.0, 300.0, EASY, 5.0, RUN_MPS)
    trained = (g.compute_state(block + [extra], central, 115.0).fitness
               - g.compute_state(block, central, 115.0).fitness)
    assert trained == pytest.approx(fresh, rel=1e-9)


def test_heritage_draw_is_realized_on_the_reference_protocol(drawn):
    protocol = g.heritage_reference_protocol()
    for p in drawn[:6]:
        probe = dataclasses.replace(
            p, baseline_vo2max_ml_kg_min=g.HERITAGE_REFERENCE_BASELINE_ML_KG_MIN, fatigue_gain_k3=0.0)
        realized = g.compute_state(protocol, probe, 7.0 * g.HERITAGE_PROTOCOL_WEEKS).fitness
        assert realized == pytest.approx(p.heritage_gain_ml / g.HERITAGE_REFERENCE_MASS_KG, rel=1e-8)


def test_heritage_draw_excludes_near_permanent_non_responders():
    rng = np.random.default_rng(23)
    gains = [g.draw_runner_physiology(rng, BASE_VO2).heritage_gain_ml for _ in range(3000)]
    # The floor and ceiling in force are k x the constants (k = HERITAGE_GAIN_SCALE).
    k = g.HERITAGE_GAIN_SCALE
    assert min(gains) >= k * g.HERITAGE_GAIN_FLOOR_ML > 0.0
    assert max(gains) <= k * g.HERITAGE_GAIN_MAX_ML


# --- per-runner draws inside declared ranges ---------------------------------

def test_draws_land_inside_declared_ranges():
    rng = np.random.default_rng(7)
    draws = [g.draw_runner_physiology(rng, BASE_VO2) for _ in range(2000)]
    lo, hi = g.TAU_FITNESS_RANGE_D
    assert all(lo <= d.tau_fitness_d <= hi for d in draws)
    lo, hi = g.TAU_FATIGUE_RANGE_D
    assert all(lo <= d.tau_fatigue_d <= hi for d in draws)
    # The bounds in force are k x the constants.
    lo, hi = g.HERITAGE_GAIN_SCALE * g.HERITAGE_GAIN_FLOOR_ML, g.HERITAGE_GAIN_SCALE * g.HERITAGE_GAIN_MAX_ML
    assert all(lo <= d.heritage_gain_ml <= hi for d in draws)
    lo, hi = g.STRENGTH_ECONOMY_GAIN_RANGE
    assert all(lo <= d.strength_economy_gain <= hi for d in draws)
    lo, hi = g.PERFORMANCE_NOISE_CV_RANGE
    assert all(lo <= d.noise_cv <= hi for d in draws)
    assert all(d.fatigue_gain_k3 > 0.0 for d in draws)
    assert all(d.fatigue_sensitivity > 0.0 and d.intensity_tolerance > 0.0 for d in draws)
    assert all(d.tau_rise_d == g.TAU_RISE_D for d in draws)
    assert all(d.fatigue_gain_tau_d == g.FATIGUE_GAIN_TAU_D for d in draws)
    for field in ("tau_fitness_d", "fatigue_gain_k3", "responsiveness",
                  "fatigue_sensitivity", "intensity_tolerance", "noise_cv"):
        assert np.std([getattr(d, field) for d in draws]) > 0.0


def test_tau_draws_respect_the_ordering_constraint():
    rng = np.random.default_rng(13)
    draws = [g.draw_runner_physiology(rng, BASE_VO2) for _ in range(3000)]
    assert all(d.tau_fatigue_d <= d.tau_fitness_d for d in draws)
    with pytest.raises(ValueError):
        dataclasses.replace(draws[0], tau_fitness_d=10.0, tau_fatigue_d=20.0)


def test_fatigue_gain_draw_has_declared_dispersion():
    # Lognormal at the declared CV: SD(log B) = sqrt(log(1 + CV^2)), a
    # well-behaved estimator where the sample CV itself is heavy-tailed.
    # The dispersion is that of the fatigue AMPLITUDE B = k3 * S2(own tau_fatigue),
    # drawn at Busso's CV, and its mean is at the central amplitude.
    rng = np.random.default_rng(11)
    draws = [g.draw_runner_physiology(rng, BASE_VO2) for _ in range(3000)]
    b = np.array([p.fatigue_gain_k3 * g.lag_sums(p.tau_fitness_d, p.tau_rise_d, p.tau_fatigue_d,
                                                 p.fatigue_gain_tau_d)[1] for p in draws])
    b_central = g.central_fatigue_gain_k3() * g.lag_sums(
        g.TAU_FITNESS_MEAN_D, g.TAU_RISE_D, g.TAU_FATIGUE_MEAN_D, g.FATIGUE_GAIN_TAU_D)[1]
    sigma = math.sqrt(math.log1p(g.FATIGUE_GAIN_CV ** 2))
    assert np.log(b).std() == pytest.approx(sigma, rel=0.05)
    assert np.exp(np.log(b).mean() + 0.5 * sigma ** 2) == pytest.approx(b_central, rel=0.08)


def test_hash_stream_is_reproducible_and_runner_specific():
    a = g.draw_runner_physiology(g.physiology_rng("r001", 3), BASE_VO2)
    b = g.draw_runner_physiology(g.physiology_rng("r001", 3), BASE_VO2)
    c = g.draw_runner_physiology(g.physiology_rng("r002", 3), BASE_VO2)
    assert a == b and a != c


# --- the zone cut and two channels ------------------------------------------

def test_zone_cut_is_zone_3_by_goal_rpe():
    cut = training_load.is_high_intensity
    assert not cut(3) and not cut(4)                   # Zone 1
    assert not cut(5) and not cut(6)                   # Zone 2
    assert cut(7) and cut(9)                           # Zone 3
    assert S.run(0.0, 100.0, 6, 3.0, RUN_MPS).high_load == 0.0
    assert S.run(0.0, 100.0, 7, 3.0, RUN_MPS).low_load == 0.0


def test_channels_have_different_time_courses_for_same_load(central):
    times = np.arange(0.0, 120.0, 0.5)
    low = [S.run(0.0, 400.0, EASY, 5.0, RUN_MPS)]
    high = [S.run(0.0, 400.0, HARD, 5.0, RUN_MPS)]
    f_low = np.array([g.compute_state(low, central, t).fitness for t in times])
    f_high = np.array([g.compute_state(high, central, t).fitness for t in times])
    assert g.compute_state(low, central, 5.0).fitness_high == 0.0
    assert g.compute_state(high, central, 5.0).fitness_low == 0.0
    assert times[np.argmax(f_low)] != times[np.argmax(f_high)]
    ratio = f_high[2:] / f_low[2:]
    assert ratio.max() - ratio.min() > 0.1             # not one curve rescaled

    d_low = np.array([g.compute_state(low, central, t).fatigue_metabolic for t in times])
    d_high = np.array([g.compute_state(high, central, t).fatigue_metabolic for t in times])
    assert d_low[0] == pytest.approx(d_high[0])
    assert not np.allclose(d_low, d_high)


# --- mechanical load ---------------------------------------------------------

def test_distance_form_is_superlinear_in_distance():
    # The distance form is the ACTIVE path.
    # The flag is not patched: this runs on the module's own default.
    assert g.mechanical_load(20.0) > 4.0 * g.mechanical_load(5.0)
    assert g.mechanical_load(10.0) == pytest.approx(2.0 * g.mechanical_load(5.0))  # below the bend
    per_mile = [g.mechanical_load(d) / d for d in (5.0, 13.0, 16.0, 20.0, 26.2)]
    assert np.all(np.diff(per_mile) >= 0.0) and per_mile[-1] > per_mile[0]
    assert g.mechanical_load(20.0, 2.5) == g.mechanical_load(20.0) == g.mechanical_load(20.0, 4.5)


# Spec checks, on the ACTIVE path: the bare function and the load an
# executed run actually carries, at several speeds. Not patched.
LIVE_SPEC_SPEEDS_MPS = (2.0, RUN_MPS, 3.5, 5.0)


def test_live_spec_section_5_twenty_over_four_miles_is_6_84():
    # Mechanical load adds a second superlinear term: 6.84 times for the same
    # 5 times distance (4 -> 20 mi).
    assert round(g.mechanical_load(20.0) / g.mechanical_load(4.0), 2) == 6.84
    for v in LIVE_SPEC_SPEEDS_MPS:
        ratio = S.run(0.0, 300.0, EASY, 20.0, v).mechanical_load \
            / S.run(0.0, 300.0, EASY, 4.0, v).mechanical_load
        assert round(ratio, 2) == 6.84, v


def test_live_spec_section_9_1a_twenty_miles_exceeds_four_times_five():
    # Mechanical load for a 20-mile run exceeds four times a 5-mile run.
    assert g.mechanical_load(20.0) > 4.0 * g.mechanical_load(5.0)
    for v in LIVE_SPEC_SPEEDS_MPS:
        assert S.run(0.0, 300.0, EASY, 20.0, v).mechanical_load \
            > 4.0 * S.run(0.0, 300.0, EASY, 5.0, v).mechanical_load, v


def test_mechanical_load_reaches_state_only_from_runs(central):
    log = [S.run(0.0, 600.0, EASY, 20.0, RUN_MPS), S.cross_train(1.0, 600.0), S.strength(2.0)]
    s = g.compute_state(log, central, 3.0)
    assert s.mechanical_load_7d == pytest.approx(g.mechanical_load(20.0, RUN_MPS))
    assert s.running_mi_7d == 20.0


# --- strength ----------------------------------------------------------------

def test_strength_session(central):
    runs = [S.run(float(d), 300.0, EASY, 5.0, RUN_MPS) for d in range(0, 20, 2)]
    t0 = 20.0
    with_strength = runs + [S.strength(t0)]

    before = g.compute_state(runs, central, t0 + HOUR)
    cost_1h = g.compute_state(with_strength, central, t0 + HOUR)
    cost_8h = g.compute_state(with_strength, central, t0 + 8 * HOUR)
    cost_24h = g.compute_state(with_strength, central, t0 + 24 * HOUR)

    assert cost_24h.economy_gain > 0.0 and before.economy_gain == 0.0
    assert cost_1h.economy_acute_cost > cost_24h.economy_acute_cost
    assert cost_8h.economy_acute_cost > cost_24h.economy_acute_cost
    assert cost_1h.neuromuscular_cost > cost_24h.neuromuscular_cost > 0.0
    assert (cost_24h.neuromuscular_cost / cost_1h.neuromuscular_cost
            > cost_24h.economy_acute_cost / cost_1h.economy_acute_cost)
    for t in (t0 + HOUR, t0 + 3.0, t0 + 30.0):
        a = g.compute_state(runs, central, t)
        b = g.compute_state(with_strength, central, t)
        # Equal to rounding: the tracker's clock steps differ between the logs.
        assert (a.fitness_low, a.fitness_high, a.fatigue_low, a.fatigue_high) == pytest.approx(
               (b.fitness_low, b.fitness_high, b.fatigue_low, b.fatigue_high), rel=1e-12)
        assert a.mechanical_load_7d == b.mechanical_load_7d
    assert before.hazard_multiplier == 1.0
    assert cost_24h.hazard_multiplier < 1.0


def test_strength_credit_saturates_in_weekly_frequency(central):
    t = 27.9
    gains = [g.compute_state([S.strength(t - 0.1 - 2.0 * i) for i in range(n)], central, t)
             .economy_gain for n in range(0, 13)]
    assert gains[0] == 0.0 < gains[1]
    assert np.all(np.diff(gains) >= 0.0)
    assert gains[-1] == gains[-2]                      # flat past saturation


def test_strength_credit_accrues_rather_than_arriving_whole(central):
    one = g.compute_state([S.strength(0.0)], central, 1.0).economy_gain
    sustained = g.compute_state([S.strength(3.5 * k) for k in range(8)], central, 26.0).economy_gain
    assert 0.0 < one < sustained


def test_strength_credit_blind_to_cumulative_weeks(central):
    four_weeks = [S.strength(100.0 + 3.5 * k) for k in range(8)]
    ten_weeks = [S.strength(58.0 + 3.5 * k) for k in range(12)] + four_weeks
    t = 128.0
    assert g.compute_state(four_weeks, central, t).economy_gain == \
           g.compute_state(ten_weeks, central, t).economy_gain


def test_speed_scaled_credit_stays_inside_blagrove_band(drawn):
    lo, hi = g.STRENGTH_ECONOMY_GAIN_RANGE
    speeds = np.arange(3.0, 35.0, 0.5)
    for p in drawn:
        credit = [g.strength_economy_credit(p, v) for v in speeds]
        assert all(lo <= c <= hi for c in credit)
        assert np.all(np.diff(credit) >= 0.0)          # still rises with speed
    saturated = [S.strength(20.0 - 3.5 * k) for k in range(8)]
    for p in drawn:
        for v in (4.0, 12.0, 30.0):
            assert g.compute_state(saturated, p, 20.5, speed_kmh=v).economy_gain <= hi


def test_strength_credit_is_speed_scaled(central):
    log = [S.strength(0.0)]
    slow = g.compute_state(log, central, 2.0, speed_kmh=10.0).economy_gain
    fast = g.compute_state(log, central, 2.0, speed_kmh=14.0).economy_gain
    assert fast > slow > 0.0


def _session_cost(log: list[g.ExecutedSession], params: g.RunnerPhysiology, t_last: float,
                  attr: str) -> float:
    """Acute cost attributable to the last session in ``log``, one hour after it."""
    return (getattr(g.compute_state(log, params, t_last + HOUR), attr)
            - getattr(g.compute_state(log[:-1], params, t_last + HOUR), attr))


def test_habituation_makes_a_later_session_cost_less(central):
    first = _session_cost([S.strength(0.0)], central, 0.0, "economy_acute_cost")
    weekly = [S.strength(3.5 * k) for k in range(8)]
    later = _session_cost(weekly, central, weekly[-1].day, "economy_acute_cost")
    assert 0.0 < later < first
    nm_first = _session_cost([S.strength(0.0)], central, 0.0, "neuromuscular_cost")
    nm_later = _session_cost(weekly, central, weekly[-1].day, "neuromuscular_cost")
    assert 0.0 < nm_later < nm_first


def test_habituation_washes_out_when_sessions_stop(central):
    first = _session_cost([S.strength(0.0)], central, 0.0, "economy_acute_cost")
    weekly = [S.strength(3.5 * k) for k in range(8)]
    soon = _session_cost(weekly + [S.strength(28.0)], central, 28.0, "economy_acute_cost")
    after_break = _session_cost(weekly + [S.strength(150.0)], central, 150.0, "economy_acute_cost")
    assert soon < after_break
    assert after_break == pytest.approx(first, rel=1e-3)
    assert g.compute_state(weekly, central, 150.0).habituation_count < 1e-6


def test_strength_session_carries_no_aerobic_or_mechanical_dose():
    # A strength session may carry a low load, f x goal RPE x executed minutes (0 at f's default, so no session the
    # generator makes at the default carries one); never a high load or a distance.
    assert S(0.0, g.SessionKind.STRENGTH, low_load=100.0).low_load == 100.0
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.STRENGTH, high_load=100.0)
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.STRENGTH, distance_mi=3.0)


# --- cross-training ----------------------------------------------------------

def test_cross_training(central):
    base = [S.run(float(d), 300.0, EASY, 5.0, RUN_MPS) for d in range(0, 20, 2)]
    xt = base + [S.cross_train(21.0, 300.0)]
    run = base + [S.run(21.0, 300.0, 3, 5.0, RUN_MPS)]
    hazard = RunnerHazardParams(lam=1.0, capacity_mi=30.0)
    for t in (21.0, 22.0, 35.0):
        a = g.compute_state(base, central, t)
        b = g.compute_state(xt, central, t)
        c = g.compute_state(run, central, t)
        assert b.fitness >= a.fitness and b.fatigue_metabolic > a.fatigue_metabolic
        assert (b.fitness, b.fatigue_metabolic) == pytest.approx((c.fitness, c.fatigue_metabolic))
        assert b.economy_gain == a.economy_gain and b.economy_factor == a.economy_factor
        assert b.mechanical_load_7d == a.mechanical_load_7d
        assert b.hazard_multiplier == a.hazard_multiplier
        assert (hazard.weekly_hazard(b.mechanical_load_7d) * b.hazard_multiplier
                == hazard.weekly_hazard(a.mechanical_load_7d) * a.hazard_multiplier)
    assert g.compute_state(xt, central, 35.0).fitness > g.compute_state(base, central, 35.0).fitness
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.CROSS_TRAIN, low_load=100.0, distance_mi=2.0)


def test_cross_training_warrant_horizon_is_reported(central):
    log = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS)] + [S.cross_train(float(d), 300.0) for d in range(1, 60)]
    assert not g.compute_state(log, central, 20.0).cross_training_beyond_warrant
    assert g.compute_state(log, central, 40.0).cross_training_beyond_warrant
    assert not g.compute_state(log + [S.run(41.0, 300.0, EASY, 5.0, RUN_MPS)], central, 41.0) \
        .cross_training_beyond_warrant


# --- elapsed-time decay ------------------------------------------------------

def test_gap_decays_state_by_length_of_gap(central):
    one = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS)]
    a0 = central.fitness_gain_k1
    for gap in (1.0, 9.0, 30.0):
        s0 = g.compute_state(one, central, 0.0)
        s1 = g.compute_state(one, central, gap)
        assert s1.fatigue_metabolic / s0.fatigue_metabolic == pytest.approx(math.exp(-gap / central.tau_fatigue_d))
        kernel = math.exp(-gap / central.tau_fitness_d) - math.exp(-gap / central.tau_rise_d)
        assert s1.fitness == pytest.approx(a0 * 300.0 * kernel)


def test_decay_is_by_date_not_by_entry_count(central):
    near = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS), S.run(1.0, 300.0, EASY, 5.0, RUN_MPS)]
    far = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS), S.run(30.0, 300.0, EASY, 5.0, RUN_MPS)]
    a = g.compute_state(near, central, 30.0)
    b = g.compute_state(far, central, 30.0)
    assert a.fatigue_metabolic != pytest.approx(b.fatigue_metabolic)
    first_only = g.compute_state(far[:1], central, 30.0)
    assert first_only.fatigue_metabolic == pytest.approx(
        g.compute_state(far[:1], central, 0.0).fatigue_metabolic * math.exp(-30.0 / central.tau_fatigue_d))


def test_filler_entries_in_a_gap_change_nothing(central):
    sparse = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS), S.run(20.0, 300.0, HARD, 4.0, RUN_MPS)]
    filler = sparse + [S(float(d), g.SessionKind.RUN, speed_mps=RUN_MPS) for d in range(1, 20)]
    for t in (10.0, 20.0, 45.0):
        assert g.compute_state(sparse, central, t) == g.compute_state(filler, central, t)


def test_order_of_log_is_irrelevant(central):
    log = [S.run(float(d), 100.0 + 10 * d, EASY if d % 3 else HARD, 4.0, RUN_MPS) for d in range(30)]
    log += [S.strength(4.5), S.cross_train(12.0, 200.0)]
    a = g.compute_state(log, central, 31.0)
    b = g.compute_state(list(reversed(log)), central, 31.0)
    assert dataclasses.astuple(a) == pytest.approx(dataclasses.astuple(b), rel=1e-12)


def test_future_sessions_are_ignored(central):
    log = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS)]
    assert g.compute_state(log, central, 5.0) == \
           g.compute_state(log + [S.run(6.0, 300.0, EASY, 5.0, RUN_MPS), S.strength(7.0)], central, 5.0)


# --- observation noise -------------------------------------------------------

def test_observation_noise_is_per_runner(central):
    quiet = dataclasses.replace(central, noise_cv=g.PERFORMANCE_NOISE_CV_RANGE[0])
    loud = dataclasses.replace(central, noise_cv=g.PERFORMANCE_NOISE_CV_RANGE[1])
    state = g.compute_state(_steady(200.0, days=60), central, 60.0)
    sds = []
    for p in (quiet, loud):
        rng = np.random.default_rng(5)
        obs = np.array([g.observe_performance(state, p, rng) for _ in range(20000)])
        assert obs.mean() == pytest.approx(state.performance, rel=1e-3)
        assert obs.std() / state.performance == pytest.approx(p.noise_cv, rel=0.05)
        sds.append(obs.std())
    assert sds[0] < sds[1]


def test_drawn_runners_differ_in_observation_noise(drawn):
    assert len({round(p.noise_cv, 9) for p in drawn}) == len(drawn)


# --- intensity tolerance: the high channel's fitness:fatigue conversion ------

def test_intensity_tolerance_shifts_hard_work_from_fatigue_to_fitness(central):
    tolerant = dataclasses.replace(central, intensity_tolerance=2.0)
    intolerant = dataclasses.replace(central, intensity_tolerance=0.5)
    hard = [S.run(0.0, 400.0, HARD, 5.0, RUN_MPS)]
    easy = [S.run(0.0, 400.0, EASY, 5.0, RUN_MPS)]
    hi_t, hi_i = (g.compute_state(hard, p, 10.0) for p in (tolerant, intolerant))
    assert hi_t.fitness_high > hi_i.fitness_high > 0.0
    # At fitness share 1.0 tolerance does not
    # convert hard work into fatigue (T^-(1-s) = 1), so the two runners' high-channel fatigue is equal; below 1.0 the
    # tolerant runner's is lower.
    if g.INTENSITY_TOLERANCE_FITNESS_SHARE < 1.0:
        assert 0.0 < hi_t.fatigue_high < hi_i.fatigue_high
    else:
        assert 0.0 < hi_t.fatigue_high == hi_i.fatigue_high
    # Fitness conversion scales by T^s, exactly (fitness is linear in dose).
    s = g.INTENSITY_TOLERANCE_FITNESS_SHARE
    assert hi_t.fitness_high / hi_i.fitness_high == pytest.approx(4.0 ** s)
    # The low channel is untouched.
    lo_t, lo_i = (g.compute_state(easy, p, 10.0) for p in (tolerant, intolerant))
    assert dataclasses.astuple(lo_t) == dataclasses.astuple(lo_i)


def test_intensity_tolerance_moves_the_hard_session_tradeoff(central):
    # Over a hard-heavy block, the tolerant runner ends with more net capacity.
    block = [S.run(float(d), 500.0, HARD if d % 2 else EASY, 6.0, RUN_MPS) for d in range(56)]
    tolerant = dataclasses.replace(central, intensity_tolerance=1.5)
    intolerant = dataclasses.replace(central, intensity_tolerance=1 / 1.5)
    a, b = (g.compute_state(block, p, 60.0) for p in (tolerant, intolerant))
    assert a.performance > b.performance


# --- the composite fatigue term (what the response function reads) ----------

def test_fatigue_term_is_metabolic_plus_neuromuscular(central):
    log = [S.run(0.0, 300.0, EASY, 5.0, RUN_MPS), S.strength(1.0)]
    for t in (1.0 + HOUR, 2.0, 5.0):
        st = g.compute_state(log, central, t)
        assert st.fatigue_term == pytest.approx(
            st.fatigue_metabolic / central.baseline_vo2max_ml_kg_min
            + g.NEUROMUSCULAR_FATIGUE_WEIGHT * st.neuromuscular_cost)
    run_only = g.compute_state(log[:1], central, 1.0 + HOUR)
    both = g.compute_state(log, central, 1.0 + HOUR)
    assert both.fatigue_metabolic == pytest.approx(run_only.fatigue_metabolic, rel=1e-12)
    assert both.fatigue_term > run_only.fatigue_term       # strength reaches it via NM only
    assert g.compute_state([S.strength(0.0)], central, HOUR).fatigue_term > 0.0


# --- the incremental tracker against a brute-force reference -----------------

def _reference(sessions: list[g.ExecutedSession], p: g.RunnerPhysiology, t: float) -> dict:
    """Direct sums over the whole log, written from the equations, O(n^2)."""
    c = g.HIGH_CHANNEL_TIME_SCALE
    s = g.INTENSITY_TOLERANCE_FITNESS_SHARE
    fit_m, fat_m = p.intensity_tolerance ** s, p.intensity_tolerance ** -(1.0 - s)
    log = sorted((x for x in sessions if x.day <= t), key=lambda x: x.day)
    aer = [x for x in log if x.kind is not g.SessionKind.STRENGTH]
    stren = [x for x in log if x.kind is g.SessionKind.STRENGTH]
    k1 = p.fitness_gain_k1

    def kern(dt, tf, tr):
        return math.exp(-dt / tf) - math.exp(-dt / tr)

    out = dict(fitness_low=0.0, fitness_high=0.0, fatigue_low=0.0, fatigue_high=0.0)
    for j, x in enumerate(aer):
        dt = t - x.day
        out["fitness_low"] += k1 * x.low_load * kern(dt, p.tau_fitness_d, p.tau_rise_d)
        out["fitness_high"] += k1 * fit_m * x.high_load * kern(dt, c * p.tau_fitness_d,
                                                                c * p.tau_rise_d)
        # Every session at or before this one's time, same-time sessions included.
        recent = sum((y.low_load + fat_m * y.high_load)
                     * math.exp(-(x.day - y.day) / p.fatigue_gain_tau_d)
                     for y in aer if y.day <= x.day)
        k2 = p.fatigue_gain_k3 * recent
        out["fatigue_low"] += k2 * x.low_load * math.exp(-dt / p.tau_fatigue_d)
        out["fatigue_high"] += k2 * fat_m * x.high_load * math.exp(-dt / (c * p.tau_fatigue_d))
    nm = ec = 0.0
    for j, x in enumerate(stren):
        n_eff = sum(math.exp(-(x.day - y.day) / g.STRENGTH_HABITUATION_DECAY_D) for y in stren[:j])
        h = g.strength_habituation(n_eff)
        dt_h = 24.0 * (t - x.day)
        nm += g.STRENGTH_NEUROMUSCULAR_AMPLITUDE * h * math.exp(-dt_h / g.STRENGTH_NEUROMUSCULAR_TAU_H)
        ec += g.STRENGTH_ECONOMY_COST_AMPLITUDE * h * math.exp(-dt_h / g.STRENGTH_ECONOMY_COST_TAU_H)
    out["neuromuscular_cost"] = nm
    out["economy_acute_cost"] = ec
    out["fatigue_term"] = ((out["fatigue_low"] + out["fatigue_high"]) / p.baseline_vo2max_ml_kg_min
                           + g.NEUROMUSCULAR_FATIGUE_WEIGHT * nm)
    out["running_mi_7d"] = sum(x.distance_mi for x in log
                               if x.kind is g.SessionKind.RUN and x.day > t - 7.0)
    return out


def test_same_time_sessions_are_order_independent(central):
    a = [S.run(3.0, 400.0, EASY, 5.0, RUN_MPS), S.cross_train(3.0, 300.0, 8)]
    b = list(reversed(a))
    for t in (3.0, 4.0):
        sa, sb = g.compute_state(a, central, t), g.compute_state(b, central, t)
        assert dataclasses.astuple(sa) == pytest.approx(dataclasses.astuple(sb), rel=1e-12)


def _irregular_log(seed: int) -> list[g.ExecutedSession]:
    rng = np.random.default_rng(seed)
    log, day = [], 0.0
    while day < 120.0:
        day += float(rng.choice([0.0, 0.3, 1.0, 1.0, 2.0, 5.0]))
        u = rng.random()
        if u < 0.15:
            log.append(S.strength(day))
        elif u < 0.25:
            log.append(S.cross_train(day, float(rng.uniform(50, 500)), float(rng.choice([3, 8]))))
        else:
            log.append(S.run(day, float(rng.uniform(50, 900)), float(rng.choice([3, 4, 6, 7, 9])),
                             float(rng.uniform(2, 22)), RUN_MPS))
    return log


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_incremental_tracker_matches_brute_force_reference(drawn, seed):
    p = dataclasses.replace(drawn[seed], intensity_tolerance=[0.6, 1.0, 1.7][seed - 1])
    log = _irregular_log(seed)
    times = sorted({x.day for x in log} | set(np.arange(0.0, 130.0, 3.7).tolist()))
    traj = g.compute_trajectory(log, p, times)
    for t, st in zip(times, traj):
        ref = _reference(log, p, t)
        for key, val in ref.items():
            assert getattr(st, key) == pytest.approx(val, rel=1e-9, abs=1e-15), (t, key)


def test_reads_between_adds_do_not_perturb_the_state(central):
    log = _irregular_log(4)
    single = g.PhysiologyTracker(central)
    for x in log:
        single.add(x)
    interleaved = g.PhysiologyTracker(central)
    for x in log:
        interleaved.add(x)
        interleaved.state_at(x.day + 9.0)       # a look ahead, then keep adding
    end = log[-1].day + 1.0
    assert single.state_at(end) == pytest.approx(interleaved.state_at(end))
    assert dataclasses.astuple(single.state_at(end)) == dataclasses.astuple(interleaved.state_at(end))


def test_tracker_rejects_going_back_in_time(central):
    tr = g.PhysiologyTracker(central)
    tr.add(S.run(5.0, 300.0, EASY, 5.0, RUN_MPS))
    with pytest.raises(ValueError):
        tr.add(S.run(4.0, 300.0, EASY, 5.0, RUN_MPS))
    with pytest.raises(ValueError):
        tr.state_at(4.5)


# --- stress-based mechanical load, DORMANT ----------------------------------
# Named flag, defaults off, off-state asserted below. The path's behavioral
# tests are kept and run only under the explicit opt-in fixture, which patches
# the flag ON for that test.

@pytest.fixture
def stress_path_opt_in(monkeypatch):
    """Explicit opt-in to the dormant stress path, for one test."""
    monkeypatch.setattr(g, "MECHANICAL_LOAD_ON_STRESS", True)


def test_stress_path_is_off_by_default():
    assert g.MECHANICAL_LOAD_ON_STRESS is False
    for d, v in ((4.0, 2.0), (20.0, 3.3)):
        distance_form = d + g.MECHANICAL_EXCESS_PER_MI2 * max(0.0, d - g.MECHANICAL_BEND_MI) ** 2
        assert g.mechanical_load(d, v) == distance_form
        assert S.run(0.0, 300.0, EASY, d, v).mechanical_load == distance_form
        assert g.mechanical_load(d, v) != g.stress_mechanical_load(d, v)
    assert g.mechanical_load(5.0) == 5.0   # no speed needed: the stress path is not reached


@pytest.mark.usefixtures("stress_path_opt_in")
def test_stress_form_when_opted_in():
    assert g.MECHANICAL_LOAD_ON_STRESS is True
    for d, v in ((4.0, 2.0), (20.0, 3.3)):
        assert g.mechanical_load(d, v) == g.stress_mechanical_load(d, v)
        assert S.run(0.0, 300.0, EASY, d, v).mechanical_load == g.stress_mechanical_load(d, v)


@pytest.mark.usefixtures("stress_path_opt_in")
def test_stress_form_is_linear_in_distance_at_fixed_speed():
    for v in (2.5, 3.3, 4.4):
        assert g.mechanical_load(20.0, v) == pytest.approx(5.0 * g.mechanical_load(4.0, v), rel=1e-12)


@pytest.mark.usefixtures("stress_path_opt_in")
def test_stress_form_preserves_the_unit_at_the_reference_speed():
    assert g.mechanical_load(7.0, g.MECHANICAL_REFERENCE_SPEED_MPS) == pytest.approx(7.0, rel=1e-12)


@pytest.mark.usefixtures("stress_path_opt_in")
def test_reference_speed_is_the_root_of_the_frozen_normalization_at_every_sweep_point(monkeypatch):
    # v_ref is derived: f(v_ref) = N, in the clamped-vGRF range, per beta.
    sweep = set(g.MECHANICAL_CYCLES_SPEED_EXPONENT_SWEEP)
    assert sweep == set(g.MECHANICAL_UNIT_NORMALIZATION_BY_BETA) \
        == set(g.MECHANICAL_REFERENCE_SPEED_MPS_BY_BETA)
    assert g.MECHANICAL_REFERENCE_SPEED_MPS \
        == g.MECHANICAL_REFERENCE_SPEED_MPS_BY_BETA[g.MECHANICAL_CYCLES_SPEED_EXPONENT]
    assert not hasattr(g, "MECHANICAL_REFERENCE_SPEED_MPS_SWEEP")   # derived, not swept
    lo, hi = g.MECHANICAL_VGRF_SPEEDS_MPS
    for beta in sorted(sweep):
        monkeypatch.setattr(g, "MECHANICAL_CYCLES_SPEED_EXPONENT", beta)
        v_ref = g.MECHANICAL_REFERENCE_SPEED_MPS_BY_BETA[beta]
        assert lo < v_ref < hi
        assert g.unnormalized_stress_per_mile(v_ref) == pytest.approx(
            g.MECHANICAL_UNIT_NORMALIZATION_BY_BETA[beta], rel=1e-12)
        assert S.run(0.0, 300.0, EASY, 7.0, v_ref).mechanical_load == pytest.approx(7.0, rel=1e-12)


@pytest.mark.usefixtures("stress_path_opt_in")
def test_an_underived_exponent_raises_rather_than_using_a_stale_normalization(central, monkeypatch):
    monkeypatch.setattr(g, "MECHANICAL_CYCLES_SPEED_EXPONENT", 0.5)   # no frozen N
    with pytest.raises(KeyError):
        g.mechanical_load(3.0, 2.5)
    with pytest.raises(KeyError):
        _ = S.run(0.0, 300.0, EASY, 3.0, 2.5).mechanical_load
    with pytest.raises(KeyError):
        g.compute_state([S.run(0.0, 300.0, EASY, 3.0, 2.5)], central, 1.0)


@pytest.mark.usefixtures("stress_path_opt_in")
def test_stress_form_rises_with_speed_and_clamps_vgrf():
    per_mile = [g.mechanical_load(1.0, v) for v in np.arange(1.6, 5.9, 0.1)]
    assert np.all(np.diff(per_mile) > 0.0)
    lo, hi = g.MECHANICAL_VGRF_SPEEDS_MPS
    assert g.peak_vgrf_bw(lo) == g.peak_vgrf_bw(lo - 1.0) == g.MECHANICAL_VGRF_BW[0]
    assert g.peak_vgrf_bw(hi) == g.peak_vgrf_bw(hi + 2.0) == g.MECHANICAL_VGRF_BW[1]


@pytest.mark.usefixtures("stress_path_opt_in")
def test_stress_form_requires_a_speed_and_spares_non_runs():
    with pytest.raises(ValueError):
        g.mechanical_load(5.0)
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.RUN, low_load=100.0, distance_mi=5.0)      # a run without its speed
    with pytest.raises(ValueError):
        S.run(0.0, 300.0, EASY, 5.0, 0.0)
    assert S.cross_train(0.0, 300.0).mechanical_load == 0.0
    assert S.strength(0.0).mechanical_load == 0.0
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.CROSS_TRAIN, low_load=100.0, distance_mi=2.0)
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.CROSS_TRAIN, low_load=100.0, speed_mps=3.0)
    with pytest.raises(ValueError):
        S(0.0, g.SessionKind.STRENGTH, speed_mps=3.0)


def _reference_profile(index: int):
    # As tools/sufficiency_test._profile builds the reference cohort.
    return pg._generate_profile(index=index, age_division=pg.AGE_DIVISIONS[0],
                                gender=pg.GENDERS[0], rng=pg._runner_rng(index),
                                non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)


@pytest.mark.usefixtures("stress_path_opt_in")
def test_live_record_path_gives_every_run_its_zone_speed_and_no_non_run_a_speed():
    p = _reference_profile(1_000_000)
    phys = rp.SimulatedPhysiology.for_profile(p)
    added = []
    real_add = phys._tracker.add
    phys._tracker.add = lambda s: (added.append(s), real_add(s))
    activities = sorted(rp.RUN_ACTIVITIES) + ["cross_train", "strength_train"]
    for k, a in enumerate(activities):
        phys.record(1 + k // 7, 1 + k % 7, a, 4.0, 5.0 if a in rp.RUN_ACTIVITIES else 0.0, 40.0, "full")
    assert [s.kind for s in added] == [g.SessionKind.RUN] * len(rp.RUN_ACTIVITIES) \
        + [g.SessionKind.CROSS_TRAIN, g.SessionKind.STRENGTH]
    vdot = training_load.runner_vdot(p)
    for a, s in zip(activities, added):
        if s.kind is g.SessionKind.RUN:
            zone = training_load.METERS_PER_MILE / 60.0 / training_load.session_pace_min_per_mile(vdot, a)
            assert s.speed_mps == pytest.approx(zone, rel=1e-12) and s.speed_mps > 0.0, a
            assert s.mechanical_load == g.stress_mechanical_load(s.distance_mi, s.speed_mps)
        else:
            assert s.speed_mps is None and s.mechanical_load == 0.0, a


@pytest.mark.usefixtures("stress_path_opt_in")
def test_no_profile_can_be_prescribed_a_run_below_the_vgrf_clamp():
    # Below the clamp a slower mile costs MORE per
    # mile. A run's speed is its prescribed zone's speed at profile VDOT, so a
    # profile's slowest possible run is its slowest running zone. Checked on
    # the reference cohort N was derived on and the study generator's range;
    # a generator, zone-pace or cohort change that enters the region fails here.
    lo = g.MECHANICAL_VGRF_SPEEDS_MPS[0]
    cohort = [_reference_profile(i) for i in range(1_000_000, 1_000_500)] \
        + pg.build_profiles(3000, pg.NON_VO2_PERFORMANCE_SD)
    for p in cohort:
        vdot = training_load.runner_vdot(p)
        slowest = min(training_load.METERS_PER_MILE / 60.0 / training_load.session_pace_min_per_mile(vdot, a)
                      for a in rp.RUN_ACTIVITIES)
        assert slowest > lo, (p.runner_id, slowest)
