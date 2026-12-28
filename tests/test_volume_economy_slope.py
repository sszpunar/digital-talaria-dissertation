"""
VOLUME_ECONOMY_SLOPE,
built as declared -- CHOSEN, central 0.10% economy per km/week, swept,
multiplicative, on the CHANGE in realized running volume over a declared K window.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from src.data_gen.profile_generator import build_profiles
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as g
from src.simulation import runner_physiology as rp
from src.simulation.ground_truth_physiology import ExecutedSession as S
from tests.test_fatigue_amplitude import (_fire_compute_state, _fire_compute_trajectory,
                                              _fire_simulated_reading, _fire_tracker)

BASE_VO2 = 45.0
EASY = 4
RUN_MPS = 2.5
KB = 50.0                                  # fixture baseline, km/week


def _tracker(slope_baseline=KB, **kw):
    return g.PhysiologyTracker(g.central_physiology(BASE_VO2), strict_capacity_floor=False,
                               baseline_weekly_km=slope_baseline, **kw)


def _block(tr, km_per_week, days=56, strength_every=None):
    mi = km_per_week / 7.0 / g.KM_PER_MILE
    for d in range(days):
        tr.add(S.run(float(d), 200.0, EASY, mi, RUN_MPS))
        if strength_every and d % strength_every == 0:
            tr.add(S.strength(float(d)))
    return tr


def test_constants_are_declared_as_the_spec_states():
    assert g.VOLUME_ECONOMY_SLOPE == 0.0010
    # The sweep is five evenly spaced points from 0; the main slope is not a grid point.
    assert g.VOLUME_ECONOMY_SLOPE_SWEEP == (0.0, 0.0023495, 0.004699, 0.0070485, 0.009398)
    steps = {Fraction(str(b)) - Fraction(str(a))
             for a, b in zip(g.VOLUME_ECONOMY_SLOPE_SWEEP, g.VOLUME_ECONOMY_SLOPE_SWEEP[1:])}
    assert steps == {Fraction("0.009398") / 4}             # evenly spaced, as decimals
    assert g.VOLUME_ECONOMY_SLOPE not in g.VOLUME_ECONOMY_SLOPE_SWEEP
    assert g.VOLUME_ECONOMY_SLOPE_SWEEP[0] < g.VOLUME_ECONOMY_SLOPE < g.VOLUME_ECONOMY_SLOPE_SWEEP[1]
    assert g.VOLUME_ECONOMY_K_CONVENTION == "trailing_28d"
    assert g.VOLUME_ECONOMY_K_CONVENTIONS == ("trailing_28d", "trailing_7d", "block_to_date")
    assert g.KM_PER_MILE == rp.KM_PER_MILE
    # The value, not only agreement between the two modules -- a
    # wrong constant in both passes the line above.
    assert g.KM_PER_MILE == 1.609344                       # international mile, exact


def test_slope_zero_is_inert_bit_for_bit(monkeypatch):
    # At unit level: with strength sessions making the strength factor
    # non-trivial, slope 0 and "no reference" give the same bytes.
    monkeypatch.setattr(g, "VOLUME_ECONOMY_SLOPE", 0.0)
    a = _block(_tracker(), 80.0, strength_every=3).state_at(56.0)
    b = _block(_tracker(None), 80.0, strength_every=3).state_at(56.0)
    assert a.economy_factor.hex() == b.economy_factor.hex()
    assert a.performance.hex() == b.performance.hex()
    assert a.volume_economy_gain == 0.0 and a.running_km_per_week > KB


def test_gain_reads_the_change_not_the_level(monkeypatch):
    at_base = _block(_tracker(), KB).state_at(55.5)
    assert at_base.running_km_per_week == pytest.approx(KB, rel=1e-12)
    assert at_base.volume_economy_gain == pytest.approx(0.0, abs=1e-12)
    above = _block(_tracker(), KB + 30.0).state_at(55.5)
    assert above.volume_economy_gain == pytest.approx(g.VOLUME_ECONOMY_SLOPE * 30.0, rel=1e-9)
    # The gain reads the MODULE CONSTANT, not a literal equal to it:
    # doubling the slope doubles the gain at the same change.
    monkeypatch.setattr(g, "VOLUME_ECONOMY_SLOPE", 2.0 * g.VOLUME_ECONOMY_SLOPE)
    above2 = _block(_tracker(), KB + 30.0).state_at(55.5)
    assert above2.volume_economy_gain == pytest.approx(2.0 * above.volume_economy_gain, rel=1e-9)
    # ... and it reads the runner's OWN baseline: the same K against a baseline
    # 10 km/week lower gives slope x 10 more.
    lower_base = _block(_tracker(KB - 10.0), KB + 30.0).state_at(55.5)
    assert lower_base.volume_economy_gain - above2.volume_economy_gain == pytest.approx(
        g.VOLUME_ECONOMY_SLOPE * 10.0, rel=1e-9)


def test_composition_is_multiplicative_on_the_strength_factor():
    tr = _block(_tracker(), 90.0, strength_every=2)
    s = tr.state_at(55.5)
    strength_factor = 1.0 - s.economy_gain + s.economy_acute_cost
    assert s.economy_gain > 0.0
    assert s.economy_factor == pytest.approx(strength_factor * (1.0 - s.volume_economy_gain), rel=1e-15)
    assert s.performance == pytest.approx(max(0.0, 1.0 + (s.fitness - s.fatigue_metabolic) / BASE_VO2)
                                          / s.economy_factor, rel=1e-12)


def test_symmetric_and_unclamped(monkeypatch):
    # The symmetric form is the declared variant under the slow fade, so the
    # symmetric check reads it; the built fade keeps part of the fall from the pre-block fill.
    faded = _block(_tracker(), KB - 20.0).state_at(55.5)
    assert -g.VOLUME_ECONOMY_SLOPE * 20.0 < faded.volume_economy_gain < 0.0
    monkeypatch.setattr(g, "VOLUME_ECONOMY_FADE_CONVENTION", "trailing_window")
    below = _block(_tracker(), KB - 20.0).state_at(55.5)
    assert below.volume_economy_gain == pytest.approx(-g.VOLUME_ECONOMY_SLOPE * 20.0, rel=1e-9)
    assert below.economy_factor > 1.0                       # economy worsens below baseline
    monkeypatch.setattr(g, "VOLUME_ECONOMY_FADE_CONVENTION", "tau_fitness_d")
    monkeypatch.setattr(g, "VOLUME_ECONOMY_SLOPE", 0.0020)
    big = _block(_tracker(), KB + 150.0).state_at(55.5)
    assert big.volume_economy_gain == pytest.approx(0.30, rel=1e-9)   # no clamp at any envelope


def test_running_only_cross_training_moves_no_k():
    tr = _tracker()
    tr.add(S.run(0.0, 200.0, EASY, 5.0, RUN_MPS))
    for d in range(1, 20):
        tr.add(S.cross_train(float(d), 300.0))
        tr.add(S.strength(float(d)))
    # + the pre-block fill, 8 of the window's 28 days at KB.
    assert tr.state_at(20.0).running_km_per_week == pytest.approx(5.0 * g.KM_PER_MILE * 7.0 / 28.0
                                                                  + KB * (28.0 - 20.0) / 28.0, rel=1e-12)


def test_k_window_conventions_and_boundaries():
    tr = _tracker()
    tr.add(S.run(0.0, 200.0, EASY, 10.0, RUN_MPS))
    tr.add(S.run(10.0, 200.0, EASY, 4.0, RUN_MPS))
    km0, km10 = 10.0 * g.KM_PER_MILE, 4.0 * g.KM_PER_MILE
    # (t - 28, t]: the day-0 run is in at t = 27.9 and out at t = 28.
    # The window is [t - span, t): the day-0 run is in at
    # t = 28 and out at t = 28.1; the day-10 run is in the 7-day window at t = 17 and out at t = 17.1.
    # + the fill's last 0.1 day at KB; at t = 28 the window lies inside the block.
    assert tr.running_km_per_week(27.9) == pytest.approx((km0 + km10) / 4.0 + KB * (28.0 - 27.9) / 28.0, rel=1e-12)
    assert tr.running_km_per_week(28.0) == pytest.approx((km0 + km10) / 4.0, rel=1e-12)
    assert tr.running_km_per_week(28.1) == pytest.approx(km10 / 4.0, rel=1e-12)
    assert tr.running_km_per_week(16.0, "trailing_7d") == pytest.approx(km10, rel=1e-12)
    assert tr.running_km_per_week(17.0, "trailing_7d") == pytest.approx(km10, rel=1e-12)
    assert tr.running_km_per_week(17.1, "trailing_7d") == 0.0
    assert tr.running_km_per_week(40.0, "block_to_date") == pytest.approx((km0 + km10) * 7.0 / 40.0, rel=1e-12)
    assert tr.state_at(20.0).running_km_per_week == tr.running_km_per_week(20.0, "trailing_28d")
    with pytest.raises(ValueError):
        tr.running_km_per_week(20.0, "tanda_8wk")


def test_k_starts_at_the_baseline_with_the_pre_block_fill():
    # The window's pre-block part is filled at the runner's baseline rate, so at the block start K is K_baseline
    # and the gain is 0.0 exactly. tests/test_block_start_fill.py checks all three conventions and both worlds.
    s = _tracker().state_at(0.0)
    assert s.running_km_per_week == KB
    assert s.volume_economy_gain == 0.0


def test_no_reference_volume_is_visibly_off():
    tr = _block(_tracker(None), 120.0)
    assert not tr.has_volume_reference
    assert tr.state_at(55.5).volume_economy_gain == 0.0
    assert _tracker().has_volume_reference
    with pytest.raises(ValueError):
        _tracker(-1.0)


def test_product_path_supplies_the_profile_baseline():
    p = build_profiles(3)[1]
    for sim in (rp.SimulatedPhysiology.for_profile(p), rp.PhysiologyCohort().of(p)):
        assert sim._tracker.has_volume_reference
        assert sim._tracker.baseline_weekly_km == p.weekly_mileage_baseline_mi * rp.KM_PER_MILE


def test_economy_reaches_executed_duration(monkeypatch):
    # The slope moves the reading's economy_factor, which slows or speeds the
    # executed run duration at a fixed distance (adherence_model).
    p = build_profiles(3)[1]
    durs = []
    for slope in (0.0, 0.0020):
        monkeypatch.setattr(g, "VOLUME_ECONOMY_SLOPE", slope)
        sim = rp.SimulatedPhysiology.for_profile(p)
        for d in range(1, 8):
            sim.record(1, d, "easy_run", EASY, 12.0, 100.0, "full")
        durs.append(am.executed_duration_min(p, "easy_run", 6.0, sim.reading(2, 1, "easy_run")))
    assert durs[0] != durs[1]


def test_the_floor_does_not_read_the_slope(monkeypatch):
    # A 6,000 AU/day version of this test would not be enough:
    # raw capacity falls from about 1 to about -400 in one day, so a floor that
    # read the gain would fire on the same day and the test could not tell.
    # Here: 28 days at the central runner's own w*
    # with K far above the 10 km/week baseline, so the gain is established
    # (about +0.31 at slope 0.0020; it ramps in from K = 0), then 5.0x w*
    # (which floors). The test first asserts the trajectory passes
    # through a read with 0 < raw capacity < gain -- the reads on which a
    # gain-reading floor would fire and this one must not.
    monkeypatch.setattr(g, "STRICT_CAPACITY_FLOOR", True)   # tr is the strict tracker; the study default is the clamp
    params = g.central_physiology(BASE_VO2)
    w_star = g.steady_state_optimum_au_per_day(params)
    days, sensitive = [], 0
    for slope in (0.0, 0.0020):
        monkeypatch.setattr(g, "VOLUME_ECONOMY_SLOPE", slope)
        tr = g.PhysiologyTracker(params, baseline_weekly_km=10.0)
        shadow = g.PhysiologyTracker(params, strict_capacity_floor=False, baseline_weekly_km=10.0)
        try:
            for d in range(140):
                dose = w_star if d < 28 else 5.0 * w_star
                for x in (tr, shadow):
                    x.add(S.run(float(d), dose, EASY, 15.0, RUN_MPS))
                s = shadow.state_at(float(d + 1))
                raw = 1.0 + (s.fitness - s.fatigue_metabolic) / params.baseline_vo2max_ml_kg_min
                sensitive += 0.0 < raw < s.volume_economy_gain
                tr.state_at(float(d + 1))
            days.append(None)
        except AssertionError as e:
            days.append(str(e).split(" at day ")[1].split(" ")[0])
    assert sensitive > 0
    assert days[0] is not None and days[0] == days[1]


@pytest.mark.parametrize("fire", [_fire_compute_state, _fire_compute_trajectory, _fire_tracker,
                                  _fire_simulated_reading])
def test_floor_message_states_no_sufficient_threshold(fire, monkeypatch):
    monkeypatch.setattr(g, "STRICT_CAPACITY_FLOOR", True)   # the strict mode; the study default is the clamp
    with pytest.raises(AssertionError) as info:
        fire(g.central_physiology(BASE_VO2))
    msg = str(info.value)
    assert "PAIR (parameters, dose): no parameter set is immune." in msg
    assert "2.1x is sufficient" not in msg and "sufficient at every parameter set" not in msg
    assert "a high ratio is not sufficient" in msg
    assert "in the transient" in msg
