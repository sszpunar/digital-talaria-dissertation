"""
The day-one slow start.

The volume-to-economy window is filled, for the part of each K convention's span that lies before day 0, at the
runner's baseline rate. Without the fill the window is empty at the block start, K is 0, the gain is
-VOLUME_ECONOMY_SLOPE x K_baseline, and every run activity in weeks 1 to 4 executes slow, which also inflates its
dose. The span is the window for trailing_28d and trailing_7d, and with a reference volume max(t, 28 days),
floored at the primary window, for block_to_date (max(t, 1 day) without one).

- AT INTAKE. K = K_baseline, the gain is 0.0 and economy_factor 1.0 exactly, under all three conventions and in both
  worlds. On the product path, a day-one run executes its base duration.
- THE FILL RAMPS OUT. With no sessions, K is K_baseline x (span - t) / span inside the span, and 0.0 past it.
- PAST THE SPAN, BIT FOR BIT. On random histories, K past the span equals the unfilled expression's value exactly.
  Inside the span it equals that value plus the fill, exactly.
- BOTH WORLDS. K and the gain are identical in the turnover and monotone worlds on the same sessions.
- NO REFERENCE, NO FILL. A tracker with no baseline volume reads K = 0 at the start.
- THE STRENGTH CHANNEL IS NOT FILLED. Its fields do not read the baseline volume.
- THE CHECK BITES. With the fill removed, the slow start returns.
- BLOCK_TO_DATE BEFORE DAY 28. It equals trailing_28d (relative 1e-12), and from day 28 it is
  the unfilled block mean, bit for bit. The two trailing conventions are unchanged by the floor, bit for bit.
- PLAN DAY 1 NEED NOT BE A RUN DAY. On plan days 1 to 7 the start's part of the
  block_to_date reading is the fill whether or not plan day 1 holds a run, and a day-1 run moves the reading by
  its own volume at the primary window's rate, as it moves trailing_28d.

Nothing here selects, trains an arm or reads a limb.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.data_gen.profile_generator import build_profiles
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as g
from src.simulation import runner_physiology as rp
from src.simulation.ground_truth_physiology import ExecutedSession as S

KB = 50.0                                  # fixture baseline, km/week
WORLDS = ("turnover", "monotone")
CONVENTIONS = g.VOLUME_ECONOMY_K_CONVENTIONS
WINDOW = {"trailing_28d": g.STRENGTH_FREQUENCY_WINDOW_D, "trailing_7d": g.RUNNING_WINDOW_D}
STRENGTH_FIELDS = ("economy_gain", "economy_acute_cost", "habituation_count", "strength_frequency_per_week")


def _tracker(world="turnover", baseline=KB):
    return g.PhysiologyTracker(g.central_physiology(45.0), strict_capacity_floor=False,
                               baseline_weekly_km=baseline, world=world)


def _span(convention, t, reference=True):
    # block_to_date's span is floored at the primary window when a reference volume exists.
    if convention == "block_to_date":
        return max(t, g.STRENGTH_FREQUENCY_WINDOW_D) if reference else max(t, 1.0)
    return WINDOW[convention]


def _unfilled(tr, t, convention):
    """K as running_km_per_week computes it without the fill (the two expressions, copied)."""
    if convention == "block_to_date":
        return tr._run_km_total * 7.0 / max(t, 1.0)
    window = WINDOW[convention]
    return sum(km for d, km in tr._run_km if d > t - window) * 7.0 / window


def _sessions(rng, t):
    out = []
    for _ in range(int(rng.choice([0, 1, 1, 2]))):
        kind = int(rng.integers(0, 4))
        dose, rpe = float(rng.uniform(50.0, 600.0)), float(rng.integers(2, 9))
        if kind == 0:
            out.append(S.strength(t))
        elif kind == 1:
            out.append(S.cross_train(t, dose, rpe))
        else:
            out.append(S.run(t, dose, rpe, float(rng.uniform(1.0, 14.0)), 3.0))
    return out


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("convention", CONVENTIONS)
def test_economy_at_intake_is_exactly_one(convention, world, monkeypatch):
    monkeypatch.setattr(g, "VOLUME_ECONOMY_K_CONVENTION", convention)
    s = _tracker(world).state_at(0.0)
    assert s.running_km_per_week == KB
    assert s.volume_economy_gain == 0.0
    assert s.economy_factor == 1.0


@pytest.mark.parametrize("world", WORLDS)
def test_a_day_one_run_executes_its_base_duration(world):
    # The product path: the profile's own baseline volume, and the executed duration run_day uses
    # (adherence_model.executed_duration_min scales a run activity by economy_factor)
    for p in build_profiles(6):
        sim = rp.SimulatedPhysiology.for_profile(p, world=world)
        assert sim._tracker.baseline_weekly_km > 0.0
        for activity in sorted(rp.RUN_ACTIVITIES):
            reading = sim.reading(1, 1, activity)
            assert reading.economy_factor == 1.0, (p.runner_id, activity)
            base = am.session_duration_min(am.runner_vdot(p), activity, 6.0)
            assert am.executed_duration_min(p, activity, 6.0, reading) == round(base, 1)


@pytest.mark.parametrize("convention", CONVENTIONS)
def test_the_fill_ramps_out_over_the_span(convention):
    tr = _tracker()
    for t in (float(x) for x in np.arange(0.0, 40.0, 0.25)):
        span = _span(convention, t)
        want = KB * ((span - t) / span) if t < span else 0.0
        assert tr.running_km_per_week(t, convention) == want, (convention, t)


@pytest.mark.parametrize("convention", CONVENTIONS)
def test_past_the_span_k_is_the_unfilled_value_bit_for_bit(convention):
    rng = np.random.default_rng([7136, CONVENTIONS.index(convention)])
    tr = _tracker()
    n_inside = n_past = 0
    for day in range(70):
        for t in (float(day), day + 0.5):
            k, old, span = tr.running_km_per_week(t, convention), _unfilled(tr, t, convention), _span(convention, t)
            if t >= span:
                assert k == old, (convention, t)
                n_past += 1
            else:
                # Inside its floored span block_to_date divides by the span, not max(t, 1 day).
                inside = tr._run_km_total * 7.0 / span if convention == "block_to_date" else old
                assert k == inside + KB * ((span - t) / span), (convention, t)
                n_inside += 1
        for s in _sessions(rng, float(day) + 0.75):
            tr.add(s)
    assert n_inside > 0 and n_past > 0


def test_the_fill_is_identical_in_both_worlds():
    rng = np.random.default_rng(7136)
    a, b = _tracker("turnover"), _tracker("monotone")
    for day in range(70):
        t = float(day)
        for c in CONVENTIONS:
            assert a.running_km_per_week(t, c) == b.running_km_per_week(t, c), (c, t)
        sa, sb = a.state_at(t), b.state_at(t)
        assert sa.running_km_per_week == sb.running_km_per_week
        assert sa.volume_economy_gain == sb.volume_economy_gain
        for s in _sessions(rng, t):
            a.add(s)
            b.add(s)


def test_no_fill_without_a_reference_volume():
    tr = _tracker(baseline=None)
    for c in CONVENTIONS:
        assert tr.running_km_per_week(0.0, c) == 0.0
        assert tr.pre_block_fill(0.0, _span(c, 0.0)) == 0.0
    s = tr.state_at(0.0)
    assert s.running_km_per_week == 0.0 and s.volume_economy_gain == 0.0


def test_the_strength_channel_is_not_filled():
    # The strength channel credits a gain from the strength sessions in its window, so its empty
    # start is coherent. Its fields do not read the baseline volume, filled or not.
    rng = np.random.default_rng(1136)
    a, b = _tracker(baseline=KB), _tracker(baseline=None)
    s0 = a.state_at(0.0)
    assert s0.economy_gain == 0.0 and s0.strength_frequency_per_week == 0.0
    for day in range(70):
        t = float(day)
        sa, sb = a.state_at(t), b.state_at(t)
        assert all(getattr(sa, f) == getattr(sb, f) for f in STRENGTH_FIELDS), t
        for s in _sessions(rng, t):
            a.add(s)
            b.add(s)
    assert a.state_at(70.0).strength_frequency_per_week > 0.0, "no strength session: the check would not bite"


def test_the_check_bites(monkeypatch):
    # With the fill removed, the slow start returns: the intake assertions above would fail
    monkeypatch.setattr(g.PhysiologyTracker, "pre_block_fill", lambda self, t_day, span: 0.0)
    s = _tracker().state_at(0.0)
    assert s.running_km_per_week == 0.0
    assert s.volume_economy_gain == pytest.approx(-g.VOLUME_ECONOMY_SLOPE * KB, rel=1e-12)
    assert s.economy_factor != 1.0


# ---- block_to_date before day 28 -----------------------------------------------------------------------------

@pytest.mark.parametrize("world", WORLDS)
def test_block_to_date_equals_trailing_28d_before_day_28(world):
    rng = np.random.default_rng([7137, WORLDS.index(world)])
    tr = _tracker(world)
    n = 0
    for day in range(28):
        for t in (float(day), day + 0.5):
            assert tr.running_km_per_week(t, "block_to_date") == pytest.approx(
                tr.running_km_per_week(t, "trailing_28d"), rel=1e-12), t
            n += 1
        for s in _sessions(rng, day + 0.75):
            tr.add(s)
    assert n == 56 and tr._run_km_total > 0.0, "no run: the check would not bite"


@pytest.mark.parametrize("world", WORLDS)
def test_block_to_date_unchanged_from_day_28(world):
    # From day 28 the value is the unfilled expression, copied, bit for bit
    rng = np.random.default_rng([7138, WORLDS.index(world)])
    tr = _tracker(world)
    n = 0
    for day in range(90):
        for t in (float(day), day + 0.5):
            if t >= g.STRENGTH_FREQUENCY_WINDOW_D:
                assert tr.running_km_per_week(t, "block_to_date") == tr._run_km_total * 7.0 / max(t, 1.0), t
                n += 1
        for s in _sessions(rng, day + 0.75):
            tr.add(s)
    assert n == 124 and tr._run_km_total > 0.0


@pytest.mark.parametrize("world", WORLDS)
def test_the_trailing_conventions_are_unchanged_by_the_floor(world):
    # The primary convention's K is unchanged. The two trailing expressions,
    # copied, bit for bit, inside and past their spans; the state reads the primary
    rng = np.random.default_rng([7139, WORLDS.index(world)])
    tr = _tracker(world)
    for day in range(70):
        for t in (float(day), day + 0.5):
            for c, window in WINDOW.items():
                k = sum(km for d, km in tr._run_km if d > t - window) * 7.0 / window
                fill = KB * ((window - t) / window) if t < window else 0.0
                assert tr.running_km_per_week(t, c) == (k + fill if fill else k), (c, t)
            assert tr.state_at(t).running_km_per_week == tr.running_km_per_week(t, "trailing_28d")
        for s in _sessions(rng, day + 0.75):
            tr.add(s)


WEEK_ONE = {1: ("easy_run", 4.0), 2: ("easy_run", 5.0), 4: ("tempo_run", 6.0), 6: ("long_run", 10.0)}


@pytest.mark.parametrize("world", WORLDS)
def test_block_to_date_on_plan_days_1_to_7_does_not_hang_on_a_day_1_run(world):
    # The plan starts on a calendar week, and plan day 1 need not be a run day.
    # Two runners alike but for plan day 1, read at the start of each of plan days 1 to 7 on the product path
    # (SimulatedPhysiology.record and its tracker), before that day's session.
    for p in build_profiles(4):
        ran, rested = (rp.SimulatedPhysiology.for_profile(p, world=world) for _ in range(2))
        kb = ran._tracker.baseline_weekly_km
        moved = 0
        for day in range(1, 8):
            t = rp.day_index(1, day)
            a, b = ran._tracker, rested._tracker
            ka, kr = a.running_km_per_week(t, "block_to_date"), b.running_km_per_week(t, "block_to_date")
            # in both, block_to_date reads as the primary convention does
            assert ka == pytest.approx(a.running_km_per_week(t, "trailing_28d"), rel=1e-12), (p.runner_id, day)
            assert kr == pytest.approx(b.running_km_per_week(t, "trailing_28d"), rel=1e-12), (p.runner_id, day)
            # the start's part is the calendar fill, whether or not plan day 1 held a run
            start = kb * ((28.0 - t) / 28.0)
            assert ka - a._run_km_total * 7.0 / 28.0 == pytest.approx(start, rel=1e-12, abs=1e-12)
            assert kr - b._run_km_total * 7.0 / 28.0 == pytest.approx(start, rel=1e-12, abs=1e-12)
            # the day-1 run moves the reading by its own volume at the primary window's rate, and no more
            gap = (a._run_km_total - b._run_km_total) * 7.0 / 28.0
            assert ka - kr == pytest.approx(gap, rel=1e-9, abs=1e-12), (p.runner_id, day)
            moved += gap > 0.0
            if day in WEEK_ONE:
                activity, miles = WEEK_ONE[day]
                ran.record(1, day, activity, 5.0, miles, 10.0 * miles, "full")
                if day != 1:
                    rested.record(1, day, activity, 5.0, miles, 10.0 * miles, "full")
        assert moved == 6, "the day-1 run never entered the reading: the check would not bite"


def test_the_day_one_check_bites():
    # With a span of max(t, 1 day), a runner with no run on plan day 1 would read K = 0 on plan day 2.
    # The built reading on plan day 2 is the fill.
    tr = _tracker()
    t = rp.day_index(1, 2)
    old_span = max(t, 1.0)
    assert tr._run_km_total * 7.0 / old_span + tr.pre_block_fill(t, old_span) == 0.0
    assert tr.running_km_per_week(t, "block_to_date") == KB * ((28.0 - t) / 28.0)
    assert tr.running_km_per_week(t, "block_to_date") == tr.running_km_per_week(t, "trailing_28d")
