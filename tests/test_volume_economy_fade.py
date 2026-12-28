"""The volume-to-economy term's window and its slow fade. The rule for trailing windows: they count sessions with
`d >= t - span` (28 run days at a morning read).
  (s1)  a constructed check: a runner who runs exactly B every day reads K = B on every day;
  (s1p) _prune keeps every entry a read counts, at t > t_last and at t = t_last.

The slow fade: K_eff rises with K at once and falls toward
the current K with the runner's own tau_fitness_d (ground_truth_physiology, VOLUME_ECONOMY_FADE_CONVENTION). Four
tests:
  (c1) a taper after a build stays above intake for a constructed runner;
  (c2) three weeks of no running after a modest build (1.10 x B, at tau 42.5) go below intake: the gain is lost
       after three weeks off only for builds up to about 1.15 x intake at a typical tau, and after a larger build
       some remains;
  (c3) the decay uses the runner's own tau_fitness_d;
  (c4) the fade never reads an arm's plan.
And beside them: the read is path-independent (no read changes a later one); the rise is at once; the declared
variant ("trailing_window") is K itself; (c2b) the limit of (c2), stated: after a larger build, three weeks of no
running at the median tau leave a runner above intake.

No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import dataclasses
import math
import random

import pytest

from src.simulation import ground_truth_physiology as gt
from src.simulation.runner_physiology import SimulatedPhysiology

B = 50.0                       # km/week, the constructed runners' stated baseline
W = gt.STRENGTH_FREQUENCY_WINDOW_D


@pytest.fixture(scope="module")
def params():
    p = gt.draw_runner_physiology(gt.physiology_rng("fade-runner", 42), 45.0)
    return dataclasses.replace(p, tau_fitness_d=gt.TAU_FITNESS_MEAN_D)   # the prior's mean, 42.5 d


def _tracker(params, km_by_day, baseline=B):
    """A tracker that has run km_by_day[d] km on each day d (0..139) with a run, nothing on the others."""
    tr = gt.PhysiologyTracker(params, baseline_weekly_km=baseline)
    for d in sorted(km_by_day):
        if km_by_day[d] > 0.0:
            tr.add(gt.ExecutedSession.run(float(d), 300.0, 4, km_by_day[d] / gt.KM_PER_MILE, 3.0))
    return tr


def _block(build, last3, days=140):
    """Weeks 1-17 at build x B a week, weeks 18-20 at last3 x B a week, run every day."""
    return {d: (build if d < 119 else last3) * B / 7.0 for d in range(days)}


def _replay_keff(params, km_by_day, t_end):
    """K_eff at t_end by the recursion, from raw K read on a fresh tracker fed day by day (independent of the cache)."""
    tr = gt.PhysiologyTracker(params, baseline_weekly_km=B)
    ks = []
    for n in range(0, t_end + 1):
        ks.append(tr.running_km_per_week(float(n)))
        if n < t_end and km_by_day.get(n, 0.0) > 0.0:
            tr.add(gt.ExecutedSession.run(float(n), 300.0, 4, km_by_day[n] / gt.KM_PER_MILE, 3.0))
    keff = ks[0]
    for k in ks[1:]:
        keff = k + max(0.0, keff - k) * math.exp(-1.0 / params.tau_fitness_d)
    return keff


# (s1) ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("convention", ["trailing_28d", "trailing_7d"])
def test_a_runner_at_exactly_B_reads_B_on_every_day(params, convention):
    tr = gt.PhysiologyTracker(params, baseline_weekly_km=B)
    worst = 0.0
    for day in range(140):
        worst = max(worst, abs(tr.running_km_per_week(float(day), convention) / B - 1.0))
        tr.add(gt.ExecutedSession.run(float(day), 300.0, 4, B / 7.0 / gt.KM_PER_MILE, 3.0))
    worst = max(worst, abs(tr.running_km_per_week(140.0, convention) / B - 1.0))
    assert worst < 1e-12, worst          # a 28-day window holding 27 run days would give 27/28 from day 28, 1 - K/B = 0.0357
    # and the economy term reads no gain for this runner on any day
    tr2 = gt.PhysiologyTracker(params, baseline_weekly_km=B)
    for day in range(140):
        assert abs(tr2.state_at(float(day)).volume_economy_gain) < 1e-14, day
        tr2.add(gt.ExecutedSession.run(float(day), 300.0, 4, B / 7.0 / gt.KM_PER_MILE, 3.0))


# (s1p) --------------------------------------------------------------------------------------------------------------
def test_prune_keeps_every_entry_a_read_counts(params):
    rng = random.Random(7)
    tr = gt.PhysiologyTracker(params, baseline_weekly_km=B)
    every = []
    day = 0.0
    n = 0
    while day < 300.0:
        km = rng.uniform(2.0, 30.0)
        tr.add(gt.ExecutedSession.run(day, 300.0, 4, km / gt.KM_PER_MILE, 3.0))
        every.append((day, km))
        # at t = t_last, after the day's session: (t - W, t]
        want = sum(k for d, k in every if day - W < d <= day) * 7.0 / W + tr.pre_block_fill(day, W)
        assert tr.running_km_per_week(day) == pytest.approx(want, rel=1e-12, abs=1e-12), day
        # at a later morning read t > t_last: [t - W, t)
        for t in (day + 1.0, day + rng.choice([1.0, 2.0, 3.0, 9.0])):
            want = sum(k for d, k in every if t - W <= d < t) * 7.0 / W + tr.pre_block_fill(t, W)
            assert tr.running_km_per_week(t) == pytest.approx(want, rel=1e-12, abs=1e-12), (day, t)
        n += 1
        day += rng.choice([1.0, 1.0, 1.0, 2.0, 3.0])
    assert n > 100


# (c1) ---------------------------------------------------------------------------------------------------------------
def test_a_taper_after_a_build_stays_above_intake(params):
    tr = _tracker(params, _block(1.25, 0.70))
    k, keff = tr.running_km_per_week(140.0), tr.economy_k(140.0)
    assert k < B, ("control: the taper puts K itself below intake, so the symmetric form would not pass", k)
    assert keff > B, keff
    assert tr.state_at(140.0).volume_economy_gain > 0.0


# (c2) ---------------------------------------------------------------------------------------------------------------
def test_three_weeks_of_no_running_after_a_build_go_below_intake(params):
    tr = _tracker(params, _block(1.10, 0.0))
    assert tr.economy_k(119.0) > B, "control: the build is above intake before the stop"
    assert tr.economy_k(140.0) < B, tr.economy_k(140.0)
    assert tr.state_at(140.0).volume_economy_gain < 0.0


def test_c2b_the_limit_stated_three_weeks_off_after_a_larger_build_stay_above_intake(params):
    # At the median tau, three weeks of no running after a 1.25 x build
    # leave K_eff above intake, so "3 weeks of no running loses it" holds only for smaller builds.
    tr = _tracker(params, _block(1.25, 0.0))
    assert tr.economy_k(140.0) > B, tr.economy_k(140.0)


# (c3) ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tau", [15.0, 30.0, 60.0])
def test_the_decay_uses_the_runners_own_tau_fitness_d(params, tau):
    p = dataclasses.replace(params, tau_fitness_d=tau, tau_rise_d=min(params.tau_rise_d, tau / 2.0),
                            tau_fatigue_d=min(params.tau_fatigue_d, tau / 2.0))
    km = _block(1.5, 0.0)
    tr = _tracker(p, km)
    got = tr.economy_k(140.0)
    assert got == pytest.approx(_replay_keff(p, km, 140), rel=1e-12)
    # and it is not the prior's mean
    p_mean = dataclasses.replace(p, tau_fitness_d=gt.TAU_FITNESS_MEAN_D)
    assert abs(got - _replay_keff(p_mean, km, 140)) > 0.1, (got, tau)


def test_two_runners_differing_only_in_tau_fade_differently(params):
    a = dataclasses.replace(params, tau_fitness_d=20.0, tau_rise_d=min(params.tau_rise_d, 10.0),
                            tau_fatigue_d=min(params.tau_fatigue_d, 10.0))
    b = dataclasses.replace(params, tau_fitness_d=60.0)
    km = _block(1.5, 0.0)
    ka, kb = _tracker(a, km).economy_k(140.0), _tracker(b, km).economy_k(140.0)
    assert ka < kb, (ka, kb)              # the shorter tau loses the gain faster


# (c4) ---------------------------------------------------------------------------------------------------------------
def test_the_fade_never_reads_an_arms_plan(test_cohort):
    """Two plans that execute the same running distances, differing in everything else an arm chooses (activity
    type, RPE, duration, non-running sessions, missed sessions), give the same K_eff at every morning read."""
    p = test_cohort[0]
    a, b = SimulatedPhysiology.for_profile(p), SimulatedPhysiology.for_profile(p)
    rng = random.Random(3)
    differ = 0
    for w in range(1, 21):
        for d in range(1, 8):
            t = 7.0 * (w - 1) + (d - 1)
            ka, kb = a._tracker.economy_k(t), b._tracker.economy_k(t)
            assert ka == kb, (w, d, ka, kb)
            differ += a.state(w, d) != b.state(w, d)
            dist = rng.choice([0.0, 4.0, 6.0, 10.0])
            if dist:
                a.record(w, d, "easy_run", 4, dist, 60.0, "full")
                b.record(w, d, rng.choice(["tempo_run", "interval", "long_run"]), rng.choice([6, 8, 9]), dist,
                         rng.uniform(40.0, 120.0), rng.choice(["full", "partial"]))
            else:
                b.record(w, d, rng.choice(["cross_train", "strength_train"]), 5, 0.0, 45.0, "full")
                b.record(w, d, "easy_run", 4, 5.0, 50.0, rng.choice(["disrupted", "skipped"]))   # missed: no km
    assert a._tracker.economy_k(140.0) == b._tracker.economy_k(140.0)
    assert differ > 50, ("control: the two plans leave different states", differ)


# beside them ----------------------------------------------------------------------------------------------------------
def test_the_read_is_path_independent(params):
    km = _block(1.4, 0.3)
    read_daily = gt.PhysiologyTracker(params, baseline_weekly_km=B)
    for d in range(140):
        read_daily.economy_k(float(d))
        read_daily.state_at(float(d))
        read_daily.add(gt.ExecutedSession.run(float(d), 300.0, 4, km[d] / gt.KM_PER_MILE, 3.0))
        read_daily.economy_k(float(d))                 # an evening read too
    never_read = _tracker(params, km)
    for t in (140.0, 140.5, 143.0, 160.0):
        assert read_daily.economy_k(t) == never_read.economy_k(t), t
    assert never_read.economy_k(140.0) == pytest.approx(_replay_keff(params, km, 140), rel=1e-12)


def test_the_rise_is_at_once(params):
    km = {d: (0.5 if d < 70 else 2.0) * B / 7.0 for d in range(140)}
    tr = gt.PhysiologyTracker(params, baseline_weekly_km=B)
    seen = 0
    for d in range(141):
        if d in (100, 120, 140):                       # K has risen past every earlier K_eff
            assert tr.economy_k(float(d)) == tr.running_km_per_week(float(d)), d
            seen += 1
        if d < 140:
            tr.add(gt.ExecutedSession.run(float(d), 300.0, 4, km[d] / gt.KM_PER_MILE, 3.0))
    assert seen == 3


def test_the_declared_variant_is_K_itself_and_the_convention_is_declared(params, monkeypatch):
    assert gt.VOLUME_ECONOMY_FADE_CONVENTION == "tau_fitness_d"
    assert gt.VOLUME_ECONOMY_FADE_CONVENTIONS == ("tau_fitness_d", "trailing_window")
    tr = _tracker(params, _block(1.4, 0.3))
    assert tr.economy_k(140.0) != tr.running_km_per_week(140.0)
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_FADE_CONVENTION", "trailing_window")
    for t in (0.0, 30.0, 119.0, 140.0):
        assert tr.economy_k(t) == tr.running_km_per_week(t), t
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_FADE_CONVENTION", "lag_on_the_rise")
    with pytest.raises(ValueError):
        tr.economy_k(140.0)


def test_inert_without_a_reference_volume(params):
    tr = gt.PhysiologyTracker(params)
    for d in range(60):
        tr.add(gt.ExecutedSession.run(float(d), 300.0, 4, 6.0, 3.0))
    assert tr.state_at(60.0).volume_economy_gain == 0.0
