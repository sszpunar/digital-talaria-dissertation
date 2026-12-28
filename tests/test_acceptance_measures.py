"""
The acceptance script for the single re-measurement, tested on CONSTRUCTED inputs only.

No runner here is drawn: every runner is gt.central_physiology() with k3 solved for its C by the generator's own
gt.central_fatigue_gain_k3, every history is a constructed catalog week, and every runner key is a constructed
one (not a generated r{index:05d} id), so no cohort, no profile store and no study or confirmatory index is read.
Each expected value is known by construction, or computed on an independent route through the implemented
gt.PhysiologyTracker. No limb value of any drawn cohort is computed, printed or kept.
"""
from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.data_gen.training_load import session_duration_min
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

ROOT = Path(__file__).resolve().parents[1]
WEEKS = 20


def acc():
    """The module under test, imported at call time so that a missing module fails each test, not collection."""
    from src.evaluation import acceptance
    return acceptance


# ---------------------------------------------------------------------------
# Constructed inputs
# ---------------------------------------------------------------------------

def params_at(c: float) -> gt.RunnerPhysiology:
    """The population-central runner with k3 solved for C by the generator's own solver."""
    return dataclasses.replace(gt.central_physiology(), fatigue_gain_k3=gt.central_fatigue_gain_k3(c))


def profile(key: str = "constructed-0") -> SimpleNamespace:
    """What executed_duration_min and runner_vdot read; nothing else of a profile."""
    return SimpleNamespace(runner_id=key, vo2_proxy=50.0, training_age_years=5.0,
                           weekly_mileage_baseline_mi=30.0,
                           preferences=SimpleNamespace(experience_level="intermediate"))


def day(week: int, d: int, activity: str, rpe: float = 1, minutes: float = 0.0, miles: float = 0.0) -> dict:
    return {"week_number": week, "day_number": d, "prescribed_activity_type": activity,
            "prescribed_distance_mi": miles, "prescribed_duration_min": minutes,
            "prescribed_rpe_target": rpe}


def cross_week(week: int, daily_dose: float, rpe: float = 3.0, rest_days=()) -> list:
    """Seven days of cross-training at a daily dose (RPE x minutes), rest on the named days."""
    return [day(week, d, "rest") if d in rest_days else day(week, d, "cross_train", rpe, daily_dose / rpe)
            for d in range(1, 8)]


def rest_week(week: int) -> list:
    return [day(week, d, "rest") for d in range(1, 8)]


def unit(weeks, c: float = 300.0, world: str = "turnover", key: str = "constructed-0", params=None):
    a = acc()
    p = params_at(c) if params is None else params
    prof = profile(key)
    vdot = rp.runner_vdot(prof)
    return a.RunnerUnit(
        key=key, profile=prof, weeks=tuple(tuple(w) for w in weeks),
        new_physiology=lambda: rp.SimulatedPhysiology(p, vdot, None, world, runner_id=None))


def w_star(c: float = 300.0) -> float:
    return gt.steady_state_optimum_au_per_day(params_at(c))


# The independent route for AT-3 and AT-4: the constructed cross-training history straight into the tracker.

def tracker_states(weeks, c: float, scale: float, world: str = "turnover"):
    """Morning performance on every day t = 0..140 (before that day's session), via gt.PhysiologyTracker."""
    tr = gt.PhysiologyTracker(params_at(c), world=world)
    out = {}
    for wk in weeks:
        for dd in sorted(wk, key=lambda x: x["day_number"]):
            t = rp.day_index(dd["week_number"], dd["day_number"])
            out[t] = tr.state_at(t).performance
            if dd["prescribed_activity_type"] == "cross_train":
                tr.add(gt.ExecutedSession.cross_train(
                    t, dd["prescribed_rpe_target"] * dd["prescribed_duration_min"] * scale,
                    dd["prescribed_rpe_target"]))
    out[140.0] = tr.state_at(140.0).performance
    return out


def low_dose_history(c: float = 300.0):
    """Cross-training every day at half the runner's w*: the joint input (m = 0.5)."""
    ws = w_star(c)
    return [cross_week(w, 0.5 * ws) for w in range(1, WEEKS + 1)]


def overload_history(c: float = 300.0):
    """Weeks 1-15 at 0.5 w*, weeks 16-17 at 2 w*, rest from day 119 (week 18): the AT-4 fail input."""
    ws = w_star(c)
    return ([cross_week(w, 0.5 * ws) for w in range(1, 16)] + [cross_week(w, 2.0 * ws) for w in (16, 17)]
            + [rest_week(w) for w in range(18, WEEKS + 1)])


def floored_history(c: float = 300.0):
    """The low-dose history plus one session of 30 w* on day 50 (week 8, day 2): the AT-3 fail input."""
    ws = w_star(c)
    h = low_dose_history(c)
    h[7] = list(h[7])
    h[7][1] = day(8, 2, "cross_train", 3.0, 30.0 * ws / 3.0)
    return h


# ---------------------------------------------------------------------------
# AT-2 share
# ---------------------------------------------------------------------------

def share_history(k_above: int, c: float = 300.0):
    """k weeks at a mean daily dose of 2 w*, the rest at 0.5 w*: share above w* is k/20 by construction."""
    ws = w_star(c)
    return [cross_week(w, (2.0 if w <= k_above else 0.5) * ws) for w in range(1, WEEKS + 1)]


def test_at2_share_passes_below_half():
    r = acc().at2_share([unit(share_history(9))])
    assert r.value["share_above"] == pytest.approx(9 / 20)
    assert r.passes is True


def test_at2_share_fails_at_exactly_half():
    """Pass is strictly below 50%: exactly half fails."""
    r = acc().at2_share([unit(share_history(10))])
    assert r.value["share_above"] == 0.5
    assert r.passes is False


def test_at2_share_counts_strictly_above():
    """A runner-week exactly at w* is not above it (strictly greater)."""
    ws = w_star()
    weeks = [cross_week(w, ws) for w in range(1, WEEKS + 1)]
    r = acc().at2_share([unit(weeks)])
    assert r.value["share_above"] == 0.0


def test_at2_share_weekly_mean_is_over_seven_days():
    """The weekly mean daily load is the week's sum over 7, rest days counting 0."""
    ws = w_star()
    # Six days at 1.2 w* and one rest day: mean 6 x 1.2 / 7 = 1.03 w*, above; five days: 0.857 w*, below.
    above = [cross_week(w, 1.2 * ws, rest_days=(1,)) for w in range(1, WEEKS + 1)]
    below = [cross_week(w, 1.2 * ws, rest_days=(1, 2)) for w in range(1, WEEKS + 1)]
    assert acc().at2_share([unit(above)]).value["share_above"] == 1.0
    assert acc().at2_share([unit(below)]).value["share_above"] == 0.0


def test_at2_share_pools_runner_weeks_across_runners():
    r = acc().at2_share([unit(share_history(20), key="constructed-a"), unit(share_history(0), key="constructed-b")])
    assert r.value["runner_weeks"] == 40
    assert r.value["share_above"] == 0.5


# ---------------------------------------------------------------------------
# The dose convention: read from the physiology, not copied
# ---------------------------------------------------------------------------

def test_dose_reads_strength_as_none():
    """Strength carries no dose (ground_truth_physiology refuses it one)."""
    ws = w_star()
    weeks = [[day(w, d, "strength_train", 9, 600.0) for d in range(1, 8)] for w in range(1, WEEKS + 1)]
    assert acc().at2_share([unit(weeks)]).value["share_above"] == 0.0
    weeks = [cross_week(w, 2.0 * ws) for w in range(1, WEEKS + 1)]
    assert acc().at2_share([unit(weeks)]).value["share_above"] == 1.0


def test_dose_convention_is_read_from_the_physiology(monkeypatch):
    """Change the physiology's own dose routing and the script follows: it reads the convention, it holds no copy."""
    ws = w_star()
    weeks = [cross_week(w, 1.5 * ws) for w in range(1, WEEKS + 1)]
    assert acc().at2_share([unit(weeks)]).value["share_above"] == 1.0
    original = rp.SimulatedPhysiology.record

    def halved(self, week_number, day_number, activity_type, goal_rpe, distance_mi, duration_min, status):
        if activity_type == "cross_train":
            duration_min = duration_min / 2.0
        return original(self, week_number, day_number, activity_type, goal_rpe, distance_mi, duration_min, status)

    monkeypatch.setattr(rp.SimulatedPhysiology, "record", halved)
    assert acc().at2_share([unit(weeks)]).value["share_above"] == 0.0


def test_dose_of_a_run_is_goal_rpe_times_its_minutes():
    a = acc()
    prof = profile()
    phys = rp.SimulatedPhysiology(params_at(300.0), rp.runner_vdot(prof), None, "turnover")
    assert a.prescribed_dose(phys, prof, day(1, 2, "easy_run", 3, 44.0, 5.0)) == 3 * 44.0
    assert a.prescribed_dose(phys, prof, day(1, 2, "strength_train", 6, 40.0)) == 0.0
    assert a.prescribed_dose(phys, prof, day(1, 2, "rest")) == 0.0


# ---------------------------------------------------------------------------
# AT-2b
# ---------------------------------------------------------------------------

def run_week(week: int, easy_mi: float, long_mi: float) -> list:
    """Day 1 rest; days 2-5 easy runs (RPE 2); days 6-7 long runs (RPE 8). The pool: (easy_run, 2), (long_run, 8)."""
    prof = profile()
    vdot = rp.runner_vdot(prof)
    days = [day(week, 1, "rest")]
    for d in range(2, 6):
        days.append(day(week, d, "easy_run", 2, round(session_duration_min(vdot, "easy_run", easy_mi), 1), easy_mi))
    for d in (6, 7):
        days.append(day(week, d, "long_run", 8, round(session_duration_min(vdot, "long_run", long_mi), 1), long_mi))
    return days


def stamped_mean(easy_mi: float, long_mi: float, activity: str, rpe: float) -> float:
    """By construction: the pick stamped on every run day (its own class), each run at the pick's pace."""
    vdot = rp.runner_vdot(profile())
    miles = [easy_mi] * 4 + [long_mi] * 2
    return sum(rpe * round(session_duration_min(vdot, activity, m), 1) for m in miles) / 7.0


def test_at2b_passes_when_the_envelope_straddles_w_star():
    ws = w_star()
    easy, long_ = 2.0, 8.0
    lightest, heaviest = stamped_mean(easy, long_, "easy_run", 2), stamped_mean(easy, long_, "long_run", 8)
    assert lightest < ws < heaviest            # the construction's precondition
    r = acc().at2b([unit([run_week(w, easy, long_) for w in range(1, WEEKS + 1)])])
    assert r.value["low_tail_below"] == 1.0
    assert r.value["high_tail_above"] == 1.0
    assert r.passes is True


def test_at2b_fails_when_the_heaviest_action_is_below_w_star():
    ws = w_star()
    easy, long_ = 0.5, 1.0
    assert stamped_mean(easy, long_, "long_run", 8) < ws
    r = acc().at2b([unit([run_week(w, easy, long_) for w in range(1, WEEKS + 1)])])
    assert r.value["high_tail_above"] == 0.0
    assert r.passes is False


def test_at2b_fails_when_one_tail_is_just_short_of_half():
    """Both tails >= 50%: 9 of 20 weeks whose heaviest action is above w* fails the high tail."""
    ws = w_star()
    weeks = [run_week(w, 2.0, 8.0) if w <= 9 else run_week(w, 0.5, 1.0) for w in range(1, WEEKS + 1)]
    assert stamped_mean(0.5, 1.0, "long_run", 8) < ws < stamped_mean(2.0, 8.0, "long_run", 8)
    r = acc().at2b([unit(weeks)])
    assert r.value["high_tail_above"] == pytest.approx(9 / 20)
    assert r.value["low_tail_below"] == 1.0
    assert r.passes is False


def test_at2b_rest_is_not_counted():
    """Rest is not AT-2b's lightest selectable action. Here the only non-rest action is cross-training at
    2 w* on six days, so the lightest week is above w* and the low tail is 0. Counting rest would stamp it on every
    cross-training day and put the week at 0, below w*, every week."""
    ws = w_star()
    weeks = [cross_week(w, 7.0 / 6.0 * 2.0 * ws, rest_days=(1,)) for w in range(1, WEEKS + 1)]
    r = acc().at2b([unit(weeks)])
    assert r.value["low_tail_below"] == 0.0
    assert r.passes is False


def test_at2b_stamps_a_pick_on_its_own_class_only():
    """harness_action_space.stamp_day: a non-running pick leaves the run days as they are. With the
    run days alone above w*, every action's week is above w*, so no week is below at the lightest."""
    ws = w_star()
    prof = profile()
    vdot = rp.runner_vdot(prof)
    long_mi = 1.0
    while 6 * 8 * round(session_duration_min(vdot, "long_run", long_mi), 1) / 7.0 <= 1.2 * ws:
        long_mi += 1.0
    weeks = []
    for w in range(1, WEEKS + 1):
        days = [day(w, 1, "cross_train", 1, 1.0)]
        days += [day(w, d, "long_run", 8, round(session_duration_min(vdot, "long_run", long_mi), 1), long_mi)
                 for d in range(2, 8)]
        weeks.append(days)
    r = acc().at2b([unit(weeks)])
    assert r.value["low_tail_below"] == 0.0     # stamping cross_train on run days would have put it below


def test_at2b_and_at2_share_read_the_same_week_for_the_catalog_pick():
    """A one-action week stamped with its own action is the catalog week: AT-2b's tails equal AT-2 share's
    reading of it."""
    ws = w_star()
    weeks = [cross_week(w, (2.0 if w <= 12 else 0.5) * ws) for w in range(1, WEEKS + 1)]
    a = acc()
    assert a.at2b([unit(weeks)]).value["high_tail_above"] == a.at2_share([unit(weeks)]).value["share_above"]


# ---------------------------------------------------------------------------
# AT-3
# ---------------------------------------------------------------------------

def test_at3_passes_with_no_runner_at_the_floor():
    states = tracker_states(low_dose_history(), 300.0, 1.0)
    assert min(states.values()) > 0.0           # the independent route: never at the floor
    r = acc().at3([unit(low_dose_history())])
    assert r.value["runners_at_floor"] == 0
    assert r.passes is True


def test_at3_fails_with_one_runner_at_the_floor():
    states = tracker_states(floored_history(), 300.0, 1.0)
    assert min(states.values()) == 0.0          # the independent route: a morning at the floor
    r = acc().at3([unit(floored_history(), key="constructed-a"), unit(low_dose_history(), key="constructed-b")])
    assert r.value["runners_at_floor"] == 1
    assert r.passes is False


def test_at3_reads_the_unperturbed_dose_on_every_morning():
    """AT-3 reads the dose as prescribed (scale 1.0), every morning t = 0..140."""
    a = acc()
    assert a.AT3_MORNINGS == tuple(float(t) for t in range(0, 141))
    r = a.at3([unit(floored_history())])
    states = tracker_states(floored_history(), 300.0, 1.0)
    floored = [t for t, p in sorted(states.items()) if p <= 0.0]
    assert r.value["first_floor_day"] == {"constructed-0": floored[0]}


# ---------------------------------------------------------------------------
# AT-4
# ---------------------------------------------------------------------------

def raised_at(weeks, t: float, c: float = 300.0, world: str = "turnover") -> int:
    hi, lo = tracker_states(weeks, c, 1.1, world)[t], tracker_states(weeks, c, 1.0, world)[t]
    return (hi > lo) - (hi < lo)


def test_at4_independent_route_signs():
    """The constructed inputs do what they are built to: +10% raises t = 119 on the low-dose history and lowers it
    on the overload history (independent route), at the module's governing read."""
    t = acc().AT4_GOVERNING_READ
    assert raised_at(low_dose_history(), t) == 1
    assert raised_at(overload_history(), t) == -1


def test_at4_passes_at_half():
    r = acc().at4([unit(low_dose_history(), key="constructed-a"), unit(overload_history(), key="constructed-b")])
    assert r.value["raised"] == 1 and r.value["lowered"] == 1 and r.value["tied"] == 0
    assert r.value["share_raised"] == 0.5
    assert r.passes is True


def test_at4_fails_below_half():
    units = [unit(low_dose_history(), key="constructed-a")] + [
        unit(overload_history(), key=f"constructed-{i}") for i in "bc"]
    r = acc().at4(units)
    assert r.value["share_raised"] == pytest.approx(1 / 3)
    assert r.passes is False


def test_at4_ties_stay_in_the_denominator():
    """Ties are not raises and stay in the denominator. A rest-only
    runner is a tie: +10% of no dose is no dose."""
    units = [unit(low_dose_history(), key="constructed-a"), unit(overload_history(), key="constructed-b"),
             unit([rest_week(w) for w in range(1, WEEKS + 1)], key="constructed-c")]
    r = acc().at4(units)
    assert r.value["tied"] == 1
    assert r.value["share_raised"] == pytest.approx(1 / 3)
    assert r.passes is False


def test_the_race_day_limb_governs_at_day_119_before_its_session():
    """The registered t = 119 reading governs. It is the morning of week 18 day 1, before that day's session:
    a session on day 119 changes nothing at the read."""
    a = acc()
    assert a.AT4_GOVERNING_READ == 119.0
    base = overload_history()
    with_session = [list(w) for w in base]
    with_session[17][0] = day(18, 1, "cross_train", 3.0, 100.0 * w_star() / 3.0)
    r0, r1 = a.at4([unit(base)]), a.at4([unit(with_session)])
    assert r0.value["share_raised"] == r1.value["share_raised"] == 0.0


def test_at4_race_day_is_simulated_directly_and_selects_nothing():
    """AT-4 is simulated directly at race_day; its counts are disclosed beside the governing read and do
    not enter the verdict. On the AT-4 fail input race_day raises while t = 119 lowers."""
    a = acc()
    r = a.at4([unit(overload_history())])
    assert r.passes is False
    disclosed = r.value["disclosed"]
    from src.simulation import race_day
    assert disclosed["race_day"]["t"] == race_day.race_day() == a.AT4_RACE_DAY_READ
    assert disclosed["race_day"]["raised"] == 1
    for label in ("t=126", "t=133", "t=139 before", "t=139 after", "t=141"):
        assert label in disclosed


# ---------------------------------------------------------------------------
# Members, worlds and counterparts
# ---------------------------------------------------------------------------

def test_monotone_member_marks_the_w_star_limbs_undefined():
    """No counterpart is defined for AT-2 share and AT-2b in the monotone world; AT-3 and AT-4 apply
    unchanged. Undefined limbs are marked, not dropped."""
    a = acc()
    m = a.measure_member([unit(low_dose_history(), world="monotone")], 300.0, "monotone")
    assert set(m.limbs) == set(a.LIMBS)
    for name in ("AT-2 share", "AT-2b"):
        assert m.limbs[name].defined is False and m.limbs[name].passes is None
    for name in ("AT-3", "AT-4"):
        assert m.limbs[name].defined is True
    assert m.passes_in_full is (m.limbs["AT-3"].passes and m.limbs["AT-4"].passes)


def test_monotone_at3_and_at4_read_the_monotone_tracker():
    """AT-4's sign on the monotone member is the monotone tracker's (independent route)."""
    a = acc()
    m = a.measure_member([unit(low_dose_history(), world="monotone")], 300.0, "monotone")
    assert m.limbs["AT-4"].value["raised"] == (raised_at(low_dose_history(), 119.0, world="monotone") == 1)


def test_member_refuses_a_unit_from_another_world():
    with pytest.raises(ValueError):
        acc().measure_member([unit(low_dose_history(), world="turnover")], 300.0, "monotone")


def test_turnover_member_defines_every_limb():
    a = acc()
    m = a.measure_member([unit(low_dose_history())], 300.0, "turnover")
    assert all(m.limbs[n].defined for n in a.LIMBS)


# ---------------------------------------------------------------------------
# The selection rule over {300, 350, 400}, joint across the two worlds
# ---------------------------------------------------------------------------

def constructed_matrix(passing):
    """A constructed matrix: every member's limbs at values that pass or fail by construction. `passing` is the
    set of (C, world) members that pass in full. Each member also carries the slope limbs at every slope of
    SLOPES, here equal at every slope to the study slope's."""
    a = acc()
    matrix = {}
    for c in a.SELECTABLE_C:
        for world in a.WORLDS:
            ok = (c, world) in passing
            limbs = {
                "AT-3": a.LimbResult.of("AT-3", {"runners_at_floor": 0 if ok else 3}),
                "AT-4": a.LimbResult.of("AT-4", {"share_raised": 0.6 if ok else 0.2}),
            }
            if world == "turnover":
                limbs["AT-2 share"] = a.LimbResult.of("AT-2 share", {"share_above": 0.4})
                limbs["AT-2b"] = a.LimbResult.of("AT-2b", {"low_tail_below": 0.6, "high_tail_above": 0.6})
            else:
                limbs["AT-2 share"] = a.LimbResult.undefined("AT-2 share")
                limbs["AT-2b"] = a.LimbResult.undefined("AT-2b")
            by_slope = {s: {n: limbs[n] for n in a.SLOPE_LIMBS} for s in a.SLOPES}
            matrix[(c, world)] = a.MemberResult(c=c, world=world, n_runners=1, limbs=limbs, by_slope=by_slope)
    return matrix


def test_selection_set_is_2a_s5s():
    a = acc()
    assert a.SELECTABLE_C == (300.0, 350.0, 400.0)
    assert tuple(gt.CENTRAL_OPTIMUM_AU_PER_DAY_SWEEP) == a.SELECTABLE_C
    assert a.WORLDS == ("turnover", "monotone")


def test_selection_smallest_passing_c():
    a = acc()
    both = {(c, w) for c in (350.0, 400.0) for w in a.WORLDS}
    s = a.apply_selection_rule(constructed_matrix(both))
    assert s.verdict == "PASS" and s.c == 350.0 and s.carried == (350.0,)


def test_selection_none_passing_is_fail_carried_at_all_three():
    a = acc()
    s = a.apply_selection_rule(constructed_matrix(set()))
    assert s.verdict == "FAIL" and s.c is None and s.carried == (300.0, 350.0, 400.0)


def test_selection_is_joint_across_worlds():
    """C is selected only where both worlds pass: turnover alone at 300 does not select 300."""
    a = acc()
    passing = {(300.0, "turnover"), (400.0, "turnover"), (400.0, "monotone")}
    s = a.apply_selection_rule(constructed_matrix(passing))
    assert s.verdict == "PASS" and s.c == 400.0


def test_selection_never_relaxes_a_limb():
    """A member whose recorded verdict disagrees with its value under the declared threshold is refused, so no
    verdict can be entered by hand past a limb's threshold."""
    a = acc()
    m = constructed_matrix(set())
    bad = m[(300.0, "turnover")]
    limbs = dict(bad.limbs)
    limbs["AT-4"] = dataclasses.replace(limbs["AT-4"], passes=True)     # 0.2 marked passing
    m[(300.0, "turnover")] = dataclasses.replace(bad, limbs=limbs)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m)


def test_selection_refuses_a_dropped_or_undefined_turnover_limb():
    a = acc()
    m = constructed_matrix({(c, w) for c in a.SELECTABLE_C for w in a.WORLDS})
    member = m[(300.0, "turnover")]
    dropped = {k: v for k, v in member.limbs.items() if k != "AT-2b"}
    m2 = dict(m)
    m2[(300.0, "turnover")] = dataclasses.replace(member, limbs=dropped)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m2)
    undef = dict(member.limbs)
    undef["AT-2b"] = a.LimbResult.undefined("AT-2b")
    m3 = dict(m)
    m3[(300.0, "turnover")] = dataclasses.replace(member, limbs=undef)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m3)


def test_selection_refuses_a_missing_member():
    a = acc()
    m = constructed_matrix(set())
    del m[(350.0, "monotone")]
    with pytest.raises(ValueError):
        a.apply_selection_rule(m)


def test_selection_rule_has_no_threshold_or_strike_parameter():
    import inspect
    assert list(inspect.signature(acc().apply_selection_rule).parameters) == ["matrix"]


# ---------------------------------------------------------------------------
# The slopes and the counting rule
# ---------------------------------------------------------------------------
# The script reads AT-2 share, AT-2b and AT-4 at VOLUME_ECONOMY_SLOPE 0, 0.001 and 0.002, 0.001 the study's slope
#   (the generator's frozen constant), at every member, each limb reported at each slope; AT-3 at the study's slope
#   only; AT-2 share and AT-2b undefined at every slope in the monotone world;
#   a limb that passes at 0.001 or 0.002 and fails at 0 is recorded SLOPE-DEPENDENT;
#   the choice of C reads each limb's verdict at the study's slope, and a pass there that fails at slope 0
#   does not count; a member passes in full only if every limb defined in its world counts;
#   the slope reaches the run only through the override mechanism (settings_override), restored after; the script
#   refuses if the generator's frozen slope is not 0.001.

def test_the_slopes_are_the_declared_ones_and_the_study_slope_is_the_generators():
    a = acc()
    assert a.SLOPES == (0.0, 0.001, 0.002)
    assert a.STUDY_SLOPE == 0.001 == gt.VOLUME_ECONOMY_SLOPE
    assert a.SLOPE_LIMBS == ("AT-2 share", "AT-2b", "AT-4")
    assert a.SLOPE_CONSTANT == "VOLUME_ECONOMY_SLOPE"


def running_unit(c: float = 300.0, world: str = "turnover", key: str = "constructed-run"):
    """A stand-in runner whose economy channel is live: a reference volume of 20 mi/week (the tracker's
    baseline_weekly_km) and easy runs of 5 mi on days 1-6 (30 mi/week), rest on day 7. Constructed: no draw."""
    a = acc()
    p = params_at(c)
    prof = profile(key)
    vdot = rp.runner_vdot(prof)
    weeks = tuple(tuple(day(w, d, "rest") if d == 7 else day(w, d, "easy_run", 3.0, 50.0, 5.0) for d in range(1, 8))
                  for w in range(1, WEEKS + 1))
    return a.RunnerUnit(
        key=key, profile=prof, weeks=weeks,
        new_physiology=lambda: rp.SimulatedPhysiology(p, vdot, 20.0 * gt.KM_PER_MILE, world, runner_id=None,
                                                      training_age_years=5.0))


def spy_states(monkeypatch):
    """Every state the tracker computes, with the slope its module held at that call: (slope, volume gain)."""
    seen = []
    real = gt.PhysiologyTracker.state_at

    def spy(self, *args, **kwargs):
        s = real(self, *args, **kwargs)
        seen.append((gt.VOLUME_ECONOMY_SLOPE, s.volume_economy_gain))
        return s

    monkeypatch.setattr(gt.PhysiologyTracker, "state_at", spy)
    return seen


@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_the_slope_reaches_the_physiology_at_each_slope(monkeypatch, world):
    """Each slope's executions run with the slope in the generator's module, and the physiology's volume gain is
    the slope's: 0 at slope 0, non-zero at 0.001, and twice that at 0.002 (the gain is linear in the slope)."""
    a = acc()
    seen = spy_states(monkeypatch)
    a.measure_member([running_unit(world=world)], 300.0, world)
    by = {s: [g for v, g in seen if v == s] for s in a.SLOPES}
    assert {v for v, _ in seen} == set(a.SLOPES)
    assert by[0.0] and all(g == 0.0 for g in by[0.0])
    assert any(g != 0.0 for g in by[0.001])
    assert len(by[0.002]) == len(by[0.001])
    assert by[0.002] == pytest.approx([2.0 * g for g in by[0.001]], rel=1e-12, abs=0.0)


def test_the_slope_reaches_the_run_through_the_override_mechanism_and_is_restored(monkeypatch):
    """Each slope is installed by settings_override.applied, with Settings naming the override and its drift table,
    at the member's world and C; nothing stays installed after."""
    from src.simulation import settings_override as so
    a = acc()
    installed = []
    real = so.applied

    def spy(settings):
        installed.append(settings)
        return real(settings)

    monkeypatch.setattr(so, "applied", spy)
    a.measure_member([running_unit(c=350.0)], 350.0, "turnover")
    assert [dict(s.overrides) for s in installed] == [{"VOLUME_ECONOMY_SLOPE": s} for s in a.SLOPES]
    assert all(s.world == "turnover" and s.central_optimum_au_per_day == 350.0 for s in installed)
    assert all(s.drift_reference_min is not None for s in installed)
    assert so.active() is None and gt.VOLUME_ECONOMY_SLOPE == 0.001


def test_member_reports_each_slope_limb_at_each_slope_and_at3_at_the_study_slope_only():
    a = acc()
    m = a.measure_member([running_unit()], 300.0, "turnover")
    assert set(m.by_slope) == set(a.SLOPES)
    for s in a.SLOPES:
        assert set(m.by_slope[s]) == set(a.SLOPE_LIMBS)
        assert all(r.defined for r in m.by_slope[s].values())
    for n in a.SLOPE_LIMBS:
        assert m.by_slope[a.STUDY_SLOPE][n] == m.limbs[n]
    assert "AT-3" in m.limbs and all("AT-3" not in m.by_slope[s] for s in a.SLOPES)


def test_monotone_member_leaves_the_w_star_limbs_undefined_at_every_slope():
    a = acc()
    m = a.measure_member([running_unit(world="monotone")], 300.0, "monotone")
    for s in a.SLOPES:
        for n in ("AT-2 share", "AT-2b"):
            assert m.by_slope[s][n].defined is False and m.by_slope[s][n].passes is None
        assert m.by_slope[s]["AT-4"].defined is True


def test_each_slope_is_measured_on_its_own_execution(monkeypatch):
    """AT-4 at each slope reads that slope's executions: with the measuring function made to record the slope in
    force when it runs, each slope's AT-4 value carries its own slope."""
    a = acc()
    real = a._at4_value

    def tagged(ex):
        return {**real(ex), "slope_in_force": gt.VOLUME_ECONOMY_SLOPE}

    monkeypatch.setattr(a, "_at4_value", tagged)
    m = a.measure_member([running_unit()], 300.0, "turnover")
    assert {s: m.by_slope[s]["AT-4"].value["slope_in_force"] for s in a.SLOPES} == {s: s for s in a.SLOPES}


def test_measurement_refuses_when_the_generators_slope_is_not_the_study_slope(monkeypatch):
    a = acc()
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_SLOPE", 0.002)
    with pytest.raises(ValueError):
        a.measure_member([running_unit()], 300.0, "turnover")


def member_with_slopes(at4_by_slope, world: str = "turnover", c: float = 300.0):
    """One member that passes in full at the study's slope on every limb but AT-4, whose share raised at each slope
    is given ({slope: share}); AT-2 share and AT-2b pass at every slope."""
    a = acc()
    at4 = {s: a.LimbResult.of("AT-4", {"share_raised": v}) for s, v in at4_by_slope.items()}
    if world == "turnover":
        w2 = {"AT-2 share": a.LimbResult.of("AT-2 share", {"share_above": 0.4}),
              "AT-2b": a.LimbResult.of("AT-2b", {"low_tail_below": 0.6, "high_tail_above": 0.6})}
    else:
        w2 = {"AT-2 share": a.LimbResult.undefined("AT-2 share"), "AT-2b": a.LimbResult.undefined("AT-2b")}
    by_slope = {s: {**w2, "AT-4": at4[s]} for s in a.SLOPES}
    limbs = {**by_slope[a.STUDY_SLOPE], "AT-3": a.LimbResult.of("AT-3", {"runners_at_floor": 0})}
    return a.MemberResult(c=c, world=world, n_runners=1, limbs=limbs, by_slope=by_slope)


def test_a_pass_at_the_study_slope_that_fails_at_slope_0_does_not_count():
    """AT-4 passes at 0.001 and fails at 0: SLOPE-DEPENDENT, it does not count, the member does not pass."""
    m = member_with_slopes({0.0: 0.2, 0.001: 0.6, 0.002: 0.7})
    assert m.limbs["AT-4"].passes is True
    assert m.slope_dependent("AT-4") is True
    assert m.counts("AT-4") is False
    assert m.passes_in_full is False


def test_a_pass_that_holds_at_slope_0_counts():
    m = member_with_slopes({0.0: 0.55, 0.001: 0.6, 0.002: 0.7})
    assert m.slope_dependent("AT-4") is False and m.counts("AT-4") is True and m.passes_in_full is True


def test_a_pass_at_the_upper_slope_only_is_recorded_slope_dependent_and_does_not_count():
    """Passes at the central or upper slope and fails at slope 0: recorded; it fails at the study's
    slope, so it does not count either way."""
    m = member_with_slopes({0.0: 0.2, 0.001: 0.3, 0.002: 0.6})
    assert m.slope_dependent("AT-4") is True and m.counts("AT-4") is False and m.passes_in_full is False


def test_a_failure_at_the_study_slope_is_not_rescued_by_slope_0():
    m = member_with_slopes({0.0: 0.6, 0.001: 0.3, 0.002: 0.3})
    assert m.slope_dependent("AT-4") is False and m.counts("AT-4") is False and m.passes_in_full is False


def test_the_counting_rule_reaches_section_5s_choice_of_c():
    """At C = 300 both worlds pass at the study's slope, but AT-4 fails at slope 0: 300 is not chosen; 350 is."""
    a = acc()
    matrix = constructed_matrix({(c, w) for c in (350.0, 400.0) for w in a.WORLDS})
    for w in a.WORLDS:
        matrix[(300.0, w)] = member_with_slopes({0.0: 0.2, 0.001: 0.6, 0.002: 0.6}, world=w, c=300.0)
    s = a.apply_selection_rule(matrix)
    assert s.verdict == "PASS" and s.c == 350.0
    for w in a.WORLDS:
        matrix[(300.0, w)] = member_with_slopes({0.0: 0.6, 0.001: 0.6, 0.002: 0.6}, world=w, c=300.0)
    assert a.apply_selection_rule(matrix).c == 300.0


def test_at3_is_counted_on_its_study_slope_verdict_alone():
    a = acc()
    m = member_with_slopes({0.0: 0.6, 0.001: 0.6, 0.002: 0.6})
    assert m.counts("AT-3") is True and m.slope_dependent("AT-3") is False
    limbs = dict(m.limbs)
    limbs["AT-3"] = a.LimbResult.of("AT-3", {"runners_at_floor": 1})
    assert dataclasses.replace(m, limbs=limbs).passes_in_full is False


def test_selection_refuses_a_member_missing_a_slope_or_a_slope_limb():
    a = acc()
    m = constructed_matrix(set())
    member = m[(300.0, "turnover")]
    short = {s: v for s, v in member.by_slope.items() if s != 0.002}
    m2 = dict(m)
    m2[(300.0, "turnover")] = dataclasses.replace(member, by_slope=short)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m2)
    no_at4 = {s: {n: r for n, r in v.items() if n != "AT-4"} for s, v in member.by_slope.items()}
    m3 = dict(m)
    m3[(300.0, "turnover")] = dataclasses.replace(member, by_slope=no_at4)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m3)


def test_selection_refuses_a_slope_verdict_that_is_not_its_values():
    """At every slope: a slope-0 verdict entered past its threshold is refused, so the counting rule cannot be
    passed by hand; and the study slope's entry must be the member's own limb."""
    a = acc()
    m = constructed_matrix({(c, w) for c in a.SELECTABLE_C for w in a.WORLDS})
    member = m[(300.0, "turnover")]
    by = {s: dict(v) for s, v in member.by_slope.items()}
    by[0.0]["AT-4"] = dataclasses.replace(a.LimbResult.of("AT-4", {"share_raised": 0.2}), passes=True)
    m2 = dict(m)
    m2[(300.0, "turnover")] = dataclasses.replace(member, by_slope=by)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m2)
    by = {s: dict(v) for s, v in member.by_slope.items()}
    by[a.STUDY_SLOPE]["AT-4"] = a.LimbResult.of("AT-4", {"share_raised": 0.9})
    m3 = dict(m)
    m3[(300.0, "turnover")] = dataclasses.replace(member, by_slope=by)
    with pytest.raises(ValueError):
        a.apply_selection_rule(m3)


# ---------------------------------------------------------------------------
# Prescription reading, admissible pool and counting
# ---------------------------------------------------------------------------

def test_the_prescription_reading_is_the_catalog():
    """The reading of "prescribed" in AT-2 share and AT-2b is the raw catalog."""
    a = acc()
    assert a.PRESCRIPTION_READING == "catalog"
    assert a.PRESCRIPTION_READING in a.PRESCRIPTION_READINGS


def test_the_cohort_path_no_longer_refuses_on_the_reading(monkeypatch):
    """With measure_member replaced by a stub (and the catalog by a constructed one, so nothing is drawn),
    _measure_matrix under the entry token reaches the selection rule: no "unruled" refusal."""
    a = acc()
    passing = {(c, w) for c in a.SELECTABLE_C for w in a.WORLDS}
    members = constructed_matrix(passing)
    measured = []

    def stub(units, c, world, *, _token=None):
        measured.append((c, world, len(units)))
        return members[(c, world)]

    monkeypatch.setattr(a, "measure_member", stub)
    monkeypatch.setattr(a.plan_catalog, "build_plan_catalog", lambda week, phase, p: cross_week(week, 1.0))
    matrix, selection = a._measure_matrix([profile("constructed-x")], _token=a._ENTRY)
    assert sorted(measured) == sorted((c, w, 1) for c in a.SELECTABLE_C for w in a.WORLDS)
    assert set(matrix) == passing
    assert selection.verdict == "PASS" and selection.c == 300.0


def test_the_entry_point_still_refuses():
    """The one route to a cohort refuses a record that is not in the authorization form; the frozen entry's own
    guards are held by tests/test_acceptance_frozen.py."""
    a = acc()
    assert a.AUTHORIZATION_FORM == "the acceptance test on the frozen generator"
    with pytest.raises(a.RemeasurementRefused, match="authoriz"):
        a.run_single_remeasurement({"acceptance": "spent"})


def no_run_week(week: int, cross_dose: float) -> list:
    """No running day: day 1 rest, days 2-6 cross-training (RPE 3) at `cross_dose` each, day 7 strength (RPE 6,
    40 min). Two picks: (cross_train, 3) and (strength_train, 6). The strength pick is stamped on every
    non-running day, so its week carries no dose; the cross-training pick's week is (5 x cross_dose + 3 x 40) / 7."""
    return ([day(week, 1, "rest")] + [day(week, d, "cross_train", 3.0, cross_dose / 3.0) for d in range(2, 7)]
            + [day(week, 7, "strength_train", 6.0, 40.0)])


def test_a_zero_dose_strength_pick_is_not_in_the_admissible_pool():
    """A week with no running day, where the strength pick's stamped week is 0: it is excluded, so the lightest
    admissible action is the cross-training pick, above w*, and the low tail is 0. The pick that is admitted has
    zero-dose days in its week (rest, and none other): the pool reads the week's mean, not each day."""
    ws = w_star()
    cross = 2.0 * ws
    assert (5 * cross + 3 * 40.0) / 7.0 > ws        # the construction's precondition: the dosed pick is above w*
    r = acc().at2b([unit([no_run_week(w, cross) for w in range(1, WEEKS + 1)])])
    assert r.value["low_tail_below"] == 0.0         # counting the zero-dose pick would put every week below
    assert r.value["high_tail_above"] == 1.0
    assert r.value["runner_weeks"] == WEEKS


def test_a_week_whose_every_pick_carries_no_dose_refuses():
    """Every non-rest day strength in one week: every pick's stamped week is 0, the admissible pool is empty, and
    the runner-week is refused."""
    ws = w_star()
    weeks = [cross_week(w, 2.0 * ws) for w in range(1, WEEKS + 1)]
    weeks[4] = [day(5, 1, "rest")] + [day(5, d, "strength_train", 6.0, 40.0) for d in range(2, 8)]
    with pytest.raises(ValueError, match="admissible pool is empty"):
        acc().at2b([unit(weeks)])


def test_a_pass_at_slopes_0_and_0001_that_fails_at_0002_counts():
    """The one exclusion is a failure at slope 0; a failure at the upper
    slope only is reported, not counted against the member."""
    m = member_with_slopes({0.0: 0.6, 0.001: 0.6, 0.002: 0.2})
    assert m.by_slope[0.002]["AT-4"].passes is False
    assert m.slope_dependent("AT-4") is False
    assert m.counts("AT-4") is True
    assert m.passes_in_full is True


# ---------------------------------------------------------------------------
# AT-2b's registered pool
# ---------------------------------------------------------------------------
# AT-2b's pool follows the registered rule: strength is never in the pool; zero-dose picks are excluded.

def strength_week(week: int, long_mi: float, cross_dose: float) -> list:
    """Day 1 rest; days 2-5 long runs (RPE 8) at `long_mi`; day 6 cross-training (RPE 3) at `cross_dose`; day 7
    strength (RPE 6, 40 min). Three picks: (long_run, 8), (cross_train, 3), (strength_train, 6). The strength
    pick is stamped on the two non-running days only, so its week is the four runs alone: dosed, and the lightest."""
    vdot = rp.runner_vdot(profile())
    minutes = round(session_duration_min(vdot, "long_run", long_mi), 1)
    return ([day(week, 1, "rest")] + [day(week, d, "long_run", 8, minutes, long_mi) for d in range(2, 6)]
            + [day(week, 6, "cross_train", 3.0, cross_dose / 3.0), day(week, 7, "strength_train", 6.0, 40.0)])


def test_strength_is_never_in_the_dose_limbs_pool_even_when_its_stamped_week_carries_dose():
    """The strength pick's stamped week is the four runs alone: above 0, so a zero-dose exclusion alone would
    admit it, and below w*, so it would be the lightest action and put every week below. Under the
    registered rule it is never in the pool: the lightest action is the long-run pick, (runs + cross) / 7, above w*,
    and the low tail is 0."""
    a = acc()
    ws = w_star()
    vdot = rp.runner_vdot(profile())
    long_mi = 1.0
    runs = 4 * 8 * round(session_duration_min(vdot, "long_run", long_mi), 1)
    cross = 7.0 * ws
    weeks = [strength_week(w, long_mi, cross) for w in range(1, WEEKS + 1)]
    u = unit(weeks)
    phys = u.new_physiology()
    strength_mean = sum(a._stamped_dose(phys, u.profile, d, weeks[0][6]) for d in weeks[0]) / 7.0
    # the construction's preconditions: the strength pick is dosed and below w*; the rest above
    assert strength_mean == pytest.approx(runs / 7.0)
    assert 0.0 < strength_mean < ws < (runs + cross) / 7.0
    r = a.at2b([u])
    assert r.value["low_tail_below"] == 0.0         # with strength in the pool, every week would be below (1.0)
    assert r.value["high_tail_above"] == 1.0
    assert r.value["runner_weeks"] == WEEKS


def test_zero_dose_exclusion_is_kept_for_a_pick_that_is_not_strength():
    """No strength action at all: day 1 rest, days 2-4 cross-training at RPE 0, days 5-7 at RPE 3, each the same
    minutes. The (cross_train, 0) pick stamps RPE 0 on every cross-training day, so its week carries no dose and is
    excluded by the zero-dose rule; the (cross_train, 3) pick's week is 2 w*, so the low tail is 0 (1.0 if the
    zero-dose pick were counted)."""
    ws = w_star()
    minutes = 7.0 * ws / 9.0                        # (6 x 3 x minutes) / 7 = 2 w*
    week = lambda w: ([day(w, 1, "rest")] + [day(w, d, "cross_train", 0.0, minutes) for d in range(2, 5)]
                      + [day(w, d, "cross_train", 3.0, minutes) for d in range(5, 8)])
    assert 6 * 3.0 * minutes / 7.0 == pytest.approx(2.0 * ws)
    r = acc().at2b([unit([week(w) for w in range(1, WEEKS + 1)])])
    assert r.value["low_tail_below"] == 0.0
    assert r.value["high_tail_above"] == 1.0
    assert r.value["runner_weeks"] == WEEKS


# ---------------------------------------------------------------------------
# The entry point and the cohort refusals
# ---------------------------------------------------------------------------

def test_entry_point_refuses_without_the_authorization_form():
    """Each record here is not in the authorization form and is refused for the form."""
    a = acc()
    assert a.AUTHORIZATION_FORM == "the acceptance test on the frozen generator"
    for record in (None, {}, {"acceptance": "spent"}, object()):
        with pytest.raises(a.RemeasurementRefused, match="authoriz"):
            a.run_single_remeasurement(record)


def test_entry_point_refuses_even_with_a_form_set(monkeypatch):
    """No record of another form can satisfy the check."""
    a = acc()
    monkeypatch.setattr(a, "AUTHORIZATION_FORM", "anything")
    with pytest.raises(a.RemeasurementRefused):
        a.run_single_remeasurement({"anything": True})


def test_measurement_refuses_a_generated_runner_id():
    """A unit keyed by a generated id (r{index:05d}) is a cohort runner: refused outside the entry point."""
    a = acc()
    for fn in (a.at2_share, a.at2b, a.at3, a.at4):
        with pytest.raises(a.RemeasurementRefused):
            fn([unit(low_dose_history(), key="r00007")])
    with pytest.raises(a.RemeasurementRefused):
        a.measure_member([unit(low_dose_history(), key="r02999")], 300.0, "turnover")


def test_cohort_assembly_refuses_outside_the_entry_point():
    a = acc()
    with pytest.raises(a.RemeasurementRefused):
        a._member_units([profile()], 300.0, "turnover")
    with pytest.raises(a.RemeasurementRefused):
        a._measure_matrix([profile()])


def test_cohort_assembly_refuses_a_reading_other_than_the_catalog(monkeypatch):
    """The reading is "catalog". The guard stays: with the constant set back to None, or to "corrected" (not built),
    the cohort path refuses."""
    a = acc()
    for reading in (None, "corrected"):
        monkeypatch.setattr(a, "PRESCRIPTION_READING", reading)
        with pytest.raises(a.RemeasurementRefused):
            a._measure_matrix([profile()], _token=a._ENTRY)


def test_cohort_assembly_reads_the_generator_through_its_own_functions(monkeypatch):
    """The cohort path builds each member's runners with SimulatedPhysiology.for_profile at (world, C) and their
    weeks with build_plan_catalog(week, MARATHON_PHASE_SCHEDULE[week], profile), weeks 1..20. Checked with both
    replaced by constructed stand-ins, so nothing is drawn."""
    a = acc()
    calls = {"phys": [], "cat": []}

    def fake_for_profile(p, seed=None, world="turnover", central_optimum_au_per_day=300.0, **kw):
        calls["phys"].append((p.runner_id, str(gt.DoseResponseWorld(world).value), central_optimum_au_per_day))
        return rp.SimulatedPhysiology(params_at(central_optimum_au_per_day), rp.runner_vdot(p), None, world)

    def fake_catalog(week, phase, p):
        calls["cat"].append((week, phase))
        return cross_week(week, 0.5 * w_star())

    monkeypatch.setattr(a.rp.SimulatedPhysiology, "for_profile", staticmethod(fake_for_profile))
    monkeypatch.setattr(a.plan_catalog, "build_plan_catalog", fake_catalog)
    units = a._member_units([profile("constructed-x")], 350.0, "monotone", _token=a._ENTRY)
    assert len(units) == 1 and len(units[0].weeks) == WEEKS
    units[0].new_physiology()
    assert calls["phys"] == [("constructed-x", "monotone", 350.0)]
    assert calls["cat"] == [(w, a.MARATHON_PHASE_SCHEDULE[w]) for w in range(1, WEEKS + 1)]


# ---------------------------------------------------------------------------
# What the script reads, and what it never does
# ---------------------------------------------------------------------------

ARM_MODULE_PREFIXES = ("src.models", "src.training", "src.constraints", "src.pilot")
ARM_MODULES = ("src.evaluation.estimand", "src.evaluation.comparison_evaluator", "src.evaluation.evaluator",
               "src.evaluation.gate_sweep", "src.evaluation.repeated_measures_analysis", "src.evaluation.panels",
               "src.simulation.replicate_matrix", "src.simulation.run_world", "src.simulation.output_reuse")


def test_reads_no_arm_no_selection_no_estimand():
    """The module's import closure, in a fresh interpreter, holds no arm, no plan-maker's selection, no constraint
    layer and no estimand."""
    code = ("import sys; import src.evaluation.acceptance; "
            "print('\\n'.join(sorted(m for m in sys.modules if m.startswith('src'))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    mods = out.split()
    assert "src.evaluation.acceptance" in mods
    bad = [m for m in mods if m.startswith(ARM_MODULE_PREFIXES) or m in ARM_MODULES or m.endswith("_simulation")]
    assert bad == []


def test_full_execution_reads_no_adherence_path(monkeypatch):
    """Full execution governs AT-3 and AT-4: no adherence model, no constraint layer."""
    from src.simulation import adherence_model as am

    def refuse(*args, **kwargs):
        raise AssertionError("the adherence path was read")

    for name in ("simulate_adherence", "run_day"):
        monkeypatch.setattr(am, name, refuse)
    a = acc()
    a.measure_member([unit(low_dose_history())], 300.0, "turnover")


def test_module_prints_logs_and_writes_nothing():
    src = (ROOT / "src" / "evaluation" / "acceptance.py").read_text(encoding="utf-8")
    for token in ("print(", "open(", "logging", "write_text", "write_bytes", "json.dump"):
        assert token not in src
