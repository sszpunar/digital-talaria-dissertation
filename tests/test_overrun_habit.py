"""The overrun habit.

S2 (adherence_model.simulate_adherence): at a running session that passes S0 and S1 and is neither under-reached,
obligation-cut nor a make-up fire ("make-up first, otherwise overrun may fire"), the intended distance
is prescribed x (1 + m) when _execution_uniform("overrun", runner, week, day) < o_i x f, with
o_i = 2 x OVERRUN_RATE x _execution_uniform("overrun_tendency", runner) (overrun_tendency), f the day's
fatigue_execution_factor, and m = lo + (hi - lo) x _execution_uniform("overrun_size", runner, week, day) on
OVERRUN_SIZE. The executed distance is capped at OVERRUN_MAX_MULTIPLE x the prescription (on the run as
executed). A runner-week may exceed 1.05 of its prescription by overrun only.

The guards, modeled on tests/test_makeup_load.py's:
(i)   at OVERRUN_RATE = 0 the logs equal today's, byte for byte, with a platform-independent pin
      (the training logs and run_day's rounded form on every platform; run_day's raw digests on the reference platform);
(ii)  two profiles identical but for type give identical o_i;
(iii) overrun never fires on an under-reached, obligation-cut or make-up run;
(iv)  the fire key, asserted directly, as tests/test_makeup_load.py's test (x) does for make-up;
(v)   every overrun run lies within the single-run bound;
(vi)  no overrun run crosses the 0.85 cut upward;
(vii) the missed set and every make-up fire are identical with overrun on and off.

The property "two plans give the same added load per runner-week and the same downstream state" fails by
construction, as for make-up: the added miles are m x each arm's own prescription, gated by each arm's own
fatigue state, and the constraint layer reads the raised actual the next week.

Every test is played through run_day and carries a control it can bite. No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import platform

import pytest

from src.data_gen.profile_generator import PROFILE_TYPES
from src.simulation import adherence_model as am
from src.simulation.runner_physiology import EXECUTED_STATUSES, RUN_ACTIVITIES, SimulatedPhysiology
from tests import leak_harness as LH
from tests import neutral_settings

MISSED = ("disrupted", "skipped")
DAYS = [(w, d) for w in range(1, 21) for d in range(1, 8)]
# The plans of tests/test_makeup_load.py, copied: (activity, distance, RPE, duration) by day; None is rest.
WEEK_A = [("easy_run", 5.0, 4, None)] * 2 + [None] + [("easy_run", 5.0, 4, None)] * 3 + [None]
WEEK_B = [("interval", 6.0, 9, None), ("long_run", 16.0, 6, None), ("cross_train", 0.0, 3, 45.0),
          ("tempo_run", 7.0, 7, None), ("long_run", 18.0, 6, None), ("strength_train", 0.0, 5, 30.0), None]
WEEK_C = [("long_run", 18.0, 6, None), ("easy_run", 3.0, 4, None), ("easy_run", 4.0, 4, None),
          ("cross_train", 0.0, 3, 40.0), ("long_run", 14.0, 6, None), ("recovery_run", 3.0, 3, None),
          ("easy_run", 5.0, 4, None)]
PLANS = (WEEK_A, WEEK_B, WEEK_C)

# Guard (i)'s pins, taken on the reference platform. The forms are tests/test_makeup_load.py's.
PIN = {
    "gen_logs turnover": "f79b3573f302f7d47af59042ddc1ec83c95bb74a55b125a38a3eebd9e9e92b8b",
    "gen_logs monotone": "805d6cab23cbddc1bcc9b43ea803dd7f27b08c93f5293848271f30f447516a73",
    "run_day WEEK_A rounded": "5aa16ec63f139f7853e7853a62920ba739bc2ab491468faa550abc72cc69c521",
    "run_day WEEK_B rounded": "1259952e126c8638b4a25f26253f618c01c0027adcfa043a9247cc63f5c574b4",
}
PIN_REFERENCE = {
    "run_day WEEK_A": "a1ba9e454c0ff556ccff759a2bc9810ec0e33cd0bca777de53858bd5eeabdebf",
    "run_day WEEK_B": "23911929addb297b008bb308c91f34ff794cde9998b105793ea91c3e73520b3d",
}
STATE_SIG = 10
REFERENCE_PLATFORM = ("Windows", "AMD64", "3.11")   # as tests/test_makeup_load.py's


def _on_reference_platform() -> bool:
    here = (platform.system(), platform.machine(), ".".join(platform.python_version_tuple()[:2]))
    return here == REFERENCE_PLATFORM


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:48]


_ORIG = am.simulate_adherence   # the function under test, taken once at import
_SIG = inspect.signature(_ORIG)


def _off(**b):
    """The same pure call with OVERRUN_RATE = 0 (no state is touched)."""
    saved = am.OVERRUN_RATE
    am.OVERRUN_RATE = 0.0
    try:
        return _ORIG(**b)
    finally:
        am.OVERRUN_RATE = saved


class _Calls:
    """Every simulate_adherence call run_day makes: its arguments, its output, `base` (the same call with no overrun)
    and, for a call with a make-up carry, `nocarry` (the same call with the carry set to 0). Each instance wraps the
    module's own function, never a previous wrapper."""

    def __init__(self, monkeypatch):
        self.rows = []

        def wrap(*a, **k):
            b = _SIG.bind(*a, **k).arguments
            out = _ORIG(*a, **k)
            run = b["activity_type"] in RUN_ACTIVITIES
            carry = b.get("makeup_carry_mi", 0.0)
            self.rows.append(dict(
                rid=b["profile"].runner_id, w=b["week_number"], d=b["day_number"], act=b["activity_type"],
                p=b["prescribed_distance_mi"], carry=carry, phys=b["physiology"], b=b, out=out,
                base=_off(**b) if run else out,
                nocarry=_ORIG(**{**b, "makeup_carry_mi": 0.0}) if carry > 0.0 else out))
            return out

        monkeypatch.setattr(am, "simulate_adherence", wrap)

    def executed_runs(self):
        return [r for r in self.rows if r["act"] in RUN_ACTIVITIES and r["out"][3] in EXECUTED_STATUSES]


def _rule(r):
    """The rule's inputs for one call, re-derived from (runner, week, day), the day's reading and the carry:
    (under-reached, obligation-cut, make-up fire, the day's overrun draw below o_i x f)."""
    rid, w, d = r["rid"], r["w"], r["d"]
    f = am.fatigue_execution_factor(r["phys"])
    _, under, oblig = am.execution_share(rid, w, d, f)
    makeup = r["carry"] > 0.0 and am._execution_uniform("makeup", rid, w, d) < am.makeup_tendency(rid)
    draw = am._execution_uniform("overrun", rid, w, d) < am.overrun_tendency(rid) * f
    return under, oblig, makeup, draw


def _play(p, plan, phys=None):
    """Twenty weeks of plan through run_day: {(week, day): output}, and the physiology after."""
    phys = phys or SimulatedPhysiology.for_profile(p)
    out = {}
    for w, d in DAYS:
        day = plan[d - 1]
        if day is None:
            continue
        act, dist, rpe, dur = day
        out[(w, d)] = am.run_day(phys, p, act, dist, rpe, w, d, None, prescribed_duration_min=dur)
    return out, phys


def _state(phys):
    return dataclasses.astuple(phys.state(21, 1))


# (i) ---------------------------------------------------------------------------------------------------------------
def _digests(cohort, tmp_path):
    """tests/test_makeup_load.py's _digests, copied: the training logs of 4 runners in both worlds, and run_day's
    outputs and end state for WEEK_A and WEEK_B on 12 runners, raw and with the state rounded."""
    got = {}
    for world in ("turnover", "monotone"):
        d = tmp_path / world
        d.mkdir(parents=True)
        H = LH.gen_logs(cohort[:4], str(d), world=world)
        rows = [tuple(getattr(e, f.name) for f in dataclasses.fields(e) if f.name != "log_id")
                for rid in sorted(H) for e in H[rid]]
        got[f"gen_logs {world}"] = hashlib.sha256(repr(rows).encode()).hexdigest()
    for name, plan in (("WEEK_A", WEEK_A), ("WEEK_B", WEEK_B)):
        rows, rounded = [], []
        for p in cohort[:12]:
            out, phys = _play(p, plan)
            rows += [(p.runner_id, w, d, out[(w, d)]) for w, d in DAYS if (w, d) in out]
            rounded += [(p.runner_id, w, d, out[(w, d)]) for w, d in DAYS if (w, d) in out]
            rows.append((p.runner_id, "state", _state(phys)))
            rounded.append((p.runner_id, "state", tuple(float(f"{x:.{STATE_SIG}g}") if isinstance(x, float) else x
                                                        for x in _state(phys))))
        got[f"run_day {name}"] = hashlib.sha256(repr(rows).encode()).hexdigest()
        got[f"run_day {name} rounded"] = hashlib.sha256(repr(rounded).encode()).hexdigest()
    return got


def test_i_at_overrun_rate_zero_the_log_equals_todays(test_cohort, tmp_path, monkeypatch):
    declared = am.OVERRUN_RATE
    # The later generator changes are set to their neutral values (tests/neutral_settings.py; the key theorem,
    # tests/test_badweek_taper_and_rate.py (b5)).
    neutral_settings.neutralize(monkeypatch)
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    zero = _digests(test_cohort, tmp_path / "zero")
    assert {k: zero[k] for k in PIN} == PIN
    monkeypatch.setattr(am, "OVERRUN_RATE", declared)
    live = _digests(test_cohort, tmp_path / "live")
    assert all(live[k] != PIN[k] for k in PIN), ("control: the declared rate leaves a pinned log unchanged", live)


@pytest.mark.skipif(not _on_reference_platform(),
                    reason=f"bit-identity of the raw run_day digests is asserted only on the reference platform "
                           f"{REFERENCE_PLATFORM}; the rounded form runs everywhere")
def test_i_on_the_reference_platform_the_raw_run_day_digests_are_bit_identical(test_cohort, tmp_path, monkeypatch):
    declared = am.OVERRUN_RATE
    # The later generator changes are set to their neutral values (tests/neutral_settings.py; the key theorem,
    # tests/test_badweek_taper_and_rate.py (b5)).
    neutral_settings.neutralize(monkeypatch)
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    zero = _digests(test_cohort, tmp_path / "zero")
    assert {k: zero[k] for k in PIN_REFERENCE} == PIN_REFERENCE
    monkeypatch.setattr(am, "OVERRUN_RATE", declared)
    live = _digests(test_cohort, tmp_path / "live")
    assert all(live[k] != PIN_REFERENCE[k] for k in PIN_REFERENCE), ("control: the declared rate leaves a pin", live)


# (ii) --------------------------------------------------------------------------------------------------------------
def test_ii_two_profiles_identical_but_for_type_give_identical_o_and_sessions(runners, monkeypatch):
    assert list(inspect.signature(am.overrun_tendency).parameters) == ["runner_id"]
    assert set(PROFILE_TYPES) >= {p.profile_type for p in runners}
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.5)
    n_fired = 0
    for p in runners[:12]:
        first = None
        for t in PROFILE_TYPES:
            q = dataclasses.replace(p, profile_type=t)
            calls = _Calls(monkeypatch)
            out, phys = _play(q, WEEK_C)
            got = (am.overrun_tendency(q.runner_id), out, _state(phys))
            if first is None:
                first = got
                n_fired += sum(1 for r in calls.rows if r["out"] != r["base"])
            assert got == first, (p.runner_id, t)
    assert n_fired > 0, "control: no overrun fired, so the type could not have reached one"


# (iii) -------------------------------------------------------------------------------------------------------------
def test_iii_overrun_never_fires_on_an_under_reached_obligation_cut_or_make_up_run(runners, monkeypatch):
    """An executed run that is under-reached, obligation-cut or a make-up fire plays exactly as with no overrun, and the
    control counts, for each exclusion, the runs whose day's draw was below o_i x f (so the rule would have fired)."""
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.5)
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    seen = {"under-reached": 0, "obligation-cut": 0, "make-up": 0}
    n_fired = 0
    for plan in PLANS:
        for p in runners:
            calls = _Calls(monkeypatch)
            _play(p, plan)
            for r in calls.executed_runs():
                under, oblig, makeup, draw = _rule(r)
                if under or oblig or makeup:
                    assert r["out"] == r["base"], (r["rid"], r["w"], r["d"], under, oblig, makeup, r["out"], r["base"])
                    for name, flag in (("under-reached", under), ("obligation-cut", oblig), ("make-up", makeup)):
                        seen[name] += flag and draw
                else:
                    n_fired += r["out"] != r["base"]
    assert all(v > 0 for v in seen.values()), ("control: an exclusion was never tested by a firing draw", seen)
    assert n_fired > 0, "control: no overrun fired on an eligible run"


# (iv) --------------------------------------------------------------------------------------------------------------
def test_iv_an_overrun_fires_exactly_when_the_days_draw_is_below_o_times_f(runners, monkeypatch):
    """The fire key and the size key, as tests/test_makeup_load.py's (x) asserts make-up's. For every running call
    run_day makes, `alt` is the same pure call with no overrun and the prescription raised to prescribed x (1 + m), m
    re-derived here from _execution_uniform("overrun_size", runner, week, day). An eligible executed run whose day's
    draw is below o_i x f plays as alt in distance, logged time and RPE; every other session, non-running ones
    included, plays as the same call with no overrun."""
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.5)
    lo, hi = am.OVERRUN_SIZE
    n_fire = n_visible = n_nofire = n_excluded_draw = 0
    for plan in PLANS:
        for p in runners:
            calls = _Calls(monkeypatch)
            _play(p, plan)
            for r in calls.rows:
                if r["act"] not in RUN_ACTIVITIES:
                    assert r["out"] == r["base"], (r["rid"], r["w"], r["d"], r["act"])
                    continue
                under, oblig, makeup, draw = _rule(r)
                executed = r["out"][3] in EXECUTED_STATUSES
                if executed and draw and not (under or oblig or makeup):
                    m = lo + (hi - lo) * am._execution_uniform("overrun_size", r["rid"], r["w"], r["d"])
                    alt = _off(**{**r["b"], "prescribed_distance_mi": r["p"] * (1.0 + m)})
                    assert r["out"][:3] == alt[:3], (r["rid"], r["w"], r["d"], r["out"], alt)
                    n_fire += 1
                    n_visible += r["out"][0] > r["base"][0]
                else:
                    assert r["out"] == r["base"], (r["rid"], r["w"], r["d"], r["out"], r["base"])
                    n_nofire += executed
                    n_excluded_draw += executed and draw
    assert n_fire > 0, "control: no overrun fired by the rule"
    assert n_visible > 0, "control: no overrun run visibly longer than the call with no overrun"
    assert n_nofire > 0, "control: no executed run where the rule does not fire"
    assert n_excluded_draw > 0, "control: no excluded run with a firing draw"


# (v) ---------------------------------------------------------------------------------------------------------------
def test_v_every_overrun_run_lies_within_the_single_run_bound(runners, monkeypatch):
    """Every overrun run's executed distance is at most OVERRUN_MAX_MULTIPLE x its prescription, at the
    headline size and at the "Runs 6 when prescribed 3" point of OVERRUN_SIZE_SWEEP (m = 1.0), where rounding up
    would carry some runs past 2x. The control counts the runs whose uncapped distance (the same pure call with the
    prescription raised to prescribed x (1 + m) and no overrun) exceeds the bound, so the cap is read."""
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.5)
    assert (1.0, 1.0) in am.OVERRUN_SIZE_SWEEP
    n_fired = n_capped = 0
    for size in (am.OVERRUN_SIZE, (1.0, 1.0)):
        monkeypatch.setattr(am, "OVERRUN_SIZE", size)
        lo, hi = size
        for plan in PLANS:
            for p in runners:
                calls = _Calls(monkeypatch)
                _play(p, plan)
                for r in calls.executed_runs():
                    under, oblig, makeup, draw = _rule(r)
                    if not draw or under or oblig or makeup:
                        continue
                    assert r["out"][0] <= am.OVERRUN_MAX_MULTIPLE * r["p"], (r["rid"], r["w"], r["d"], r["out"], size)
                    n_fired += 1
                    m = lo + (hi - lo) * am._execution_uniform("overrun_size", r["rid"], r["w"], r["d"])
                    n_capped += _off(**{**r["b"], "prescribed_distance_mi": r["p"] * (1.0 + m)})[0] > \
                        am.OVERRUN_MAX_MULTIPLE * r["p"]
    assert n_fired > 0, "control: no overrun fired"
    assert n_capped > 0, "control: no uncapped overrun run exceeds the bound, so the cap is never read"


# (vi) --------------------------------------------------------------------------------------------------------------
def test_vi_no_overrun_run_crosses_the_cut_upward(runners, monkeypatch):
    """No executed run's label is below 0.85 with no overrun and at or above it with one. By property: every run the
    rule may fire on (neither under-reached, obligation-cut nor a make-up fire) is at or above the cut with no overrun
    (its share is at least 0.95, and rounding moves it by at most ROUND_TOLERANCE)."""
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.5)
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    cut = am.FULL_COMPLETION_THRESHOLD
    assert cut == 0.85
    n_fired = n_below_excluded = 0
    for plan in PLANS:
        for p in runners:
            calls = _Calls(monkeypatch)
            _play(p, plan)
            for r in calls.executed_runs():
                assert not (r["base"][4] < cut <= r["out"][4]), (r["rid"], r["w"], r["d"], r["out"], r["base"])
                under, oblig, makeup, draw = _rule(r)
                if under or oblig or makeup:
                    n_below_excluded += r["base"][4] < cut
                    continue
                assert r["base"][4] >= cut and r["base"][3] == "full", (r["rid"], r["w"], r["d"], r["base"])
                n_fired += draw
    assert n_fired > 0, "control: no overrun fired"
    assert n_below_excluded > 0, "control: no excluded run below the cut, so a crossing could not be shown"


# (vii) -------------------------------------------------------------------------------------------------------------
def test_vii_the_missed_set_and_every_make_up_fire_are_identical_with_overrun_on_and_off(runners, monkeypatch):
    """The missed set, the carry every call receives and the set of make-up fires (a call with a carry whose output
    differs from the same call with no carry) are the same at OVERRUN_RATE 0, the declared rate and 0.5.
    MAKEUP_FRACTION is 4.0 here so the detection is exact: a fired make-up and the no-carry call share the day's share
    s, and add 4c x s against at most m x p x s (c >= 3, m <= 0.5, p <= 18 on these plans, so 12 > 9), a gap no rounding
    step closes. At 0.5 a make-up of 5 + 2.5 mi and an overrun of 5 x (1 + m) can both round to 7.0 mi."""
    declared = am.OVERRUN_RATE
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    monkeypatch.setattr(am, "MAKEUP_FRACTION", 4.0)
    assert min(x[1] for plan in PLANS for x in plan if x and x[0] in RUN_ACTIVITIES) >= 3.0
    assert max(x[1] for plan in PLANS for x in plan if x and x[0] in RUN_ACTIVITIES) <= 18.0
    assert am.OVERRUN_SIZE[1] <= 0.5
    n_missed = n_makeup = n_moved = 0
    for plan in PLANS:
        for p in runners[:24]:
            got = []
            for rate in (0.0, declared, 0.5):
                monkeypatch.setattr(am, "OVERRUN_RATE", rate)
                calls = _Calls(monkeypatch)
                out, phys = _play(p, plan)
                missed = {k for k, v in out.items() if v[3] in MISSED}
                carries = [(r["w"], r["d"], r["carry"]) for r in calls.rows]
                makeup = {(r["w"], r["d"]) for r in calls.rows if r["carry"] > 0.0 and r["out"] != r["nocarry"]}
                got.append((missed, carries, makeup, out, _state(phys)))
            for g in got[1:]:
                assert g[0] == got[0][0], (p.runner_id, "missed set")
                assert g[1] == got[0][1], (p.runner_id, "carries")
                assert g[2] == got[0][2], (p.runner_id, sorted(g[2] ^ got[0][2]))
                n_moved += g[3] != got[0][3] or g[4] != got[0][4]
            n_missed += len(got[0][0])
            n_makeup += len(got[0][2])
    assert n_missed > 0, "control: no missed session"
    assert n_makeup > 0, "control: no make-up fired"
    assert n_moved > 0, "control: overrun moved no output or state, so on and off are the same run"


# the trait and the constants -----------------------------------------------------------------------------------------
def test_the_tendency_is_in_range_keyed_by_runner_id_and_read_at_call_time(monkeypatch):
    ids = [f"r{i}" for i in range(20_000)]
    o = [am.overrun_tendency(r) for r in ids]
    assert all(0.0 <= x <= 2.0 * am.OVERRUN_RATE for x in o)
    assert o == [am.overrun_tendency(r) for r in ids]
    # The trait's key, with its label written literally, so a trait
    # keyed on another label (e.g. "makeup_tendency", which makes o_i q_i rescaled) fails here.
    assert o == [2.0 * am.OVERRUN_RATE * am._execution_uniform("overrun_tendency", r) for r in ids]
    # and the control: o_i is not q_i rescaled (o_i / (2 OVERRUN_RATE) differs from q_i / (2 MAKEUP_RATE) for some id)
    assert any(abs(x / (2.0 * am.OVERRUN_RATE) - am.makeup_tendency(r) / (2.0 * am.MAKEUP_RATE)) > 1e-9
               for x, r in zip(o, ids))
    assert abs(sum(o) / len(o) - am.OVERRUN_RATE) < 0.005   # Uniform(0, 0.2): the mean's se is about 0.0004
    assert max(o) > 1.9 * am.OVERRUN_RATE and min(o) < 0.1 * am.OVERRUN_RATE   # the range is used, not a point
    monkeypatch.setattr(am, "OVERRUN_RATE", 2.0 * am.OVERRUN_RATE)   # read at call time: a mutated rate is live
    assert [am.overrun_tendency(r) for r in ids[:200]] == [2.0 * x for x in o[:200]]


def test_the_rate_size_and_bound_are_declared_and_swept():
    assert am.OVERRUN_RATE == 0.10 and am.OVERRUN_SIZE == (0.10, 0.50) and am.OVERRUN_MAX_MULTIPLE == 2.0
    assert am.OVERRUN_RATE_SWEEP == (0.0, 0.10) and am.OVERRUN_RATE in am.OVERRUN_RATE_SWEEP
    assert am.OVERRUN_SIZE_SWEEP == ((0.10, 0.50), (1.0, 1.0)) and am.OVERRUN_SIZE in am.OVERRUN_SIZE_SWEEP
