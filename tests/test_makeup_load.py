"""Make-up load.

S2 (adherence_model.simulate_adherence): at a running session that passes S0 and S1, with a carry c > 0 in the same
plan-week, the intended distance is prescribed + MAKEUP_FRACTION x c when _execution_uniform("makeup", runner, week,
day) < q_i = 2 x MAKEUP_RATE x _execution_uniform("makeup_tendency", runner) (makeup_tendency). The carry is
run_day's (SimulatedPhysiology.makeup_carry): a missed running session sets it to its prescribed miles; the next
executed run clears it, fired or not; a new plan-week clears it; a non-running session neither sets nor clears it.

The tests:
(i)    the missed set is identical with make-up on and off;
(ii)   two profiles identical but for type give identical q_i;
(iii)  per runner-week, executed running miles <= prescribed x (1 + ROUND_TOLERANCE) + 0.005 x the week's running
       sessions;
(iv)   at MAKEUP_RATE = 0, the log equals the pinned one: the training logs byte for byte, and run_day's outputs with
       the state rounded, on every platform; run_day's raw digests bit for bit on the reference platform only;
(v)    the carry on a fork() does not touch the original;
(vi)   the carry clears at the next executed run, fired or not, and at a new week;
(vii)  a missed non-running session carries nothing;
(viii) the make-up set is identical under two different plans where the carried prescription is equal.

Two further properties:
(viii-b) the make-up set is identical under two plans with the same running layout and different carried
       distances (whether a make-up fires reads the day's uniform against q_i alone, not the carry's size);
(ix)   an executed run's label is min(actual / prescribed, 1), rounded to 4 places as the code returns it, and its
       status is the 0.85 cut (FULL_COMPLETION_THRESHOLD) on that ratio, made-up runs included (status and label
       are taken against the logged prescription).

And one on the fire key, on the precedent of the skip key's test in tests/test_adherence_model.py:
(x)    at a running session with a carry c > 0, the make-up fires exactly when _execution_uniform("makeup", runner,
       week, day) < makeup_tendency(runner): an executed fire plays as the same call with no carry and the
       prescription raised to prescribed + MAKEUP_FRACTION x c (distance, logged time and RPE), and every other
       session, non-running ones included, plays as the same call with no carry.

(viii) is the per-arm property the rule's EVENTS satisfy: whether a make-up fires reads the runner, the week, the day
and whether a carry exists, and nothing of the plan. The make-up's REACH is not the same per arm: the added miles are
MAKEUP_FRACTION x the arm's own missed prescription, the run they land on is the arm's own next run, and the
constraint layer reads the raised actual the following week. So the property "two plans give the same added load"
fails by construction.

A runner-week may exceed the bound by overrun only. (iii) asserts the bound with OVERRUN_RATE = 0, and at the declared
overrun rate asserts that every week above it holds a running session whose overrun draw is below o_i, a necessary
condition of a fire (f <= 1), with a control that such a week exists. (iv), (viii-b) and (x) test the make-up mechanism
alone and set OVERRUN_RATE = 0: the pinned log in (iv) has no overrun; (viii-b) detects a make-up as a run 0.5 mi
above its no-carry call, which an overrun on that call also is; (x)'s alt, called with no carry, may overrun where the
fired make-up may not. The overrun's own guards are tests/test_overrun_habit.py's, its (vii) the make-up set with
overrun on and off.

Every test is played through run_day, the function every arm executes a day through, and each carries a control it can
bite. No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import platform

import pytest

from src.data_gen.profile_generator import PROFILE_TYPES
from src.simulation import adherence_model as am
from src.simulation import week_context as wc
from src.simulation.runner_physiology import EXECUTED_STATUSES, RUN_ACTIVITIES, SimulatedPhysiology
from tests import leak_harness as LH
from tests import neutral_settings

MISSED = ("disrupted", "skipped")
DAYS = [(w, d) for w in range(1, 21) for d in range(1, 8)]
# A week of a plan, by day: (activity, distance, RPE, duration); None is rest. WEEK_A and WEEK_B are
# tests/test_skip_habit.py's.
WEEK_A = [("easy_run", 5.0, 4, None)] * 2 + [None] + [("easy_run", 5.0, 4, None)] * 3 + [None]
WEEK_B = [("interval", 6.0, 9, None), ("long_run", 16.0, 6, None), ("cross_train", 0.0, 3, 45.0),
          ("tempo_run", 7.0, 7, None), ("long_run", 18.0, 6, None), ("strength_train", 0.0, 5, 30.0), None]
# WEEK_C: a long run before short ones, so a carried long run lands on a short run.
WEEK_C = [("long_run", 18.0, 6, None), ("easy_run", 3.0, 4, None), ("easy_run", 4.0, 4, None),
          ("cross_train", 0.0, 3, 40.0), ("long_run", 14.0, 6, None), ("recovery_run", 3.0, 3, None),
          ("easy_run", 5.0, 4, None)]
# WEEK_C2: WEEK_C's layout and distances (so every carry is equal), every type, RPE and non-running type changed.
WEEK_C2 = [("tempo_run", 18.0, 8, None), ("interval", 3.0, 9, None), ("tempo_run", 4.0, 7, None),
           ("strength_train", 0.0, 6, 25.0), ("easy_run", 14.0, 3, None), ("interval", 3.0, 9, None),
           ("long_run", 5.0, 5, None)]
# WEEK_C3: WEEK_C's layout, types, RPEs and non-running session, every running distance changed,
# so every carry differs from WEEK_C's at the same day.
WEEK_C3 = [("long_run", 9.0, 6, None), ("easy_run", 6.0, 4, None), ("easy_run", 2.5, 4, None),
           ("cross_train", 0.0, 3, 40.0), ("long_run", 20.0, 6, None), ("recovery_run", 2.5, 3, None),
           ("easy_run", 8.0, 4, None)]

# Guard (iv)'s pins. The run_day raw digests hash the unrounded state floats, whose last bits differ by platform, so
# they are asserted bit for bit on the reference platform only (PIN_REFERENCE). Every platform asserts the gen_logs
# pins and PIN_ROUNDED: the same outputs, and the state with every float rounded to STATE_SIG significant digits.
PIN = {
    "gen_logs turnover": "743fe6b914c9dca44412a59fb690a3eda7afdee15cef317abc72520a98260a3e",
    "gen_logs monotone": "68bec5542952038eab855e52559379c2741e19fab6b2968d53fd520291177233",
    "run_day WEEK_A rounded": "8faf3f24265af2c68713af52ba25c1fd0fed1a0fe0b026dd53233177ff3ab76e",
    "run_day WEEK_B rounded": "5cef3e3797a707b02ce32a150beae4692acc8119d910f9624772204063b9c4dc",
}
PIN_REFERENCE = {
    "run_day WEEK_A": "c0a746b88aac2a5bb8f6e32ead2d89a8a56927bb07c9e03bef3f41559952e035",
    "run_day WEEK_B": "4a92e1d6dd0ac9329e722eaf1cc1a36bf056457a0ba36d434db8febdcb80e531",
}
STATE_SIG = 10
# The platform the raw pins were taken on: platform.system(), .machine(), and the
# Python major.minor, as tests/test_fatigue_amplitude.py's REFERENCE_PLATFORM.
REFERENCE_PLATFORM = ("Windows", "AMD64", "3.11")


def _on_reference_platform() -> bool:
    here = (platform.system(), platform.machine(), ".".join(platform.python_version_tuple()[:2]))
    return here == REFERENCE_PLATFORM


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:48]


_ORIG = am.simulate_adherence   # the function under test, taken once at import


class _Calls:
    """Every simulate_adherence call run_day makes, with its carry, its output, and (for a running call with a
    carry) the same pure call with no carry, so a fired make-up is seen in the output, not re-derived. Each instance
    wraps the module's own function, never a previous wrapper."""

    def __init__(self, monkeypatch):
        self.rows = []
        orig, sig = _ORIG, inspect.signature(_ORIG)

        def wrap(*a, **k):
            b = sig.bind(*a, **k).arguments
            carry = b.get("makeup_carry_mi", 0.0)
            out = orig(*a, **k)
            base = orig(*a, **{**k, "makeup_carry_mi": 0.0}) if carry > 0.0 else out
            self.rows.append((b["profile"].runner_id, b["week_number"], b["day_number"], b["activity_type"],
                              b["prescribed_distance_mi"], carry, out, base))
            return out

        monkeypatch.setattr(am, "simulate_adherence", wrap)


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
def test_i_the_missed_set_is_identical_with_make_up_on_and_off(runners, monkeypatch):
    n_moved = n_missed = 0
    for plan in (WEEK_A, WEEK_B, WEEK_C):
        for p in runners[:24]:
            monkeypatch.setattr(am, "MAKEUP_RATE", 0.0)
            off, s_off = _play(p, plan)
            missed_off = {k for k, v in off.items() if v[3] in MISSED}
            for rate in (0.25, 0.5):
                monkeypatch.setattr(am, "MAKEUP_RATE", rate)
                on, s_on = _play(p, plan)
                assert {k for k, v in on.items() if v[3] in MISSED} == missed_off, (p.runner_id, rate)
                n_moved += on != off or _state(s_on) != _state(s_off)
            n_missed += len(missed_off)
    assert n_missed > 0, "control: no missed session, so the check would not bite"
    assert n_moved > 0, "control: make-up moved no output or state, so on and off are the same run"


# (ii) --------------------------------------------------------------------------------------------------------------
def test_ii_two_profiles_identical_but_for_type_give_identical_q_and_sessions(runners, monkeypatch):
    assert list(inspect.signature(am.makeup_tendency).parameters) == ["runner_id"]
    assert set(PROFILE_TYPES) >= {p.profile_type for p in runners}
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    n_fired = 0
    for p in runners[:12]:
        first = None
        for t in PROFILE_TYPES:
            q = dataclasses.replace(p, profile_type=t)
            calls = _Calls(monkeypatch)
            out, phys = _play(q, WEEK_C)
            got = (am.makeup_tendency(q.runner_id), out, _state(phys))
            if first is None:
                first = got
                n_fired += sum(1 for r in calls.rows if r[6] != r[7])
            assert got == first, (p.runner_id, t)
    assert n_fired > 0, "control: no make-up fired, so the type could not have reached one"


# (iii) -------------------------------------------------------------------------------------------------------------
def test_iii_per_runner_week_executed_running_miles_within_prescribed(runners, monkeypatch):
    n_over_session = 0
    # The week may exceed the bound by overrun only. The bound is asserted at OVERRUN_RATE = 0; at the declared rate
    # every week above it holds a running session whose overrun draw is below o_i (a fire needs draw < o_i x f, and
    # f <= 1), and one such week must exist.
    n_over_week = 0
    cells = [(o, r) for o in (0.0, am.OVERRUN_RATE) for r in (am.MAKEUP_RATE, 0.5)]
    for overrun_rate, rate in cells:
        monkeypatch.setattr(am, "OVERRUN_RATE", overrun_rate)
        monkeypatch.setattr(am, "MAKEUP_RATE", rate)
        for plan in (WEEK_A, WEEK_B, WEEK_C):
            for p in runners:
                out, _ = _play(p, plan)
                for w in range(1, 21):
                    pres = ex = 0.0
                    n_run = 0
                    run_days = []
                    for d in range(1, 8):
                        day = plan[d - 1]
                        if day is None or day[0] not in RUN_ACTIVITIES:
                            continue
                        pres += day[1]
                        ex += out[(w, d)][0]
                        n_run += 1
                        run_days.append(d)
                        n_over_session += out[(w, d)][0] > day[1] * (1.0 + am.ROUND_TOLERANCE)
                    # the traced bound, with round(distance, 2)'s at most 0.005 mi per session, as
                    # tests/test_execution_draws.py allows.
                    bound = pres * (1.0 + am.ROUND_TOLERANCE) + 0.005 * n_run
                    if overrun_rate == 0.0:
                        assert ex <= bound, (p.runner_id, rate, w, ex, pres)
                    elif ex > bound:
                        n_over_week += 1
                        assert any(am._execution_uniform("overrun", p.runner_id, w, d) < am.overrun_tendency(p.runner_id)
                                   for d in run_days), (p.runner_id, rate, w, ex, pres)
    assert n_over_session > 0, "control: no run exceeded its own prescription by more than rounding"
    assert n_over_week > 0, "control: no week above the bound at the declared overrun rate"


# (iv) --------------------------------------------------------------------------------------------------------------
def _digests(cohort, tmp_path):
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


def test_iv_at_rate_zero_the_log_equals_todays(test_cohort, tmp_path, monkeypatch):
    # The pins are a log with no overrun, so other behaviors are set to their neutral values
    # (tests/neutral_settings.py; the key theorem, tests/test_badweek_taper_and_rate.py (b5)).
    neutral_settings.neutralize(monkeypatch)
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.0)
    zero = _digests(test_cohort, tmp_path / "zero")
    assert {k: zero[k] for k in PIN} == PIN
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.25)
    live = _digests(test_cohort, tmp_path / "live")
    assert all(live[k] != PIN[k] for k in PIN), ("control: the declared rate leaves a pinned log unchanged", live)


@pytest.mark.skipif(not _on_reference_platform(),
                    reason=f"bit-identity of the raw run_day digests is asserted only on the reference platform "
                           f"{REFERENCE_PLATFORM}; the rounded form runs everywhere")
def test_iv_on_the_reference_platform_the_raw_run_day_digests_are_bit_identical(test_cohort, tmp_path, monkeypatch):
    # The pins are a log with no overrun, so other behaviors are set to their neutral values
    # (tests/neutral_settings.py; the key theorem, tests/test_badweek_taper_and_rate.py (b5)).
    neutral_settings.neutralize(monkeypatch)
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.0)
    zero = _digests(test_cohort, tmp_path / "zero")
    assert {k: zero[k] for k in PIN_REFERENCE} == PIN_REFERENCE
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.25)
    live = _digests(test_cohort, tmp_path / "live")
    assert all(live[k] != PIN_REFERENCE[k] for k in PIN_REFERENCE), ("control: the declared rate leaves a pin", live)


# (v) ---------------------------------------------------------------------------------------------------------------
def test_v_the_carry_on_a_fork_does_not_touch_the_original(runners, monkeypatch):
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    n_checked = n_fired = 0
    for p in runners:
        for w in range(1, 21):
            phys = SimulatedPhysiology.for_profile(p)
            _play_until(phys, p, WEEK_A, w)
            day = None
            for d in range(1, 8):                                        # week w, up to its first missed run
                if WEEK_A[d - 1] is not None and _run(phys, p, WEEK_A, w, d)[3] in MISSED:
                    day = d
                    break
            if day is None or phys.makeup_carry is None:
                continue
            nxt = next((d for d in range(day + 1, 8) if WEEK_A[d - 1] is not None), None)
            if nxt is None:
                continue
            before = (phys.makeup_carry, _state(phys))
            replay, fork = phys.fork(), phys.fork()
            fork.makeup_carry = (w, 99.0)                                   # set on the fork only
            assert phys.makeup_carry == before[0], (p.runner_id, w)
            fork.makeup_carry = before[0]
            f_out = _run(fork, p, WEEK_A, w, nxt)                           # the fork plays the next run
            assert (phys.makeup_carry, _state(phys)) == before, (p.runner_id, w)
            o_out = _run(phys, p, WEEK_A, w, nxt)                           # then the original plays it
            assert o_out == _run(replay, p, WEEK_A, w, nxt) == f_out, (p.runner_id, w)
            n_checked += 1
            n_fired += o_out[0] > WEEK_A[nxt - 1][1] * (1.0 + am.ROUND_TOLERANCE)   # a make-up, visibly
            if n_checked >= 40 and n_fired:
                break
        if n_checked >= 40 and n_fired:
            break
    assert n_checked > 0, "control: no missed run followed by a run in the same week"
    assert n_fired > 0, "control: no checked run made up, so a shared carry would not show"


def _run(phys, p, plan, w, d):
    act, dist, rpe, dur = plan[d - 1]
    return am.run_day(phys, p, act, dist, rpe, w, d, None, prescribed_duration_min=dur)


def _play_until(phys, p, plan, week):
    for w in range(1, week):
        for d in range(1, 8):
            if plan[d - 1] is not None:
                _run(phys, p, plan, w, d)


# (vi) and (vii) ----------------------------------------------------------------------------------------------------
def _expected_carries(rows, plan):
    """The carry each call should receive, from the statuses alone: the LAST missed running session's prescribed
    miles since the last executed run, in the same plan-week; a non-running session neither sets nor clears it."""
    exp, carry = [], None
    for rid, w, d, act, dist, got, out, _ in rows:
        if carry is not None and carry[0] != w:
            carry = None
        exp.append(carry[1] if carry is not None else 0.0)
        if act in RUN_ACTIVITIES:
            if out[3] in EXECUTED_STATUSES:
                carry = None
            elif out[3] in MISSED:
                carry = (w, dist)
    return exp


def test_vi_the_carry_clears_at_the_next_executed_run_fired_or_not_and_at_a_new_week(runners, monkeypatch):
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    seen = {"fired then cleared": 0, "not fired then cleared": 0, "cleared at a new week": 0, "last of two": 0}
    for plan in (WEEK_A, WEEK_B, WEEK_C):
        for p in runners:
            calls = _Calls(monkeypatch)
            _play(p, plan)
            rows = calls.rows
            assert [r[5] for r in rows] == _expected_carries(rows, plan), p.runner_id
            for i, r in enumerate(rows):
                if r[5] > 0.0 and r[3] in RUN_ACTIVITIES and r[6][3] in EXECUTED_STATUSES:
                    nxt = next((x for x in rows[i + 1:] if x[3] in RUN_ACTIVITIES), None)
                    if nxt is not None and nxt[1] == r[1]:
                        seen["fired then cleared" if r[6] != r[7] else "not fired then cleared"] += nxt[5] == 0.0
                if i and rows[i - 1][1] != r[1] and r[5] == 0.0:
                    prev = [x for x in rows[:i] if x[1] == rows[i - 1][1] and x[3] in RUN_ACTIVITIES]
                    seen["cleared at a new week"] += bool(prev) and prev[-1][6][3] in MISSED
                if (i >= 2 and r[5] > 0.0 and rows[i - 1][3] in RUN_ACTIVITIES and rows[i - 2][3] in RUN_ACTIVITIES
                        and rows[i - 1][6][3] in MISSED and rows[i - 2][6][3] in MISSED
                        and rows[i - 1][1] == rows[i - 2][1] == r[1] and rows[i - 1][4] != rows[i - 2][4]):
                    seen["last of two"] += r[5] == rows[i - 1][4]
    assert all(v > 0 for v in seen.values()), ("control: a case of the rule was never reached", seen)


def test_vii_a_missed_non_running_session_carries_nothing(runners, monkeypatch):
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    n_missed_nr = n_with_carry = 0
    for plan in (WEEK_B, WEEK_C):
        for p in runners:
            phys = SimulatedPhysiology.for_profile(p)
            for w, d in DAYS:
                day = plan[d - 1]
                if day is None:
                    continue
                before = phys.makeup_carry if phys.makeup_carry is None or phys.makeup_carry[0] == w else None
                out = _run(phys, p, plan, w, d)
                if day[0] not in RUN_ACTIVITIES:
                    assert phys.makeup_carry == before, (p.runner_id, w, d, out[3])
                    n_missed_nr += out[3] in MISSED
                    n_with_carry += before is not None
    assert n_missed_nr > 0, "control: no missed non-running session"
    assert n_with_carry > 0, "control: no non-running session met a carry, so a clearing would not show"


# (viii) ------------------------------------------------------------------------------------------------------------
def test_viii_the_make_up_set_is_identical_under_two_plans_with_equal_carried_prescription(runners, monkeypatch):
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    monkeypatch.setattr(am, "MAKEUP_FRACTION", 2.0)   # a fired make-up adds 2c: never inside the rounding window
    n_set = n_differ = 0
    for p in runners:
        sets, outs = [], []
        for plan in (WEEK_C, WEEK_C2):
            calls = _Calls(monkeypatch)
            out, _ = _play(p, plan)
            sets.append({(r[1], r[2]) for r in calls.rows if r[5] > 0.0 and r[6][0] > r[7][0] + 0.5})
            outs.append(out)
        assert sets[0] == sets[1], (p.runner_id, sorted(sets[0] ^ sets[1]))
        n_set += len(sets[0])
        n_differ += outs[0] != outs[1]
    assert n_set > 0, "control: no make-up fired, so the plan could not have reached one"
    assert n_differ > 0, "control: the two plans play identically"


# (viii-b) and (ix) -------------------------------------------------------------------------------------------------
def test_viii_b_the_make_up_set_is_identical_when_only_the_carried_distances_differ(runners, monkeypatch):
    """Whether a make-up fires reads the day's uniform against q_i alone, so the carry's size cannot reach it.
    WEEK_C and WEEK_C3 share the running layout (days, types, RPEs and the non-running session) and differ in every
    running distance, so every carry differs."""
    # An overrun on the no-carry call is also 0.5 mi above it, so
    # the make-up set is read with the overrun off.
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    monkeypatch.setattr(am, "MAKEUP_FRACTION", 2.0)   # a fired make-up adds 2c >= 5 x share: never inside the window
    assert [None if x is None else (x[0], x[2], x[3]) for x in WEEK_C] == \
        [None if x is None else (x[0], x[2], x[3]) for x in WEEK_C3]
    n_set = n_carry_differs = 0
    for p in runners:
        sets, carries = [], []
        for plan in (WEEK_C, WEEK_C3):
            calls = _Calls(monkeypatch)
            _play(p, plan)
            sets.append({(r[1], r[2]) for r in calls.rows if r[5] > 0.0 and r[6][0] > r[7][0] + 0.5})
            carries.append({(r[1], r[2]): r[5] for r in calls.rows})
        assert sets[0] == sets[1], (p.runner_id, sorted(sets[0] ^ sets[1]))
        n_set += len(sets[0])
        n_carry_differs += sum(1 for k, c in carries[0].items() if c > 0.0 and carries[1].get(k) not in (None, c))
    assert n_set > 0, "control: no make-up fired, so the carry's size could not have reached one"
    assert n_carry_differs > 0, "control: the carried distances never differ between the two plans"


def test_ix_an_executed_runs_label_and_status_read_the_logged_prescription(runners, monkeypatch):
    """A fired make-up's label is min(actual / prescribed, 1) and its status is the 0.85 cut on that ratio. The
    code returns the label rounded to 4 places (adherence_model.simulate_adherence's S3), so the test does. Asserted on
    every executed run, and counted on those that visibly made up (distance above the no-carry call's)."""
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    assert am.FULL_COMPLETION_THRESHOLD == 0.85
    n_fired = n_fired_partial = n_fired_capped = 0
    for plan in (WEEK_A, WEEK_B, WEEK_C):
        for p in runners:
            calls = _Calls(monkeypatch)
            _play(p, plan)
            for rid, w, d, act, pres, carry, out, base in calls.rows:
                if act not in RUN_ACTIVITIES or out[3] not in EXECUTED_STATUSES:
                    continue
                ratio = out[0] / pres
                assert out[4] == round(min(ratio, 1.0), 4), (rid, w, d, out, pres)
                assert out[3] == ("full" if ratio >= am.FULL_COMPLETION_THRESHOLD else "partial"), (rid, w, d, out)
                if carry > 0.0 and out[0] > base[0]:
                    n_fired += 1
                    n_fired_partial += out[3] == "partial"
                    n_fired_capped += ratio > 1.0
    assert n_fired > 0, "control: no executed run visibly made up"
    assert n_fired_capped > 0, "control: no made-up run above its prescription, so the cap at 1 is never read"
    assert n_fired_partial > 0, "control: no made-up run below the cut, so the cut is never read on one"


# (x) ---------------------------------------------------------------------------------------------------------------
def test_x_a_make_up_fires_exactly_when_the_days_draw_is_below_q(runners, monkeypatch):
    """The fire key. For every call run_day makes with a carry c > 0, two more pure calls are made, every bound
    argument passed by name: base, the carry set to 0; alt, the carry set to 0 and the prescription raised to
    prescribed + MAKEUP_FRACTION x c. A non-running session plays as base; an executed running session whose day's
    draw is below q_i plays as alt in distance, logged time and RPE; every other session plays as base. The key is
    re-derived here from (runner, week, day), as tests/test_adherence_model.py re-derives the skip's."""
    # alt has no carry, so it may overrun where the fired make-up
    # may not; the fire key is read with the overrun off.
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    sig = inspect.signature(_ORIG)
    rows = []

    def wrap(*a, **k):
        b = sig.bind(*a, **k).arguments
        carry = b.get("makeup_carry_mi", 0.0)
        out = _ORIG(*a, **k)
        if carry > 0.0:
            base = _ORIG(**{**b, "makeup_carry_mi": 0.0})
            alt = _ORIG(**{**b, "makeup_carry_mi": 0.0,
                           "prescribed_distance_mi": b["prescribed_distance_mi"] + am.MAKEUP_FRACTION * carry})
            rows.append((b["profile"].runner_id, b["week_number"], b["day_number"], b["activity_type"], out, base, alt))
        return out

    monkeypatch.setattr(am, "simulate_adherence", wrap)
    n_fire = n_visible = n_nofire = 0
    for plan in (WEEK_A, WEEK_B, WEEK_C):
        for p in runners:
            rows.clear()
            _play(p, plan)
            for rid, w, d, act, out, base, alt in rows:
                if act not in RUN_ACTIVITIES:
                    assert out == base, (rid, w, d, act, out, base)    # a non-running session: the carry reaches nothing
                    continue
                fires = am._execution_uniform("makeup", rid, w, d) < am.makeup_tendency(rid)
                if fires and out[3] in EXECUTED_STATUSES:
                    assert out[:3] == alt[:3], (rid, w, d, out, alt)   # distance, time, RPE of prescribed + F x c
                    n_fire += 1
                    n_visible += out[0] > base[0]
                else:
                    assert out == base, (rid, w, d, out, base)         # no fire: the carry reaches nothing
                    n_nofire += out[3] in EXECUTED_STATUSES
    assert n_fire > 0, "control: no executed make-up by the rule"
    assert n_visible > 0, "control: no executed make-up with visibly higher distance than the no-carry call"
    assert n_nofire > 0, "control: no executed run with a carry where the rule does not fire"


# the trait and the constants -----------------------------------------------------------------------------------------
def test_the_tendency_is_in_range_keyed_by_runner_id_and_read_at_call_time(monkeypatch):
    ids = [f"r{i}" for i in range(20_000)]
    q = [am.makeup_tendency(r) for r in ids]
    assert all(0.0 <= x <= 2.0 * am.MAKEUP_RATE for x in q)
    assert q == [am.makeup_tendency(r) for r in ids]
    assert abs(sum(q) / len(q) - am.MAKEUP_RATE) < 0.01   # Uniform(0, 0.5): the mean's se is about 0.001
    assert max(q) > 1.9 * am.MAKEUP_RATE and min(q) < 0.1 * am.MAKEUP_RATE   # the range is used, not a point
    monkeypatch.setattr(am, "MAKEUP_RATE", 2.0 * am.MAKEUP_RATE)   # read at call time: a mutated rate is live
    assert [am.makeup_tendency(r) for r in ids[:200]] == [2.0 * x for x in q[:200]]


def test_the_rate_and_fraction_are_declared_and_the_rate_swept():
    assert am.MAKEUP_RATE == 0.25 and am.MAKEUP_FRACTION == 0.5
    assert am.MAKEUP_RATE_SWEEP == (0.0, 0.25, 0.5) and am.MAKEUP_RATE in am.MAKEUP_RATE_SWEEP


def test_a_lost_week_sets_no_carry_a_run_of_that_week_can_read(runners, monkeypatch):
    """Wholly lost weeks are never made up. A lost week's multiplier is week_context's, a function of the
    runner and the week alone, so every session of the week is disrupted at S0, and the carry it sets is cleared
    before any run of a later week reads it. By property: every call in a lost week is disrupted and its output is the
    no-carry output (a later day of the week does receive the carry its earlier days set), and the first call of the
    week after receives no carry."""
    monkeypatch.setattr(am, "MAKEUP_RATE", 0.5)
    n_lost = 0
    for p in runners:
        lost = {w for w in range(1, 21) if wc.week_context(p.runner_id, w).executed_load_multiplier <= 0.0}
        calls = _Calls(monkeypatch)
        _play(p, WEEK_C)
        first = {}
        for rid, w, d, act, dist, carry, out, base in calls.rows:
            first.setdefault(w, carry)
            if w in lost:
                assert out[3] == "disrupted" and out == base, (rid, w, d)   # a carry in the week reaches nothing
        for w in lost:
            if w + 1 in first:
                assert first[w + 1] == 0.0, (p.runner_id, w + 1, first[w + 1])   # nor the week after
        n_lost += len(lost)
    assert n_lost > 0, "control: no lost week in the sample"
