"""The bad-week miss rate in the taper and per runner.

A taper factor (adherence_model.TAPER_BADWEEK_FACTOR, 0.5, swept 0 / 0.5 / 1.0) on M2's day misses in the fixed
schedule's taper weeks (18 to 20); lost weeks and the skip unchanged. q_i = (1 - m) x 2u_i, u_i keyed by runner id
alone on EXECUTION_STREAM (adherence_model.bad_week_propensity). Both at S0, through
adherence_model.badweek_threshold.

  (b2a) the factor is declared and swept, and acts in the fixed schedule's taper weeks only;
  (b2b) "the set of missed sessions for a runner-week-day is the same in
        every arm", across plans and readings, and end to end through run_day, where the plan reaches the state;
  (b3)  the rate is per runner, keyed by runner id alone, in [0, 2] with mean 1, with no link to profile type;
  (b4)  the miss probability is min(1, (1 - m) x s);
  (b5)  the key theorem: at factor 1.0 and a constant rate (s = 1) the threshold is m bit for bit, and the logs equal
        the pinned ones apart from the trailing-window fix: with the earlier window, the production generator reproduces
        the pinned digests, in both worlds. The digests are of the logs with every float at 10 significant digits
        (platform-independent).

No arm is trained or run and
no outcome is read.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import tempfile

import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.profile_generator import PROFILE_TYPES
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation import week_context as wc
from src.simulation.runner_physiology import RUN_ACTIVITIES, PhysiologyReading, SimulatedPhysiology
from tests import conftest as CF
from tests import leak_harness as LH
from tests import neutral_settings

NEUTRAL = PhysiologyReading.neutral()
TIRED = dataclasses.replace(NEUTRAL, fatigue_term=0.9, fatigue_sensitivity=1.5)
DAYS = [(w, d) for w in range(1, 21) for d in range(1, 8)]
TAPER = {w for w in range(1, 21) if MARATHON_PHASE_SCHEDULE[w] == "taper"}
PLANS = [("easy_run", 5.0, 4, None), ("interval", 6.0, 9, None), ("cross_train", 0.0, 3, 45.0),
         ("long_run", 16.0, 6, None), ("strength_train", 0.0, 5, 30.0)]
WEEK_A = [("easy_run", 5.0, 4, None)] * 2 + [None] + [("easy_run", 5.0, 4, None)] * 3 + [None]
WEEK_B = [("interval", 6.0, 9, None), ("long_run", 16.0, 6, None), ("cross_train", 0.0, 3, 45.0),
          ("tempo_run", 7.0, 7, None), ("long_run", 18.0, 6, None), ("strength_train", 0.0, 5, 30.0), None]

# The pins: the logs of the production generator on runners 7,980,000..7,980,003, seed 42, C at its default.
PIN_IDX = list(range(7_980_000, 7_980_004))
PIN_TODAY = {"turnover": "2f503fa8e7214383d81c6ae56eea928343f39cd1bf42dcd5805eb934c82b2083",
             "monotone": "071f8e656357fb62f03a70de2f6fd39117714a71bc0826f32b960d4bd3b234d9"}
SIG = 10


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:48]


def _sa(p, act, dist, rpe, dur, w, d, reading=NEUTRAL):
    m = wc.week_context(p.runner_id, w).executed_load_multiplier
    return am.simulate_adherence(p, act, dist if act in RUN_ACTIVITIES else 0.0, rpe, w, d,
                                 executed_load_multiplier=m, physiology=reading, prescribed_duration_min=dur)


def _played(p, week_plan):
    phys = SimulatedPhysiology.for_profile(p)
    out = {}
    for w, d in DAYS:
        day = week_plan[d - 1]
        if day is None:
            continue
        act, dist, rpe, dur = day
        out[(w, d)] = am.run_day(phys, p, act, dist, rpe, w, d, None, prescribed_duration_min=dur)
    return out, LH.digest(phys.state(21, 1))


def _disrupted(runners, act="interval", dist=6.0, rpe=9, dur=None, reading=NEUTRAL):
    return {(p.runner_id, w, d) for p in runners for w, d in DAYS
            if _sa(p, act, dist, rpe, dur, w, d, reading)[3] == "disrupted"}


# (b2a) ------------------------------------------------------------------------------------------------------------
def test_the_factor_is_declared_and_swept():
    assert am.TAPER_BADWEEK_FACTOR == 0.5
    assert am.TAPER_BADWEEK_FACTOR_SWEEP == (0.0, 0.5, 1.0) and am.TAPER_BADWEEK_FACTOR in am.TAPER_BADWEEK_FACTOR_SWEEP
    assert TAPER == {18, 19, 20}


def test_the_factor_acts_in_the_fixed_schedules_taper_weeks_only(monkeypatch):
    ids = [f"r{i}" for i in range(300)]
    for factor in am.TAPER_BADWEEK_FACTOR_SWEEP:
        monkeypatch.setattr(am, "TAPER_BADWEEK_FACTOR", factor)
        for r in ids:
            s_runner = am.bad_week_propensity(r)
            for w in range(1, 21):
                s = s_runner * (factor if w in TAPER else 1.0)
                for m in (0.2, 0.7, 0.95):
                    assert am.badweek_threshold(m, r, w) == max(0.0, m + (1.0 - m) * (1.0 - s)), (factor, r, w, m)


def test_lost_weeks_and_the_skip_are_unchanged_in_the_taper(runners, monkeypatch):
    for factor in (0.0, 1.0):
        monkeypatch.setattr(am, "TAPER_BADWEEK_FACTOR", factor)
        for p in runners:
            for w in TAPER:
                lost = wc.week_context(p.runner_id, w).executed_load_multiplier <= 0.0
                for d in range(1, 8):
                    out = _sa(p, "easy_run", 5.0, 4, None, w, d)
                    if lost:
                        assert out[3] == "disrupted"
                    elif factor == 0.0:
                        # no M2 miss in the taper: what is missed is the skip, exactly as S1 rules it
                        assert (out[3] == "skipped") == (am._execution_uniform("skip", p.runner_id, w, d)
                                                         < am.skip_propensity(p.runner_id)), (p.runner_id, w, d)
                        assert out[3] != "disrupted"


def test_the_taper_misses_fewer_sessions_and_the_other_weeks_do_not_move(runners, monkeypatch):
    sets = {}
    for factor in am.TAPER_BADWEEK_FACTOR_SWEEP:
        monkeypatch.setattr(am, "TAPER_BADWEEK_FACTOR", factor)
        sets[factor] = _disrupted(runners)
    other = {f: {k for k in s if k[1] not in TAPER} for f, s in sets.items()}
    taper = {f: {k for k in s if k[1] in TAPER} for f, s in sets.items()}
    assert other[0.0] == other[0.5] == other[1.0]
    assert taper[0.0] < taper[0.5] < taper[1.0], [len(taper[f]) for f in (0.0, 0.5, 1.0)]


# (b2b) ------------------------------------------------------------------------------------------------------------
def test_the_missed_set_does_not_depend_on_the_plan_or_the_reading(runners):
    sets = [_disrupted(runners, act, dist, rpe, dur, reading)
            for act, dist, rpe, dur in PLANS for reading in (NEUTRAL, TIRED)]
    assert {k for k in sets[0] if k[1] in TAPER}, "control: no taper miss in the sample, so the check would not bite"
    assert all(s == sets[0] for s in sets), [len(s) for s in sets]


def test_end_to_end_two_plans_through_run_day_miss_the_same_sessions(runners):
    n_state = n_miss = n_taper = 0
    for p in runners:
        (a, sa), (b, sb) = _played(p, WEEK_A), _played(p, WEEK_B)
        n_state += sa != sb
        both = a.keys() & b.keys()
        ka = {k for k in both if a[k][3] == "disrupted"}
        kb = {k for k in both if b[k][3] == "disrupted"}
        assert ka == kb, (p.runner_id, sorted(ka ^ kb))
        n_miss += len(ka)
        n_taper += sum(1 for k in ka if k[0] in TAPER)
    assert n_state == len(runners), ("control: the two plans leave the same state", n_state)
    assert n_miss > 0 and n_taper > 0, ("control: no miss on a day both plans run", n_miss, n_taper)


# (b3) -------------------------------------------------------------------------------------------------------------
def test_the_rate_is_per_runner_keyed_by_runner_id_alone():
    assert list(inspect.signature(am.bad_week_propensity).parameters) == ["runner_id"]
    ids = [f"r{i}" for i in range(20_000)]
    s = [am.bad_week_propensity(r) for r in ids]
    assert s == [am.bad_week_propensity(r) for r in ids]
    assert all(0.0 <= x <= 2.0 for x in s)
    assert abs(sum(s) / len(s) - 1.0) < 0.02          # Uniform(0, 2): the mean's se is about 0.008
    assert max(s) > 1.99 and min(s) < 0.01             # from nearly none to twice the average
    assert s == [2.0 * am._execution_uniform("bad_week_propensity", r) for r in ids]


def test_no_link_to_profile_type(runners):
    assert set(PROFILE_TYPES) >= {p.profile_type for p in runners}
    first = None
    for t in PROFILE_TYPES:
        got = _disrupted([dataclasses.replace(p, profile_type=t) for p in runners])
        if first is None:
            first = got
            assert first, "control: no miss in the sample"
        assert got == first, t


# (b4) -------------------------------------------------------------------------------------------------------------
def test_the_miss_probability_is_min_1_of_1_minus_m_times_s(monkeypatch):
    ids = [f"q{i}" for i in range(400)]
    for r in ids:
        for w in (3, 19):
            s = am.bad_week_propensity(r) * (am.TAPER_BADWEEK_FACTOR if w in TAPER else 1.0)
            for m in (0.05, 0.3, 0.5, 0.844, 0.99, 1.0):
                assert 1.0 - am.badweek_threshold(m, r, w) == pytest.approx(min(1.0, (1.0 - m) * s), abs=1e-12)


# (b5) -------------------------------------------------------------------------------------------------------------
def test_the_key_theorem_the_threshold_is_m_bit_for_bit_at_s_1(monkeypatch):
    monkeypatch.setattr(am, "TAPER_BADWEEK_FACTOR", 1.0)
    monkeypatch.setattr(am, "bad_week_propensity", lambda runner_id: 1.0)
    for m in (1e-9, 0.1, 0.3, 0.5, 0.6180339887, 0.844, 0.9999999, 1.0):
        for w in range(1, 21):
            assert am.badweek_threshold(m, "any", w) == m, (m, w)    # exact equality, not approx


def _rounded_digest(logs):
    def rnd(v):
        return float(f"{v:.{SIG - 1}e}") if isinstance(v, float) else v
    return hashlib.sha256(repr(sorted((rid, [sorted((k, rnd(v)) for k, v in vars(e).items() if k != "log_id")
                                             for e in es]) for rid, es in logs.items())).encode()).hexdigest()


@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_the_logs_equal_todays_apart_from_the_first_fix(world, monkeypatch):
    for lo, hi in CF._RESERVED + ((CF.TEST_COHORT_START, CF.TEST_COHORT_START + CF.TEST_COHORT_SIZE), LH.CONFIRMATORY):
        assert not any(lo <= i < hi for i in PIN_IDX), (lo, hi)
    P = LH.build_profiles(PIN_IDX)

    def digest():
        with tempfile.TemporaryDirectory() as d:
            return _rounded_digest(LH.gen_logs(P, d, world=world))

    built = digest()
    with pytest.MonkeyPatch.context() as mp:
        neutral_settings.neutralize(mp, s1=False)
        s1_only = digest()
    neutral_settings.neutralize(monkeypatch)
    assert digest() == PIN_TODAY[world]               # the theorem: nothing else differs from the pins
    assert s1_only != PIN_TODAY[world], "control: the trailing-window fix moves the logs, so the pin can fail"
    assert built not in (s1_only, PIN_TODAY[world]), "control: the built settings move the logs"
