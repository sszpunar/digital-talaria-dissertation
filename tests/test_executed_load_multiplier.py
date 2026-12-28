"""
The week-context quantity is named for what it is, an
exogenous multiplier on executed load, and a session's adherence label is set
from what was executed -- final_score x executed_load_multiplier -- while the
reported RPE's base step stays keyed on final_score.

The sessions are found, not hand-built: the first test-cohort runner-day whose
returned score is on the wanted side of the threshold at multiplier 1.0.
"""
import math

import pytest

from src.simulation import adherence_model as am
from src.simulation import week_context as wc
from src.simulation.runner_physiology import EXECUTED_STATUSES, PhysiologyReading, SimulatedPhysiology

NEUTRAL = PhysiologyReading.neutral()
TARGET = 5          # an RPE target with headroom, so neither step is capped at 10


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:20]


def _call(p, week, day, m):
    return am.simulate_adherence(p, "easy_run", 5.0, TARGET, week, day,
                                 executed_load_multiplier=m, physiology=NEUTRAL)


def _find(runners, below):
    for p in runners:
        for week in range(1, 21):
            for day in range(1, 8):
                out = _call(p, week, day, 1.0)
                if out[3] in EXECUTED_STATUSES and (out[4] < am.FULL_COMPLETION_THRESHOLD) == below:
                    return p, week, day, out
    raise AssertionError("no such session in the first 20 runners")


def _rpe(base, duration, p):
    # drift is read against the type's typical length
    return max(1, min(10, int(math.floor(base + am.rpe_drift("easy_run", duration) + 0.5))))


# The multiplier is the probability that a session happens, and a session that happens is never scaled by it, so
# no multiplier over-executes a session.
def test_over_executed_session_is_full_and_keeps_the_partial_response_rpe(runners):
    p, week, day, at1 = _find(runners, below=True)
    assert at1[3] == "partial"
    for m in (1.2 / at1[4], 2.0):        # any multiplier at or above 1.0: the session happens, unscaled
        assert _call(p, week, day, m) == at1


def test_under_executed_session_is_partial_and_keeps_the_full_response_rpe(runners):
    seen = set()
    for p in runners:
        for week in range(1, 21):
            for day in range(1, 8):
                at1 = _call(p, week, day, 1.0)
                if at1[3] not in EXECUTED_STATUSES:
                    continue
                out = _call(p, week, day, 0.5)
                u = wc.session_available_uniform(p.runner_id, week, day)
                # S0's threshold is badweek_threshold.
                if u >= am.badweek_threshold(0.5, p.runner_id, week):
                    assert out == (0.0, 0.0, 1, "disrupted", 0.0)
                    seen.add("disrupted")
                else:
                    assert out == at1            # the week's m decides whether, never how much
                    seen.add("unscaled")
    assert seen == {"disrupted", "unscaled"}, seen


def test_the_old_name_is_gone(runners):
    ctx = wc.week_context(runners[0].runner_id, 3)
    assert isinstance(ctx.executed_load_multiplier, float)
    assert not hasattr(ctx, "availability")
    with pytest.raises(TypeError):
        am.simulate_adherence(runners[0], "easy_run", 5.0, TARGET, 1, 1, availability=1.0, physiology=NEUTRAL)
    with pytest.raises(TypeError):
        am.run_day(SimulatedPhysiology.for_profile(runners[0]), runners[0], "easy_run", 5.0, TARGET, 1, 1,
                   availability=1.0)
