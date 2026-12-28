"""
The ceiling and floor reference policies.

The rungs:
- rung 1, the floor, is `type_blind` as built; nothing new runs for it;
- rung 2, the open-loop ceiling, label `ceiling-open`: per runner, one type per week, fixed at block start,
  searched by the same coordinate search reduced to one runner: exactly 2 sweeps, weeks 1 to 20 in
  order, at week w the runner-week's other pool types in `ACTIVITY_VOCAB` order, strict acceptance, ties to the
  lower index in the type order; started from the runner's picks under the member's `type_blind` schedule;
  valued as the mean race-day pace over its own 8 declared draws, never the realized ones;
- rung 3, the closed-loop ceiling, label `ceiling-closed`: at each week start of the realized run, every type in the
  runner-week's pool (rung 2's pick among them) is rolled out to race day from a fork of the true state, the week
  played with the candidate and weeks w+1 to 20 with rung 2's picks, on its own 8 declared draws; the lowest mean wins,
  ties to rung 2's pick, then the lower index in the type order.
Both run on the 300-runner study subsample only: sorted evaluation ids, positions
`default_rng(9313).choice(2952, 300, replace=False)`, the chosen ids sorted. Both are scored on all five of
the realized replicate seeds. The headroom share is reported against both ceilings, labeled; the gap
G* = P(rung 2) - P(rung 3) carries its interval, "about zero" meaning the interval includes zero, nothing clipped,
every share descriptive with its caveat.

Nothing here computes a rung's race-day value on a study runner: the search and decision logic run on constructed
objectives and value tables; the drivers run on stand-in runners of the declared test cohort with stand-in draws (or
on two test-cohort runners re-identified inside the study range, as tests/test_race_day_file.py does, only to
name a file); `headroom.py` runs on constructed files. No figure is asserted or kept beyond equalities between two
computations of the same run.

The tests are in five files, one per step, so that each step's tests pass before the next lands:
- tests/test_reference_rungs.py (step 1, reference_rungs.py: T2, T6's rule, T7, T8's rule, T11)
- tests/test_reference_rungs_drivers.py (steps 2 and 3, the drivers: T1, T3 to T5, T6's driver, T7's entries, T8's entry, T9, T10's drivers)
- tests/test_headroom.py (step 4: T12)
- tests/test_probe_reference_rungs.py (step 5: T13)
- tests/test_reference_rungs_wiring.py (the small changes: T9's driver lists, T10's permanent refusal, T12's P10)
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import os
import random
import types as pytypes

import numpy as np
import pytest

from src.evaluation import estimand as E
from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as TBS

from src.simulation import reference_rungs as RR

MEMBER = "C300-turnover"                     # the drivers' default world and C
STAND_IN = (101, 102, 103, 104, 105, 106, 107, 108)      # stand-in draws: none of the realized seeds, TUNING_SEEDS or the declared 16
STAND_IN_B = (201, 202, 203, 204, 205, 206, 207, 208)
REALIZED = 900000                            # a stand-in realized replicate seed: not one of the declared ones
VOCAB = ("easy_run", "recovery_run", "long_run", "tempo_run", "interval", "fartlek", "speed_workout",
         "progression_run", "incline_repeat", "cross_train", "strength_train", "rest")   # typed from the vocabulary
# The 16 draws, drawn by secrets.randbelow(2**32) x 16
OPEN_LOOP_SEEDS = (2969409565, 1952672018, 1911547914, 395536140, 2846741485, 1654205328, 3386090952, 3749244164)
CLOSED_LOOP_SEEDS = (1205923486, 4044424301, 2010358761, 2990662932, 4032931789, 1624119733, 1896671249, 3084282460)


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@pytest.fixture(scope="module")
def stand_ins(test_cohort):
    """Three runners of the declared test cohort (indices 1,100,000 upward), as they are."""
    return list(test_cohort[:3])


@pytest.fixture(scope="module")
def study_ids(test_cohort):
    """Two test-cohort runners re-identified inside the study range, only so that a file can be named (as
    tests/test_race_day_file.py's `runners`)."""
    return [dataclasses.replace(p, runner_id=f"r{2_990 + i:05d}") for i, p in enumerate(test_cohort[:2])]


def _pools(p):
    return [RR.pool_types(p, w) for w in range(1, 21)]


def _random_picks(p, rng):
    return tuple(rng.choice(sorted(types, key=VOCAB.index)) for types in _pools(p))


# ---------------------------------------------------------------------------
# T2. Rung 2's search on a constructed objective
# ---------------------------------------------------------------------------

class Constructed:
    """value(picks) = sum over weeks of cost(week, pick); commit returns the same. Records every call."""

    def __init__(self, cost):
        self.cost, self.calls, self.commits = cost, [], []

    def _v(self, picks):
        return math.fsum(self.cost(w, t) for w, t in enumerate(picks, start=1))

    def value(self, picks):
        self.calls.append(tuple(picks))
        return self._v(picks)

    def commit(self, picks):
        self.commits.append(tuple(picks))
        return self._v(picks)


POOLS = [frozenset(("easy_run", "long_run", "tempo_run", "cross_train")) if w % 3 else
         frozenset(("recovery_run", "interval", "strength_train")) for w in range(1, 21)]


def _start():
    return tuple(min(pool, key=VOCAB.index) for pool in POOLS)


def test_the_search_finds_the_known_best_of_a_separable_objective():
    rng = random.Random(3)
    table = {(w, t): rng.random() for w in range(1, 21) for t in VOCAB}
    res = RR.search_open_loop(POOLS, _start(), Constructed(lambda w, t: table[(w, t)]))
    assert res.picks == tuple(min(POOLS[w - 1], key=lambda t: (table[(w, t)], VOCAB.index(t))) for w in range(1, 21))


def test_exactly_two_sweeps_weeks_in_order_and_alternatives_only_from_the_pool_in_type_order():
    obj = Constructed(lambda w, t: 1.0)                     # nothing improves: no early stop either
    res = RR.search_open_loop(POOLS, _start(), obj)
    assert [(s.sweep, s.week) for s in res.steps] == [(s, w) for s in (1, 2) for w in range(1, 21)]
    assert obj.commits == [_start()]                        # the start is committed once, nothing accepted
    assert len(obj.calls) == res.evaluations - 1 == 2 * sum(len(pool) - 1 for pool in POOLS)
    i = 0
    for s in res.steps:
        alts = [t for t in VOCAB if t in POOLS[s.week - 1] and t != _start()[s.week - 1]]
        assert list(s.alternatives) == alts
        for t in alts:
            want = list(_start())
            want[s.week - 1] = t
            assert obj.calls[i] == tuple(want)
            i += 1
    assert res.picks == _start()
    with pytest.raises(ValueError):
        RR.search_open_loop(POOLS, _start(), obj, sweeps=1)
    bad = list(_start())
    bad[4] = "speed_workout"                                # not in week 5's pool
    with pytest.raises(ValueError):
        RR.search_open_loop(POOLS, tuple(bad), obj)


def test_only_a_strictly_lower_value_is_accepted():
    start = _start()
    res = RR.search_open_loop(POOLS, start, Constructed(lambda w, t: 0.0 if w == 4 else 1.0))
    assert res.picks == start and all(s.accepted is None for s in res.steps)   # equal is not an improvement
    res = RR.search_open_loop(POOLS, start, Constructed(lambda w, t: -1.0 if (w, t) == (4, "tempo_run") else 1.0))
    assert res.picks[3] == "tempo_run"
    assert [(s.sweep, s.week, s.accepted) for s in res.steps if s.accepted] == [(1, 4, "tempo_run")]


def test_a_tie_goes_to_the_lower_index_in_the_type_order():
    cost = {"long_run": -1.0, "tempo_run": -1.0, "cross_train": -1.0}       # three equal, below the start's 0
    res = RR.search_open_loop(POOLS, _start(), Constructed(lambda w, t: cost.get(t, 0.0) if w == 2 else 0.0))
    assert res.picks[1] == "long_run"                       # VOCAB index 2, before tempo_run (3) and cross_train (9)
    step = next(s for s in res.steps if (s.sweep, s.week) == (1, 2))
    assert step.accepted == "long_run" and "tie" in step.resolved_by


def test_the_search_refuses_an_objective_whose_committed_value_is_not_its_valued_one():
    class Drifting(Constructed):
        def commit(self, picks):
            return super().commit(picks) + (0.5 if len(self.commits) > 1 else 0.0)

    with pytest.raises(RuntimeError):
        RR.search_open_loop(POOLS, _start(), Drifting(lambda w, t: -1.0 if (w, t) == (1, "long_run") else 0.0))


def test_the_start_is_each_runners_picks_under_the_members_type_blind_schedule(stand_ins):
    """The open-loop search starts from the runner's picks under the floor."""
    sched = TB.Schedule.start().with_week(3, ("cross_train",) + tuple(t for t in VOCAB if t != "cross_train"))
    for p in stand_ins:
        assert RR.start_picks(p, sched) == tuple(TB.pick_type(sched.ranking(w), TB.pool_types(p, w))
                                                 for w in range(1, 21))


# ---------------------------------------------------------------------------
# T6. Rung 3's decision on a constructed value table (the driver: test_reference_rungs_drivers.py)
# ---------------------------------------------------------------------------

def test_the_lowest_mean_wins_ties_go_to_rung_2s_pick_then_the_type_order():
    cands = ("easy_run", "long_run", "tempo_run", "cross_train")
    assert RR.decide_closed_loop(cands, {"easy_run": 3.0, "long_run": 1.0, "tempo_run": 2.0, "cross_train": 4.0},
                                 "tempo_run")[0] == "long_run"
    tie = {"easy_run": 3.0, "long_run": 1.0, "tempo_run": 1.0, "cross_train": 1.0}
    assert RR.decide_closed_loop(cands, tie, "cross_train")[0] == "cross_train"          # rung 2's pick, tied
    assert RR.decide_closed_loop(cands, tie, "easy_run")[0] == "long_run"                # not tied: the type order
    assert RR.decide_closed_loop(cands, dict.fromkeys(cands, 0.0), "tempo_run")[0] == "tempo_run"
    with pytest.raises(ValueError):
        RR.decide_closed_loop(cands, tie, "interval")              # rung 2's pick is always a candidate
    with pytest.raises(ValueError):
        RR.decide_closed_loop(cands[::-1], tie, "easy_run")        # candidates in the type order
    with pytest.raises(ValueError):
        RR.decide_closed_loop(cands, {"easy_run": 1.0}, "easy_run")   # a value for every candidate


# ---------------------------------------------------------------------------
# T7. The draws: 8 distinct per rung, apart from the realized seeds, TUNING_SEEDS and every other declared seed
# ---------------------------------------------------------------------------

def test_the_sixteen_draws_are_filed_beside_the_searches():
    assert RR.OPEN_LOOP_SEEDS == OPEN_LOOP_SEEDS and RR.CLOSED_LOOP_SEEDS == CLOSED_LOOP_SEEDS
    assert RR.K_DRAWS == 8
    for seeds in (OPEN_LOOP_SEEDS, CLOSED_LOOP_SEEDS):
        assert len(set(seeds)) == 8 and all(type(s) is int and 0 <= s < 2 ** 32 for s in seeds)
    assert len(set(OPEN_LOOP_SEEDS) | set(CLOSED_LOOP_SEEDS)) == 16
    assert RR.check_draws(OPEN_LOOP_SEEDS, RR.OPEN) == OPEN_LOOP_SEEDS
    assert RR.check_draws(CLOSED_LOOP_SEEDS, RR.CLOSED) == CLOSED_LOOP_SEEDS


def test_the_draws_are_apart_from_the_replicate_the_tuning_draws_and_every_filed_seed():
    from tests.test_type_blind import _filed_seeds_now

    both = set(OPEN_LOOP_SEEDS) | set(CLOSED_LOOP_SEEDS)
    assert not both & {s for pair in E.SEED_PAIRS for s in pair}
    assert not both & set(TBS.TUNING_SEEDS)
    assert {where: v for where, v in _filed_seeds_now().items() if v in both} == {}


@pytest.mark.parametrize("seeds,rung", [
    (STAND_IN[:7], "ceiling-open"), (STAND_IN + (109,), "ceiling-open"), ((101,) * 8, "ceiling-open"),
    ((42,) + STAND_IN[1:], "ceiling-open"), ((1042,) + STAND_IN[1:], "ceiling-closed"),
    ((TBS.TUNING_SEEDS[0],) + STAND_IN[1:], "ceiling-closed"),
    ((CLOSED_LOOP_SEEDS[0],) + STAND_IN[1:], "ceiling-open"), ((OPEN_LOOP_SEEDS[0],) + STAND_IN[1:], "ceiling-closed"),
    ((True,) + STAND_IN[1:], "ceiling-open"), ((2 ** 32,) + STAND_IN[1:], "ceiling-open"),
    (STAND_IN, "ceiling"),
])
def test_check_draws_refuses(seeds, rung):
    with pytest.raises(ValueError):
        RR.check_draws(seeds, rung)


# ---------------------------------------------------------------------------
# T8. The subsample: 300 of the 2,952 study evaluation runners
# ---------------------------------------------------------------------------

EVALUATION = tuple(f"r{i:05d}" for i in range(48, 3_000))          # 2,952 ids inside the study range


def _rule(ids):
    """The declared draw of the subsample, typed from its text."""
    ordered = sorted(ids)
    positions = np.random.default_rng(9313).choice(2952, size=300, replace=False)
    return tuple(sorted(ordered[i] for i in positions))


def test_the_subsample_is_the_rule_on_the_sorted_evaluation_ids():
    shuffled = list(EVALUATION)
    random.Random(2).shuffle(shuffled)
    got = RR.subsample_ids(shuffled)
    assert got == _rule(EVALUATION) and len(got) == len(set(got)) == 300 and set(got) <= set(EVALUATION)
    assert got == tuple(sorted(got))
    assert (RR.SUBSAMPLE_SEED, RR.SUBSAMPLE_SIZE, RR.STUDY_EVALUATION_SIZE) == (9313, 300, 2952)


@pytest.mark.parametrize("ids", [EVALUATION[:-1], EVALUATION + ("r00047",), EVALUATION[:-1] + (EVALUATION[0],),
                                 EVALUATION[:-1] + ("r2000000",), EVALUATION[:-1] + ("r1100000",)])
def test_the_rule_refuses_anything_but_2952_distinct_study_ids(ids):
    with pytest.raises(RR.NotTheSubsample):
        RR.subsample_ids(ids)


def test_check_subsample_refuses_any_other_set():
    want = _rule(EVALUATION)
    assert RR.check_subsample(list(reversed(want)), EVALUATION) == want
    other = next(i for i in EVALUATION if i not in want)
    for bad in (want[:-1], want + (other,), want[:-1] + (other,), want[:-1] + (want[0],)):
        with pytest.raises(RR.NotTheSubsample):
            RR.check_subsample(bad, EVALUATION)


@pytest.fixture(scope="module")
def study_store(tmp_path_factory):
    """The study cohort's profiles (indices 0 to 2,999, at the study's seeds), as the run-stores harness builds them, in a
    temporary directory; profiles only, nothing simulated."""
    from tests import run_stores_harness as H

    root = tmp_path_factory.mktemp("rungs_study")
    profiles = H.build_study_store(str(root))
    return pytypes.SimpleNamespace(root=root, profiles=profiles,
                                   path=os.path.join(str(root), "data", "profiles", "profiles.json"))


def test_no_subsample_runner_is_a_training_runner(study_store):
    from src.simulation.training_split import build_training_split

    training, evaluation = build_training_split(study_store.profiles)
    got = RR.subsample_ids([p.runner_id for p in evaluation])
    assert len(evaluation) == 2952 and not set(got) & {p.runner_id for p in training}


# ---------------------------------------------------------------------------
# T11. Neither rung is ever F or A; type_blind stays a fixed member
# ---------------------------------------------------------------------------

def test_the_rungs_are_excluded_and_type_blind_stays_a_fixed_member():
    assert set(RR.RUNGS) == {"ceiling-open", "ceiling-closed"}
    json.dumps(RR.RUNGS)                                                    # data, never code
    # each rung put inside a class, with the lowest value there: excluded, it is still never selected
    cls = E.ClassLists(fixed=("type_blind", "logreg", "ceiling-open"), adaptive=("TFN", "xgb", "ceiling-closed"),
                       universal=("type_blind",), excluded=tuple(RR.RUNGS) + ("type_blind-ll",))
    values = {"type_blind": 300.0, "logreg": 310.0, "TFN": 305.0, "xgb": 306.0, "ceiling-open": 250.0,
              "ceiling-closed": 240.0, "type_blind-ll": 200.0}
    assert E.select_pair(values, cls) == ("type_blind", "TFN")
    assert not set(RR.RUNGS) & (set(cls.candidates("fixed")) | set(cls.candidates("adaptive")))
    assert "type_blind" in cls.candidates("fixed") and "type_blind" in cls.candidates("universal")
    assert RR.FLOOR == "type_blind" and RR.FLOOR not in RR.RUNGS
