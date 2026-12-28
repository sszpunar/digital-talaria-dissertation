"""
`type_blind`.

The specification:
- "One ranking per week (20 rankings) ... The pick for a runner-week is the first type in that week's ranking
  present in the runner's non-rest pool, stamped as the arms' picks are, and validated by the shared load rules";
- start at `ACTIVITY_VOCAB`'s order, recorded by hash; weeks 1 to 20, then again, "Exactly 2 sweeps, no early
  stop"; "keep the move with the lowest mean race-day pace; accept it only if strictly lower"; "among equal
  challengers, the lower index in the type order" (move-to-top only);
- "K = 8 simulated noise draws per runner, on streams separate from the realized ones, the same 8 for every
  candidate schedule (common random numbers)";
- the like-for-like version, "the objective changed to the mean simulated session-adherence score over
  non-rest, non-disrupted runner-days";
- a separate tuning cohort of 300; "Skip moves that change no pick, and add "insert type t at position k" over the
  types present that week"; "Per-version schedules may differ; report each with its hash."
- the practice cohort, indices 3,000,000 to 3,000,299 under the study cohort's seeds
  (tests/test_practice_cohort.py).

How the move set is read: the move (t, k) inserts t at position k of the order of the types present that week,
written back into the slots those types hold, so a type absent from every pool that week keeps its slot; "the type
order" of the tie rule is `ACTIVITY_VOCAB`'s; the K draws are K replicate seeds (seeding.replicate_seed); the
like-for-like objective is maximized; its arm label is `type_blind-ll`.

The tie rule and the draws:
- among equal challengers, the lower index in the type order first, then the lower k (move-to-top is k = 0).
  A ranking reached by two moves (two neighbors swapped) is named by its lowest-k move.
- the 8 draws are drawn once from `secrets` and filed beside the search
  (`type_blind_simulation.TUNING_SEEDS`); the search reads that constant, never an argument.

The search is tested on constructed objectives whose best ranking is known; the simulator is run only on a few
runners to test the draws, the objectives and the driver. No figure is asserted or kept beyond equalities between two
computations of the same run.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import math
import os
import types as pytypes

import pytest

from src.data_gen import profile_generator as pg
from src.data_gen.daniels import race_time_from_vdot
from src.data_gen.training_load import runner_vdot
from src.evaluation import estimand as E
from src.simulation import race_day_record
from src.simulation import runner_physiology as rp
from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as TBS

VOCAB = ("easy_run", "recovery_run", "long_run", "tempo_run", "interval", "fartlek", "speed_workout",
         "progression_run", "incline_repeat", "cross_train", "strength_train", "rest")   # typed from the vocabulary
MEMBER = "C300-turnover"
SEEDS = (101, 102, 103, 104, 105, 106, 107, 108)        # stand-in draws: none of the replicate seeds
E3_REPLICATE_SEEDS = (42, 43, 44, 45, 46)
# The 8 tuning draws, drawn once by secrets.randbelow(2**32) x 8
TUNING_SEEDS = (3569823068, 982049609, 674700484, 1551473303, 2286954865, 2968704518, 18123780, 1657331741)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _no_call(*_a, **_k):
    raise AssertionError("reached: a refusal check is missing")


@pytest.fixture(scope="module")
def practice():
    return pg.build_practice_profiles()


class Constructed:
    """A constructed objective on constructed pools: value = sum over weeks and runners of cost(week, runner, pick),
    the pick made by the policy's own rule. Records every schedule it is asked to value."""

    name = "constructed"

    def __init__(self, pools, cost, sense=TB.MINIMIZE):
        self.pools, self.cost, self.sense, self.calls = pools, cost, sense, []

    def value(self, schedule):
        self.calls.append(schedule.sha256)
        return math.fsum(self.cost(w, r, TB.pick_type(schedule.ranking(w), types))
                         for w in range(1, 21) for r, types in enumerate(self.pools[w]))

    def pool_types_of(self, runners):
        index = {p.runner_id: i for i, p in enumerate(runners)}
        return lambda p, w: self.pools[w][index[p.runner_id]]


def _triple(w):
    """Three types present in week w, in the vocabulary's order, with absent types between them."""
    return tuple(sorted({VOCAB[w % 11], VOCAB[(w + 4) % 11], VOCAB[(w + 8) % 11]}, key=VOCAB.index))


def _pools_abc():
    """Five runners; week w's present types A < B < C: {A,B,C}, {B,C}, {A,C}, {C}, {A,B}. Under the six orders of
    (A, B, C) the five runners' picks are six different vectors, so two different orders never value the same."""
    pools = {}
    for w in range(1, 21):
        a, b, c = _triple(w)
        pools[w] = (frozenset({a, b, c}), frozenset({b, c}), frozenset({a, c}), frozenset({c}), frozenset({a, b}))
    return pools


TARGETS = list(itertools.permutations((0, 1, 2)))


def _target(w):
    """Week w's best order of (A, B, C), cycling through all six, [C, B, A] included."""
    return TARGETS[w % 6]


def _cost_known_best(w, r, t):
    order = [_triple(w)[i] for i in _target(w)]
    eps = int.from_bytes(hashlib.sha256(f"{w}|{r}|{t}".encode()).digest()[:4], "big") / 2 ** 40
    return order.index(t) + eps


def _brute_best(obj):
    """The constructed objective's minimum, week by week (it is separable), over every order of the present types."""
    total = 0.0
    best_orders = {}
    for w in range(1, 21):
        vals = {}
        slots = [VOCAB.index(t) for t in _triple(w)]
        for order in itertools.permutations(_triple(w)):
            full = list(VOCAB)
            for s, t in zip(slots, order):
                full[s] = t
            vals[order] = math.fsum(obj.cost(w, r, TB.pick_type(full, types)) for r, types in enumerate(obj.pools[w]))
        best = min(vals.values())
        assert sum(v == best for v in vals.values()) == 1
        best_orders[w] = next(o for o, v in vals.items() if v == best)
        total += best
    return best_orders


# ---------------------------------------------------------------------------
# (A) the policy: one ranking per week, the first ranked type present in the non-rest pool
# ---------------------------------------------------------------------------

def _pool(*types_rpe):
    return [{"prescribed_activity_type": t, "prescribed_rpe_target": rpe, "day_number": d,
             "prescribed_distance_mi": 1.0, "week_number": 1}
            for d, (t, rpe) in enumerate(types_rpe, start=1)]


def test_the_policy_takes_the_first_ranked_type_present_and_its_first_candidate():
    ranking = ("tempo_run", "long_run", "easy_run") + tuple(t for t in VOCAB if t not in
                                                           ("tempo_run", "long_run", "easy_run"))
    pool = _pool(("easy_run", 3), ("long_run", 4), ("easy_run", 3), ("long_run", 4))
    chosen = TB.pick(ranking, pool)
    assert chosen is pool[1]                                   # long_run: the first ranked type present
    assert TB.pick_type(ranking, frozenset({"easy_run", "long_run"})) == "long_run"
    assert TB.pick(VOCAB, pool) is pool[0]
    with pytest.raises(ValueError):
        TB.pick(ranking, _pool(("rest", 1)))                     # no non-rest candidate
    with pytest.raises(ValueError):
        TB.pick(ranking[:-1], pool)                              # not a ranking of the 12 types


def test_the_policy_reads_nothing_of_the_runner(practice, tmp_path, monkeypatch):
    """Item 1, "the same for every runner": the driver's selection reads the week and the pool only. A profile whose
    every attribute raises, and a wearable and candidate list that raise, give the pick."""
    monkeypatch.chdir(tmp_path)                                  # the driver's stores create their directories

    class Poison:
        def __getattr__(self, name):
            raise AssertionError(f"the policy read the runner's {name!r}")

        def __getitem__(self, key):
            raise AssertionError("the policy read the week's full catalog")

        def __iter__(self):
            raise AssertionError("the policy read the week's full catalog")

    record = TBS.ScheduleRecord.start(MEMBER, "type_blind")
    sim = TBS.TypeBlindSimulation(record)
    pool = _pool(("easy_run", 3), ("tempo_run", 6), ("cross_train", 5))
    ranking = record.schedule.ranking(3)
    for week in (1, 3, 20):
        chosen, outcomes = sim._select_plan(Poison(), week, "base", Poison(), pool, Poison())
        assert chosen is TB.pick(record.schedule.ranking(week), pool) and outcomes is None
    assert ranking == VOCAB
    # two different runners with the same pool get the same pick
    a, b = practice[0], practice[1]
    assert sim._select_plan(a, 2, "base", [], pool, None)[0] is sim._select_plan(b, 2, "base", [], pool, None)[0]


# ---------------------------------------------------------------------------
# (B) the schedule, its start and its hash
# ---------------------------------------------------------------------------

def test_the_start_is_the_vocabulary_order_recorded_by_hash():
    assert TB.TYPES == VOCAB == tuple(pg.ACTIVITY_VOCAB)
    start = TB.Schedule.start()
    assert start.rankings == (VOCAB,) * 20
    assert TB.TYPE_ORDER_SHA256 == _sha(list(VOCAB))
    assert start.sha256 == _sha([list(VOCAB)] * 20)
    changed = start.with_week(5, ("long_run",) + tuple(t for t in VOCAB if t != "long_run"))
    assert changed.sha256 != start.sha256 and changed.ranking(4) == VOCAB and changed.ranking(5)[0] == "long_run"
    assert start.rankings == (VOCAB,) * 20                       # with_week leaves the original unchanged
    for bad in ([VOCAB] * 19, [VOCAB[:-1]] * 20, [VOCAB[:-1] + ("easy_run",)] * 20):
        with pytest.raises(ValueError):
            TB.Schedule(tuple(tuple(r) for r in bad))


# ---------------------------------------------------------------------------
# (C) the move set: insert t at position k over the types present that week
# ---------------------------------------------------------------------------

def test_the_move_set_is_insertions_over_the_present_types_and_absent_types_keep_their_slots():
    present = frozenset({"long_run", "interval", "cross_train"})    # slots 2, 4, 9 of the vocabulary order
    got = TB.moves(VOCAB, present)
    by_move = {(m.type, m.position): r for m, r in got}
    assert len(got) == 6                                          # 3 types x 3 positions, less the 3 that change nothing

    def put(order):
        r = list(VOCAB)
        r[2], r[4], r[9] = order
        return tuple(r)

    assert by_move[("cross_train", 0)] == put(("cross_train", "long_run", "interval"))
    assert by_move[("long_run", 2)] == put(("interval", "cross_train", "long_run"))
    assert by_move[("interval", 0)] == by_move[("long_run", 1)] == put(("interval", "long_run", "cross_train"))
    assert by_move[("cross_train", 1)] == by_move[("interval", 2)] == put(("long_run", "cross_train", "interval"))
    for _, r in got:
        assert [t for i, t in enumerate(r) if i not in (2, 4, 9)] == [t for i, t in enumerate(VOCAB)
                                                                       if i not in (2, 4, 9)]
    assert TB.moves(VOCAB, frozenset({"tempo_run"})) == []        # one type present: no move


def test_moves_that_change_no_pick_are_skipped_and_not_valued(practice):
    runners = practice[:1]
    pools = {w: (frozenset({"long_run", "interval", "cross_train"}),) for w in range(1, 21)}
    obj = Constructed(pools, lambda w, r, t: {"long_run": 1.0, "interval": 3.0, "cross_train": 2.0}[t])
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    step = result.steps[0]
    # (interval, 2) and (cross_train, 1) give the one ranking that keeps long_run first: no pick changes
    assert (step.moves_listed, step.moves_skipped, step.challengers) == (6, 2, 3)
    assert len(obj.calls) == 1 + 40 * 3                          # the start, then 3 challengers at every visit
    assert result.schedule == TB.Schedule.start()                # long_run first is already the best


# ---------------------------------------------------------------------------
# (D) the search on a constructed objective whose best ranking is known
# ---------------------------------------------------------------------------

def test_the_search_finds_the_known_best_ranking(practice):
    runners = practice[:5]
    obj = Constructed(_pools_abc(), _cost_known_best)
    best = _brute_best(obj)
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    for w in range(1, 21):
        got = tuple(t for t in result.schedule.ranking(w) if t in _triple(w))
        assert got == best[w], w
        absent = [(i, t) for i, t in enumerate(result.schedule.ranking(w)) if t not in _triple(w)]
        assert absent == [(i, t) for i, t in enumerate(VOCAB) if t not in _triple(w)]   # absent types keep their slots
    assert result.value == obj.value(result.schedule)
    assert result.start_sha256 == TB.Schedule.start().sha256 and result.type_order_sha256 == TB.TYPE_ORDER_SHA256


def test_exactly_two_sweeps_weeks_1_to_20_and_no_early_stop(practice):
    runners = practice[:5]
    obj = Constructed(_pools_abc(), _cost_known_best)
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    assert [(s.sweep, s.week) for s in result.steps] == [(s, w) for s in (1, 2) for w in range(1, 21)]
    # the second sweep values every challenger again, though nothing is left to gain
    assert all(s.challengers > 0 for s in result.steps if s.sweep == 2)
    # a week whose best order is the start accepts nothing; one move away, it is reached in sweep 1; only [C, B, A],
    # two moves away (weeks 5, 11, 17), can still move in sweep 2
    assert not any(s.accepted for s in result.steps if _target(s.week) == (0, 1, 2))
    assert {s.week for s in result.steps if s.sweep == 2 and s.accepted} <= {5, 11, 17}
    assert result.evaluations == len(obj.calls)


def test_only_a_strict_improvement_is_accepted(practice):
    """The strict convention: a challenger equal to the current schedule is not accepted. With a constant
    objective every challenger equals the start, so the start is kept."""
    runners = practice[:5]
    obj = Constructed(_pools_abc(), lambda w, r, t: 1.0)
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    assert result.schedule == TB.Schedule.start()
    assert not any(s.accepted for s in result.steps)
    assert all(s.challengers == 4 for s in result.steps)


def test_a_maximized_objective_is_searched_upward(practice):
    runners = practice[:5]
    obj = Constructed(_pools_abc(), lambda w, r, t: -_cost_known_best(w, r, t), sense=TB.MAXIMIZE)
    best = _brute_best(Constructed(_pools_abc(), _cost_known_best))
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    for w in range(1, 21):
        assert tuple(t for t in result.schedule.ranking(w) if t in _triple(w)) == best[w]


def _tie_pools(w):
    a, b, c = "long_run", "interval", "cross_train"            # vocabulary order: long_run < interval < cross_train
    return (frozenset({a, b, c}), frozenset({a, c})) if w == 1 else (frozenset({a}), frozenset({a}))


def test_a_tie_among_move_to_top_challengers_goes_to_the_lower_index_in_the_type_order(practice):
    """The tie rule, for move-to-top moves: runner 0 {A,B,C}, runner 1 {A,C}; [B,A,C] (B to the top) and
    [C,A,B] (C to the top) tie, strictly below the start, and [B,C,A] (reachable by no move to the top) is worse."""
    runners = practice[:2]
    cost = {0: {"long_run": 5.0, "interval": 1.0, "cross_train": 0.0}, 1: {"long_run": 0.0, "cross_train": 1.0}}
    obj = Constructed({w: _tie_pools(w) for w in range(1, 21)},
                      lambda w, r, t: cost[r][t] if w == 1 else 0.0)
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    order = tuple(t for t in result.schedule.ranking(1) if t in ("long_run", "interval", "cross_train"))
    assert order == ("interval", "long_run", "cross_train")     # interval (index 4) before cross_train (index 9)
    assert result.steps[0].accepted and "tie rule" in result.steps[0].resolved_by


# The tie rule. Four present types in the vocabulary's order: long_run (2) < interval (4) < fartlek (5)
# < cross_train (9). Week 1 alone has moves; every other week's pools hold long_run only.
A4, B4, C4, D4 = "long_run", "interval", "fartlek", "cross_train"


def _week1_only(week1_pools):
    n = len(week1_pools)
    return {w: tuple(week1_pools) if w == 1 else (frozenset({A4}),) * n for w in range(1, 21)}


def _week1_costs(costs):
    """cost(w, r, t): costs[r][t] in week 1, 0 elsewhere."""
    return lambda w, r, t: costs[r][t] if w == 1 else 0.0


def _order_of(ranking, present):
    return tuple(t for t in ranking if t in present)


def test_a_tie_goes_to_the_lower_type_index_before_the_lower_k(practice):
    """Type index first: (long_run, 2) and (fartlek, 0) tie, each the one move reaching its ranking, and every
    other challenger is worse. The lower index (long_run, 2) wins though its k is larger; k first, or the higher
    index first, would take (fartlek, 0)."""
    runners = practice[:3]
    pools = (frozenset({A4, B4, C4, D4}), frozenset({A4, C4}), frozenset({A4, D4}))
    costs = ({A4: 5.0, B4: 1.0, C4: 1.0, D4: 9.0}, {A4: 9.0, C4: 0.0}, {A4: 0.0, D4: 9.0})
    obj = Constructed(_week1_only(pools), _week1_costs(costs))
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    step = result.steps[0]
    assert (step.moves_listed, step.moves_skipped, step.challengers) == (12, 6, 5)
    assert step.accepted == ((A4, 2),)
    assert _order_of(result.schedule.ranking(1), {A4, B4, C4, D4}) == (B4, C4, A4, D4)
    assert "tie rule" in step.resolved_by
    assert not any(s.accepted for s in result.steps[1:])          # the value reached is the constructed minimum


def test_among_one_types_moves_a_tie_goes_to_the_lower_k(practice):
    """Type index, then k: (long_run, 2) and (long_run, 3) tie, each the one move reaching its ranking; the lower k wins."""
    runners = practice[:2]
    pools = (frozenset({A4, B4, C4, D4}), frozenset({A4, C4}))
    costs = ({A4: 5.0, B4: 1.0, C4: 2.0, D4: 9.0}, {A4: 9.0, C4: 0.0})
    obj = Constructed(_week1_only(pools), _week1_costs(costs))
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    step = result.steps[0]
    assert step.accepted == ((A4, 2),)
    assert _order_of(result.schedule.ranking(1), {A4, B4, C4, D4}) == (B4, C4, A4, D4)
    assert "tie rule" in step.resolved_by
    assert not any(s.accepted for s in result.steps[1:])


def test_a_ranking_reached_by_two_moves_is_named_by_its_lowest_k_move(practice):
    """How a two-move ranking is named: one runner holds all four types, and every order putting interval
    first ties. [B,A,C,D] is reached by (interval, 0) and (long_run, 1) and is named (interval, 0); [B,C,A,D] is
    (long_run, 2) and [B,C,D,A] (long_run, 3). The lower type index wins: [B,C,A,D]. Named by its best move overall,
    [B,A,C,D] would be (long_run, 1) and would win."""
    runners = practice[:1]
    pools = (frozenset({A4, B4, C4, D4}),)
    costs = ({A4: 5.0, B4: 0.0, C4: 3.0, D4: 3.0},)
    obj = Constructed(_week1_only(pools), _week1_costs(costs))
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    step = result.steps[0]
    assert step.challengers == 5                                   # three with interval first, fartlek, cross_train
    assert step.accepted == ((A4, 2),)
    assert _order_of(result.schedule.ranking(1), {A4, B4, C4, D4}) == (B4, C4, A4, D4)
    assert not any(s.accepted for s in result.steps[1:])


class _TwoWeekTable:
    """A constructed objective that is not separable by week: the value is a table of week 1's picks (three runners)
    and week 2's pick (runner 0). Records every schedule it is asked to value."""

    name = "constructed-two-week"
    sense = TB.MINIMIZE

    def __init__(self, pools, table):
        self.pools, self.table, self.calls = pools, table, []

    def value(self, schedule):
        self.calls.append(schedule.sha256)
        p = tuple(TB.pick_type(schedule.ranking(1), types) for types in self.pools[1])
        q = TB.pick_type(schedule.ranking(2), self.pools[2][0])
        return self.table[(q, p)]

    def pool_types_of(self, runners):
        index = {p.runner_id: i for i, p in enumerate(runners)}
        return lambda p, w: self.pools[w][index[p.runner_id]]


def test_a_move_to_top_tie_in_sweep_two_settles_as_the_reference_rule_did(practice):
    """Move-to-top behavior where the two readings of a two-move ranking differ.
    a = long_run < b = interval < c = cross_train. Sweep 1 takes week 1 to [a,c,b], then week 2 to [b,a]. In sweep 2,
    week 1, [c,a,b] (reached by (c, 0) and (a, 1)) and [b,a,c] (by (b, 0) only) tie, strictly below the current value.
    The tie rule: b's index is lower than c's, so [b,a,c]. Named by its best move overall, [c,a,b]
    would be (a, 1) and would win."""
    a, b, c = "long_run", "interval", "cross_train"
    runners = practice[:3]
    pools = {w: (frozenset({a}),) * 3 for w in range(1, 21)}
    pools[1] = (frozenset({a, b, c}), frozenset({b, c}), frozenset({a, b}))
    pools[2] = (frozenset({a, b}), frozenset({a}), frozenset({a}))
    # week 1's picks, per order: [a,b,c] (a,b,a); [a,c,b] (a,c,a); [b,a,c] and [b,c,a] (b,b,b); [c,a,b] (c,c,a);
    # [c,b,a] (c,c,b)
    table = {}
    for q, vals in ((a, {(a, b, a): 10.0, (a, c, a): 5.0, (b, b, b): 8.0, (c, c, a): 8.0, (c, c, b): 9.0}),
                    (b, {(a, b, a): 10.0, (a, c, a): 4.0, (b, b, b): 1.0, (c, c, a): 1.0, (c, c, b): 9.0})):
        for p, v in vals.items():
            table[(q, p)] = v
    obj = _TwoWeekTable(pools, table)
    result = TB.search(runners, obj, pool_types_of=obj.pool_types_of(runners))
    s1w1, s1w2, s2w1 = result.steps[0], result.steps[1], result.steps[20]
    assert (s1w1.sweep, s1w1.week, s1w2.week, s2w1.sweep, s2w1.week) == (1, 1, 2, 2, 1)
    assert _order_of(s1w1.ranking, {a, b, c}) == (a, c, b) and s1w1.resolved_by == "the one best challenger"
    assert _order_of(s1w2.ranking, {a, b}) == (b, a)
    assert s2w1.accepted == ((b, 0),) and "tie rule" in s2w1.resolved_by
    assert _order_of(result.schedule.ranking(1), {a, b, c}) == (b, a, c)
    assert result.value == 1.0 and not any(s.accepted for s in result.steps[21:])


# ---------------------------------------------------------------------------
# (E) the search reads the practice cohort only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rid", ["r00010", "r02999", "r00047", "r1100000", "r2000000", "r2002999", "r3000300",
                                 "r2999999", "athlete-7"])
def test_the_search_refuses_any_runner_outside_the_practice_cohort(rid, practice):
    """Never the study cohort's runners, never its 48 training runners, never the confirmatory cohort: a
    single runner outside indices 3,000,000 to 3,000,299 is refused before anything is valued."""
    runners = practice[:2] + [dataclasses.replace(practice[2], runner_id=rid)]
    obj = pytypes.SimpleNamespace(name="x", sense=TB.MINIMIZE, value=_no_call)
    with pytest.raises(TB.NotThePracticeCohort):
        TB.search(runners, obj, pool_types_of=_no_call)
    with pytest.raises(TB.NotThePracticeCohort):
        TBS.RaceDayObjective(runners, MEMBER, SEEDS)
    with pytest.raises(TB.NotThePracticeCohort):
        TB.search([practice[0], practice[0]], obj, pool_types_of=_no_call)   # a runner twice
    with pytest.raises(TB.NotThePracticeCohort):
        TB.search([], obj, pool_types_of=_no_call)


def test_the_default_pools_are_the_catalogs_non_rest_types(practice):
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    for p in practice[:3]:
        for w in (1, 9, 20):
            cat = build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
            assert TB.pool_types(p, w) == frozenset(c["prescribed_activity_type"] for c in cat) - {"rest"}


# ---------------------------------------------------------------------------
# (F) the draws and the two objectives, on the simulator (two practice runners)
# ---------------------------------------------------------------------------

def _other_schedule():
    rev = tuple(reversed(VOCAB[:-1])) + ("rest",)
    return TB.Schedule((rev,) * 20)


@pytest.fixture
def seeds_seen(monkeypatch):
    seen = []
    real = TBS.replicate_seed

    def spy(seed):
        seen.append(seed)
        return real(seed)

    monkeypatch.setattr(TBS, "replicate_seed", spy)
    return seen


def test_every_candidate_schedule_is_valued_on_the_same_eight_draws(practice, tmp_path, seeds_seen):
    obj = TBS.RaceDayObjective(practice[:2], MEMBER, SEEDS, workdir=str(tmp_path))
    a = obj.value(TB.Schedule.start())
    b = obj.value(_other_schedule())
    a2 = obj.value(TB.Schedule.start())
    assert a == a2                                              # common random numbers: the same value, exactly
    assert seeds_seen == list(SEEDS) * 3                        # the same 8, in the same order, for every schedule
    assert math.isfinite(b)


def test_the_race_day_objective_is_the_mean_race_day_pace_over_runners_and_draws(practice, tmp_path):
    runners = practice[:2]
    obj = TBS.RaceDayObjective(runners, MEMBER, SEEDS, workdir=str(tmp_path / "obj"))
    sched = _other_schedule()
    paces = []
    for s in SEEDS:
        sim = TBS.TypeBlindSimulation(TBS.ScheduleRecord(arm="type_blind", member=MEMBER, schedule=sched),
                                      log_dir=str(tmp_path / f"l{s}"), eval_dir=str(tmp_path / f"e{s}"))
        sim._simulation = list(runners)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.play(s)
        for p in runners:
            perf = float(sim._physiology.of(p).race_day_state().performance)
            v = runner_vdot(p)                                 # 60 x T(42.195, VDOT0 x max(perf, 0.5)) / 26.2188
            # s/mi, the marathon in miles
            paces.append(60.0 * race_time_from_vdot(42.195, v * max(perf, 0.5)) / E.RACE_DISTANCE_MI)
    assert obj.value(sched) == pytest.approx(math.fsum(paces) / len(paces), rel=1e-12)
    assert obj.sense == TB.MINIMIZE and obj.name == "race_day_pace"


def test_the_race_day_objective_applies_e6s_floor(practice, tmp_path, monkeypatch):
    """The pace uses max(performance, 0.5). No practice runner run above falls below 0.5, so a row is constructed."""
    runners = practice[:2]
    real = race_day_record.runner_row

    def low(physiology, profile):
        row = real(physiology, profile)
        return dataclasses.replace(row, raceday_performance=0.2, min_start_of_day_performance=0.2)

    monkeypatch.setattr(TBS.race_day_record, "runner_row", low)
    obj = TBS.RaceDayObjective(runners, MEMBER, SEEDS, workdir=str(tmp_path))
    want = math.fsum(E.race_day_pace(0.5, runner_vdot(p)) for p in runners) / len(runners)   # s/mi
    assert obj.value(TB.Schedule.start()) == pytest.approx(want, rel=1e-12)


def test_the_like_for_like_objective_is_the_mean_adherence_over_non_rest_non_disrupted_days(practice, tmp_path):
    runners = practice[:2]
    obj = TBS.AdherenceObjective(runners, MEMBER, SEEDS, workdir=str(tmp_path / "obj"))
    sched = _other_schedule()
    scores, disrupted = [], 0
    for s in SEEDS:
        sim = TBS.TypeBlindSimulation(TBS.ScheduleRecord(arm="type_blind-ll", member=MEMBER, schedule=sched),
                                      log_dir=str(tmp_path / f"l{s}"), eval_dir=str(tmp_path / f"e{s}"))
        sim._simulation = list(runners)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.play(s)
        for p in runners:
            logs = sim.store.load_runner(p.runner_id)
            assert len(logs) == 140
            for e in logs:
                if e.prescribed_activity_type != "rest" and e.adherence_status != "disrupted":
                    scores.append(e.adherence_score)
                disrupted += e.adherence_status == "disrupted"
    assert obj.value(sched) == pytest.approx(math.fsum(scores) / len(scores), rel=1e-12)
    assert obj.sense == TB.MAXIMIZE and obj.name == "session_adherence"


@pytest.mark.parametrize("seeds", [SEEDS[:7], SEEDS + (109,), (101,) * 8, (42,) + SEEDS[1:],
                                   SEEDS[:7] + (46,), tuple(float(s) for s in SEEDS)])
def test_the_draws_are_eight_distinct_seeds_apart_from_the_realized_ones(seeds, practice, tmp_path):
    with pytest.raises(ValueError):
        TBS.RaceDayObjective(practice[:2], MEMBER, seeds, workdir=str(tmp_path))
    with pytest.raises(ValueError):
        TBS.AdherenceObjective(practice[:2], MEMBER, seeds, workdir=str(tmp_path))
    assert TBS.K_DRAWS == 8
    assert set(TBS.REALIZED_REPLICATE_SEEDS) == set(E3_REPLICATE_SEEDS) == {r for _, r in E.SEED_PAIRS}


def test_the_objective_refuses_any_cohort_seed_but_the_study_cohorts(practice, tmp_path, monkeypatch):
    """The practice runners are valued at the study cohort's physiology and pace seeds."""
    monkeypatch.setattr(TBS.TypeBlindSimulation, "play", _no_call)
    obj = TBS.RaceDayObjective(practice[:2], MEMBER, SEEDS, workdir=str(tmp_path))
    assert TBS.STUDY_STREAM_SEEDS == (20261027, 20261104, 5559606655155964395)
    assert (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED) == TBS.STUDY_STREAM_SEEDS
    with rp.cohort_streams(6_100_000_000_000_000_001):
        with pytest.raises(ValueError, match="at the study cohort's seeds"):
            obj.value(TB.Schedule.start())


# ---------------------------------------------------------------------------
# (F2) the 8 tuning draws, drawn once and filed beside the search
# ---------------------------------------------------------------------------

# Every other filed seed, each with where it is filed. Values read from a module at
# test time are read again here, so a seed changed in its module is still compared.
FILED_SEEDS = {
    "GENERATION_SEED, src/data_gen/profile_generator.py": 20261027,
    "the development cohort's seed (cohort A), the same line's comment": 42,
    "CONFIRMATORY_SEED, src/data_gen/profile_generator.py":
        5987885685824728703,
    "PHYSIOLOGY_SEED, src/simulation/runner_physiology.py": 20261104,
    "PACE_SEED, src/simulation/runner_physiology.py": 5559606655155964395,
    "SPLIT_SEED, src/simulation/training_split.py": 827705855360735784,
    "an earlier split seed, drawn and not used":
        827705855360735781,
    "VALIDATION_SPLIT_SEED, src/data_gen/validation_runners.py": 42,
    "WEARABLE_SEED, src/data_gen/wearable_data.py": 42,
    "ADHERENCE_SEED, src/simulation/adherence_model.py": 42,
    "WEEK_CONTEXT_SEED, src/simulation/week_context.py": 0,
    "BOOTSTRAP_ROOT, src/evaluation/estimand.py": 9312,
    "COHORT_SEED, src/evaluation/gate_sweep.py": 0,
    "BEHAVIOR_PICK_SEED, src/simulation/harness_action_space.py": 3235111968089495728,
    "GLOBAL_RANDOM_SEED of every arm's driver and the two-tower pretraining (e.g. src/simulation/tfn_simulation.py)":
        42,
    "the property check's own split seed, tests/property_check_harness.py": 42,
    "the seed the tuning settings were drawn at": 9311,
    "a tie-set check's seed": 20261116,
    "the monotone-world derivation's first seed": 2211,
    "the monotone-world derivation's second seed": 7023,
    "an earlier monotone-world derivation's seed": 7022,
}


def _filed_seeds_now():
    from src.simulation import training_split
    live = {
        "GENERATION_SEED (live)": pg.GENERATION_SEED,
        "STUDY_GENERATION_SEED (live), src/data_gen/profile_generator.py": pg.STUDY_GENERATION_SEED,
        "CONFIRMATORY_SEED (live)": pg.CONFIRMATORY_SEED,
        "PHYSIOLOGY_SEED (live)": rp.PHYSIOLOGY_SEED,
        "PACE_SEED (live)": rp.PACE_SEED,
        "SPLIT_SEED (live)": training_split.SPLIT_SEED,
        "BOOTSTRAP_ROOT (live)": E.BOOTSTRAP_ROOT,
    }
    for t, r in E.SEED_PAIRS:
        live[f"the study's training seed {t}, src/evaluation/estimand.py"] = t
        live[f"the study's replicate seed {r}, src/evaluation/estimand.py"] = r
    return {**FILED_SEEDS, **live}


def test_the_eight_tuning_draws_are_filed_beside_the_search():
    assert TBS.TUNING_SEEDS == TUNING_SEEDS
    assert len(TBS.TUNING_SEEDS) == TBS.K_DRAWS == 8 and len(set(TBS.TUNING_SEEDS)) == 8
    assert all(type(s) is int and 0 <= s < 2 ** 32 for s in TBS.TUNING_SEEDS)   # np.random.seed's range
    assert TBS.check_draws(TBS.TUNING_SEEDS) == TUNING_SEEDS


def test_the_tuning_draws_are_disjoint_from_the_replicate_seeds_and_every_other_filed_seed():
    assert not set(TBS.TUNING_SEEDS) & set(E3_REPLICATE_SEEDS)
    assert not set(TBS.TUNING_SEEDS) & set(TBS.REALIZED_REPLICATE_SEEDS)
    assert not set(TBS.TUNING_SEEDS) & {t for t, _ in E.SEED_PAIRS}
    clashes = {where: v for where, v in _filed_seeds_now().items() if v in set(TBS.TUNING_SEEDS)}
    assert clashes == {}


def test_the_search_uses_exactly_the_filed_draws_and_takes_none_as_an_argument(practice, tmp_path, monkeypatch):
    import inspect
    params = inspect.signature(TBS.search_member).parameters
    assert not any("seed" in name or "draw" in name for name in params), list(params)
    with pytest.raises(TypeError):
        TBS.search_member("type_blind", MEMBER, draw_seeds=SEEDS, workdir=str(tmp_path), profiles=practice[:5])
    runners = practice[:5]
    got = {}

    def factory(arm, m, profiles, draw_seeds, workdir):
        got["draws"] = tuple(draw_seeds)
        obj, pools = _constructed_factory(runners)
        obj.name = "race_day_pace"
        got["pools"] = pools
        return obj

    monkeypatch.setattr(TBS, "objective_for", factory)
    monkeypatch.setattr(TB, "pool_types", lambda p, w: got["pools"](p, w))
    record = TBS.search_member("type_blind", MEMBER, workdir=str(tmp_path), profiles=runners)
    assert got["draws"] == TUNING_SEEDS
    assert record["draws"] == {"k": 8, "replicate_seeds": list(TUNING_SEEDS)}


@pytest.mark.parametrize("realized", [42, 43, 44, 45, 46])
def test_the_search_refuses_e3s_realized_seeds_as_its_draws(realized, practice, tmp_path, monkeypatch):
    """Were the filed constant to hold one of the realized replicate seeds, the search refuses
    before any objective is built."""
    monkeypatch.setattr(TBS, "TUNING_SEEDS", TUNING_SEEDS[:7] + (realized,))
    monkeypatch.setattr(TBS, "objective_for", _no_call)
    with pytest.raises(ValueError, match="realized"):
        TBS.search_member("type_blind", MEMBER, workdir=str(tmp_path), profiles=practice[:5])


# ---------------------------------------------------------------------------
# (G) per member: each schedule recorded with its hash
# ---------------------------------------------------------------------------

def _constructed_factory(runners):
    obj = Constructed(_pools_abc(), _cost_known_best)
    return obj, obj.pool_types_of(runners)


@pytest.mark.parametrize("member", ["C300-turnover", "C400-monotone"])
def test_the_search_is_run_per_member_and_its_schedule_recorded_with_its_hash(member, practice, tmp_path,
                                                                             monkeypatch):
    runners = practice[:5]
    built = {}

    def factory(arm, m, profiles, draw_seeds, workdir):
        built["args"] = (arm, m, [p.runner_id for p in profiles], tuple(draw_seeds))
        obj, pools = _constructed_factory(runners)
        obj.name = "race_day_pace"                               # stands in for the arm's own objective
        built["pools"] = pools
        return obj

    monkeypatch.setattr(TBS, "objective_for", factory)
    monkeypatch.setattr(TB, "pool_types", lambda p, w: built["pools"](p, w))
    # the draws are the filed constant, not an argument
    record = TBS.search_member("type_blind", member, workdir=str(tmp_path), profiles=runners)
    assert built["args"] == ("type_blind", member, [p.runner_id for p in runners], TUNING_SEEDS)
    world, c = E.member_world_and_c(member)
    assert (record["arm"], record["member"], record["world"], record["central_optimum_au_per_day"]) == \
        ("type_blind", member, world, c)
    assert record["objective"] == "race_day_pace" and record["sense"] == TB.MINIMIZE
    sched = TB.Schedule(tuple(tuple(r) for r in record["schedule"]))
    assert record["schedule_sha256"] == sched.sha256 == _sha(record["schedule"])
    assert record["start_sha256"] == TB.Schedule.start().sha256
    assert record["type_order"] == list(VOCAB) and record["type_order_sha256"] == _sha(list(VOCAB))
    assert record["draws"] == {"k": 8, "replicate_seeds": list(TUNING_SEEDS)}
    assert record["cohort"]["runner_ids"] == [p.runner_id for p in runners]
    assert (record["sweeps"], record["weeks"]) == (2, 20)
    path = tmp_path / "schedule.json"
    file_sha = TBS.write_schedule(str(path), record)
    assert file_sha == hashlib.sha256(path.read_bytes()).hexdigest()
    back = TBS.read_schedule(str(path))
    assert (back.arm, back.member, back.schedule) == ("type_blind", member, sched)
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["schedule"][0][0], tampered["schedule"][0][1] = tampered["schedule"][0][1], tampered["schedule"][0][0]
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError):
        TBS.read_schedule(str(path))


def test_the_driver_runs_only_its_own_members_schedule(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rec = TBS.ScheduleRecord.start("C400-monotone", "type_blind")
    with pytest.raises(ValueError):
        TBS.TypeBlindSimulation(rec)                             # the default world and C are C300-turnover
    TBS.TypeBlindSimulation(rec, world="monotone", central_optimum_au_per_day=400.0)
    with pytest.raises(ValueError):
        TBS.TypeBlindSimulation(rec, world="monotone", central_optimum_au_per_day=325.0)   # no filed member
    with pytest.raises(ValueError):
        TBS.ScheduleRecord.start(MEMBER, "type-blind")         # not a registered arm
    with pytest.raises(ValueError):
        TBS.ScheduleRecord.start("C325-turnover", "type_blind")


# ---------------------------------------------------------------------------
# (H) the driver runs a schedule as every arm's driver runs its pick
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def study_ids(test_cohort):
    return [dataclasses.replace(p, runner_id=f"r{2_990 + i:05d}") for i, p in enumerate(test_cohort[:2])]


def test_the_driver_is_the_heuristics_week_loop_with_the_schedules_pick(study_ids, tmp_path, monkeypatch):
    """The pick is stamped as the arms' picks are and validated by the shared load rules (ConstraintLayer.validate):
    type_blind's logs and race-day rows equal those of the heuristic's own driver handed the same pick."""
    from src.simulation.oracle_simulation import HeuristicSimulation
    from tests.test_race_day_file import store_digest

    monkeypatch.chdir(tmp_path)
    sched = _other_schedule().with_week(7, ("cross_train",) + tuple(t for t in VOCAB if t != "cross_train"))
    tb = TBS.TypeBlindSimulation(TBS.ScheduleRecord(arm="type_blind", member=MEMBER, schedule=sched))
    he = HeuristicSimulation()
    he._select_plan = lambda p, week, phase, candidates, pool, wearable: (TB.pick(sched.ranking(week), pool), None)
    tb._simulation = list(study_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        tb.play(42)
    # the heuristic's own driver, its 20 weeks only: simulate() with its evaluation and file writers removed
    import src.simulation.oracle_simulation as O
    he._simulation = list(study_ids)
    with monkeypatch.context() as mp:
        mp.setattr(race_day_record, "write", lambda *a, **k: None)
        for writer in ("_write_by_type_csv", "_write_by_phase_csv", "_write_full_report"):
            mp.setattr(O, writer, lambda *a, **k: None)
        he.evaluator = pytypes.SimpleNamespace(evaluate=lambda **k: {}, export_spss_csv=lambda **k: None)
        with contextlib.redirect_stdout(io.StringIO()):
            he.simulate(42)
    rows = {name: [dataclasses.astuple(race_day_record.runner_row(sim._physiology.of(p), p)) for p in study_ids]
            for name, sim in (("tb", tb), ("he", he))}
    assert store_digest(tb) == store_digest(he)
    assert rows["tb"] == rows["he"]
    assert tb.store.log_dir != he.store.log_dir
    # and every pick is the schedule's: the first ranked type present in the week's non-rest pool
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    for p in study_ids:
        logs = tb.store.load_runner(p.runner_id)
        for w in range(1, 21):
            pool = [c for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                    if c["prescribed_activity_type"] != "rest"]
            chosen = TB.pick(sched.ranking(w), pool)
            assert any(e.proposed_activity_type == chosen["prescribed_activity_type"]
                       for e in logs if e.week_number == w)


# ---------------------------------------------------------------------------
# (I) registered where the estimand's class lists can name it, as data
# ---------------------------------------------------------------------------

def test_the_arms_are_registered_as_data_the_class_lists_can_name():
    assert set(TBS.ARMS) == {"type_blind", "type_blind-ll"}
    assert TBS.ARMS["type_blind"]["objective"] == "race_day_pace"
    assert TBS.ARMS["type_blind-ll"]["objective"] == "session_adherence"
    assert TBS.ARMS["type_blind-ll"]["descriptive_only"] is True and TBS.ARMS["type_blind"]["descriptive_only"] is False
    json.dumps(TBS.ARMS)                                        # data, never code
    cls = E.ClassLists(fixed=("type_blind", "logreg"), adaptive=("TFN",), universal=("type_blind",),
                       excluded=("type_blind-ll",), substitutes=(("type_blind", "type_blind-ll"),))
    assert "type_blind" in cls.candidates("fixed") and "type_blind-ll" not in cls.candidates("fixed")
    assert cls.with_substitute("type_blind", "type_blind-ll").candidates("fixed") == ("type_blind-ll", "logreg")
