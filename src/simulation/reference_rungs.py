"""
reference_rungs.py
------------------
Digital Talaria - the ceiling and floor reference policies, the logic with no simulator in it. The drivers,
the week-start state and the study entries are in src/simulation/reference_rungs_simulation.py; the headroom
share and G* in src/evaluation/headroom.py.

The ladder
    Rung 1, the floor: `type_blind` as built, FLOOR below; nothing new runs for it. Rung 2, the open-loop
    ceiling, label `ceiling-open`; rung 3, the closed-loop ceiling, label `ceiling-closed`. Rung 4, the draw
    oracle, is not built. Neither rung ever enters F or A: the caller names RUNGS in
    `estimand.ClassLists.excluded`.

Rung 2: per runner, one type per week, fixed at block start, chosen by "the same coordinate search" as
    type_blind's, reduced to one runner: exactly 2 sweeps; weeks 1 to 20 in order; at week w the
    alternatives are the runner-week's other non-rest pool types in ACTIVITY_VOCAB's order; keep the best and accept it
    only if strictly lower; among equal challengers, the lower index in the type order. It starts
    from the runner's picks under the member's searched type_blind schedule (`start_picks`). Its objective
    is the mean race-day pace over the K = 8 OPEN_LOOP_SEEDS, never the realized draws.
    `search_open_loop` takes the objective as an argument: `value(picks)` values a candidate; `commit(picks)` values
    the accepted one and makes it current, and must return the value `value` gave (an incremental objective is
    exact, T3; the search refuses one that is not).

Rung 3: at each week start of the realized run, every type in the runner-week's pool, rung 2's pick
    included, is rolled out to race day on each of the K = 8 CLOSED_LOOP_SEEDS (week w with the candidate, weeks w+1
    to 20 with rung 2's picks); the lowest mean wins; ties go to rung 2's own pick, then to the lower index in the
    type order. `decide_closed_loop` is that rule over a value table.

The runners: the 2,952 study evaluation runner ids, sorted;
    `np.random.default_rng(9313).choice(2952, size=300, replace=False)` as positions; the chosen ids sorted. One
    subsample for every member. The rungs run on it and nowhere else; the confirmatory run refuses a rung
    permanently (run_stores.RunStores.confirmatory).

The draws: 16 replicate seeds drawn once by secrets.randbelow(2**32) x 16, filed before any search code ran.
    The searches read the constants; no entry takes draws as an argument.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.data_gen import profile_generator as pg
from src.evaluation import estimand as E
from src.simulation import type_blind as TB

OPEN = "ceiling-open"                    # rung 2
CLOSED = "ceiling-closed"                # rung 3
RUNGS: Tuple[str, ...] = (OPEN, CLOSED)  # data: the estimand's exclusion list names them
FLOOR = "type_blind"                     # rung 1, as built; a governing fixed member, excluded nowhere

WEEKS = TB.WEEKS
SWEEPS = TB.SWEEPS
TYPES: Tuple[str, ...] = TB.TYPES        # ACTIVITY_VOCAB's order: "the type order"
REST = TB.REST
K_DRAWS = 8

# The 16 draws, drawn once by secrets.randbelow(2**32) x 16, Python 3.11.4; the first 8 are rung 2's search
# draws, the last 8 rung 3's look-ahead draws. Disjoint from the replicate seeds, type_blind's TUNING_SEEDS and every
# other filed seed (tests/test_reference_rungs.py, T7).
OPEN_LOOP_SEEDS: Tuple[int, ...] = (2969409565, 1952672018, 1911547914, 395536140, 2846741485, 1654205328,
                                    3386090952, 3749244164)
CLOSED_LOOP_SEEDS: Tuple[int, ...] = (1205923486, 4044424301, 2010358761, 2990662932, 4032931789, 1624119733,
                                      1896671249, 3084282460)

SUBSAMPLE_SEED = 9313
SUBSAMPLE_SIZE = 300
STUDY_EVALUATION_SIZE = E.FILED_COHORT_SIZES["study"]          # 2,952


class NotTheSubsample(ValueError):
    """A runner set that is not the 300-runner rung subsample."""


def pool_types(profile, week: int) -> FrozenSet[str]:
    """The runner-week's non-rest pool types, as every driver forms the pool (type_blind.pool_types)."""
    return TB.pool_types(profile, week)


# ---------------------------------------------------------------------------
# The draws
# ---------------------------------------------------------------------------

def check_draws(draw_seeds: Sequence[int], rung: str) -> Tuple[int, ...]:
    """K = 8 distinct integer replicate seeds in np.random.seed's range, none of the replicate seeds, none of type_blind's
    TUNING_SEEDS, none of the other rung's filed draws (each rung's draws are its own)."""
    from src.simulation.type_blind_simulation import TUNING_SEEDS   # the constant only; no simulator is run here

    if rung not in RUNGS:
        raise ValueError(f"{rung!r} is not a reference rung {RUNGS}")
    seeds = tuple(draw_seeds)
    if not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError(f"the draws are integer replicate seeds, got {seeds}")
    if len(seeds) != K_DRAWS or len(set(seeds)) != K_DRAWS:
        raise ValueError(f"K = {K_DRAWS} distinct draws, got {seeds}")
    if not all(0 <= s < 2 ** 32 for s in seeds):
        raise ValueError(f"the draws are in np.random.seed's range 0 to 2**32 - 1, got {seeds}")
    e3 = {s for pair in E.SEED_PAIRS for s in pair}
    other = CLOSED_LOOP_SEEDS if rung == OPEN else OPEN_LOOP_SEEDS
    for name, filed in (("the study's replicate seeds", e3), ("type_blind's TUNING_SEEDS", set(TUNING_SEEDS)),
                        (f"the other rung's filed draws", set(other))):
        clash = sorted(set(seeds) & set(filed))
        if clash:
            raise ValueError(f"the {rung} draws are on streams of their own; {clash} are {name}")
    return seeds


# ---------------------------------------------------------------------------
# The subsample
# ---------------------------------------------------------------------------

def subsample_ids(evaluation_ids: Sequence[str]) -> Tuple[str, ...]:
    """The 300 rung runners from the 2,952 study evaluation runner ids, in any order: the ids sorted, positions
    `default_rng(9313).choice(2952, size=300, replace=False)`, the chosen ids sorted. Refuses anything but 2,952
    distinct ids of the study cohort's index range."""
    from src.simulation.race_day_record import COHORT_INDEX_RANGES   # one source of the study range

    ids = list(evaluation_ids)
    if len(ids) != STUDY_EVALUATION_SIZE or len(set(ids)) != len(ids):
        raise NotTheSubsample(f"the rung subsample is drawn from the {STUDY_EVALUATION_SIZE} distinct study "
                              f"evaluation runners, got {len(ids)} ids, {len(set(ids))} distinct")
    lo, hi = COHORT_INDEX_RANGES["study"]
    outside = [rid for rid in ids if pg.runner_index(rid) is None or not lo <= pg.runner_index(rid) <= hi]
    if outside:
        raise NotTheSubsample(f"{len(outside)} id(s) outside the study cohort's range {lo} to {hi}, e.g. "
                              f"{outside[:3]}")
    ordered = sorted(ids)
    positions = np.random.default_rng(SUBSAMPLE_SEED).choice(STUDY_EVALUATION_SIZE, size=SUBSAMPLE_SIZE,
                                                             replace=False)
    return tuple(sorted(ordered[int(i)] for i in positions))


def check_subsample(runner_ids: Sequence[str], evaluation_ids: Sequence[str]) -> Tuple[str, ...]:
    """The subsample, sorted, if `runner_ids` is exactly it (each once); else NotTheSubsample."""
    want = subsample_ids(evaluation_ids)
    got = list(runner_ids)
    if len(set(got)) != len(got) or tuple(sorted(got)) != want:
        missing = sorted(set(want) - set(got))
        extra = sorted(set(got) - set(want))
        raise NotTheSubsample(f"refused: the rungs run on the 300-runner subsample only; {len(got)} "
                              f"runners given, missing {missing[:3]}{'...' if len(missing) > 3 else ''}, others "
                              f"{extra[:3]}{'...' if len(extra) > 3 else ''}")
    return want


# ---------------------------------------------------------------------------
# The schedule form: one type per runner-week
# ---------------------------------------------------------------------------

def _check_picks(runner_id: str, picks: Sequence[str]) -> Tuple[str, ...]:
    picks = tuple(picks)
    if len(picks) != WEEKS:
        raise ValueError(f"{runner_id}: {WEEKS} weekly picks, got {len(picks)}")
    bad = [t for t in picks if t not in TYPES or t == REST]
    if bad:
        raise ValueError(f"{runner_id}: a pick is a non-rest session type of the vocabulary, got {bad}")
    return picks


@dataclass(frozen=True)
class RungSchedule:
    """A rung's per-runner schedule for one member: runner_id -> 20 types, one per week (the design's policy form).
    Rung 2's record; rung 3's base and continuation."""
    member: str
    picks: Mapping[str, Tuple[str, ...]] = field(compare=True)

    @classmethod
    def of(cls, member: str, picks: Mapping[str, Sequence[str]]) -> "RungSchedule":
        try:
            E.member_index(member)
        except E.RecordRefused as exc:
            raise ValueError(str(exc)) from exc
        checked = {str(rid): _check_picks(str(rid), p) for rid, p in sorted(picks.items())}
        return cls(member=member, picks=checked)

    @property
    def runner_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self.picks))

    def of_runner(self, runner_id: str) -> Tuple[str, ...]:
        if runner_id not in self.picks:
            raise ValueError(f"the {self.member} schedule holds no picks for {runner_id}")
        return self.picks[runner_id]

    def check_pools(self, pools: Mapping[str, Sequence[FrozenSet[str]]]) -> None:
        """Refuse a pick outside its runner-week's non-rest pool (pools: runner_id -> 20 pools)."""
        for rid in self.runner_ids:
            if rid not in pools:
                raise ValueError(f"no pools for {rid}")
            for w, (t, pool) in enumerate(zip(self.picks[rid], pools[rid]), start=1):
                if t not in pool:
                    raise ValueError(f"{rid} week {w}: pick {t!r} is not in the runner-week's pool {sorted(pool)}")

    def as_dict(self) -> Dict[str, List[str]]:
        return {rid: list(self.picks[rid]) for rid in self.runner_ids}

    @property
    def sha256(self) -> str:
        """sha256 of the canonical JSON [member, [[runner_id, [20 types]], ...]] (no spaces, ASCII)."""
        return TB._sha256([self.member, [[rid, list(self.picks[rid])] for rid in self.runner_ids]])


def start_picks(profile, schedule: TB.Schedule) -> Tuple[str, ...]:
    """rung 2's start for a runner is its picks under the member's searched type_blind schedule."""
    return tuple(TB.pick_type(schedule.ranking(w), TB.pool_types(profile, w)) for w in range(1, WEEKS + 1))


# ---------------------------------------------------------------------------
# Rung 2: the coordinate search over one runner's schedule, on a supplied objective
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpenLoopStep:
    sweep: int
    week: int
    alternatives: Tuple[str, ...]
    accepted: Optional[str]
    resolved_by: Optional[str]
    value: float


@dataclass(frozen=True)
class OpenLoopResult:
    picks: Tuple[str, ...]
    value: float
    start: Tuple[str, ...]
    steps: Tuple[OpenLoopStep, ...]
    evaluations: int                     # objective calls: every value() and every commit()


def search_open_loop(pools: Sequence[FrozenSet[str]], start: Sequence[str], objective, *,
                     sweeps: int = SWEEPS) -> OpenLoopResult:
    """Rung 2's search for one runner (module docstring). `pools[w - 1]` is week w's non-rest pool types; `start` is
    a pick per week from its pool. Minimizes. The objective is deterministic in the picks (common random numbers)."""
    if sweeps != SWEEPS:
        raise ValueError(f"exactly {SWEEPS} sweeps, not {sweeps}")
    pools = [frozenset(p) for p in pools]
    if len(pools) != WEEKS or any(REST in p or not p for p in pools):
        raise ValueError(f"{WEEKS} non-empty non-rest pools, one per week")
    current = _check_picks("start", start)
    off = [(w, t) for w, (t, p) in enumerate(zip(current, pools), start=1) if t not in p]
    if off:
        raise ValueError(f"the start's picks are outside their pools at (week, type) {off}")
    value = float(objective.commit(current))
    evaluations = 1
    steps: List[OpenLoopStep] = []
    for sweep in range(1, sweeps + 1):
        for week in range(1, WEEKS + 1):
            alternatives = tuple(t for t in TYPES if t in pools[week - 1] and t != current[week - 1])
            values = {}
            for t in alternatives:
                values[t] = float(objective.value(current[:week - 1] + (t,) + current[week:]))
                evaluations += 1
            accepted, resolved_by = None, None
            if values:
                best = min(values.values())
                if best < value:                                       # strictly lower
                    tied = [t for t in alternatives if values[t] == best]
                    accepted = tied[0]                                 # alternatives are in the type order
                    resolved_by = ("the one best challenger" if len(tied) == 1 else
                                   f"a tie among {tied}: the lower index in the type order")
                    new = current[:week - 1] + (accepted,) + current[week:]
                    committed = float(objective.commit(new))
                    evaluations += 1
                    if committed != best:
                        raise RuntimeError(f"week {week}: the objective committed {committed!r} for the schedule "
                                           f"it valued at {best!r}; an incremental evaluation must be exact (T3)")
                    current, value = new, best
            steps.append(OpenLoopStep(sweep=sweep, week=week, alternatives=alternatives, accepted=accepted,
                                      resolved_by=resolved_by, value=value))
    return OpenLoopResult(picks=current, value=value, start=tuple(start), steps=tuple(steps),
                          evaluations=evaluations)


# ---------------------------------------------------------------------------
# Rung 3: the decision at one week start, over a value table
# ---------------------------------------------------------------------------

def decide_closed_loop(candidates: Sequence[str], values: Mapping[str, float],
                       rung2_pick: str) -> Tuple[str, str]:
    """(pick, how it was resolved): the candidate with the lowest mean rollout value; ties go to rung 2's own pick,
    then to the lower index in the type order. `candidates` is every type of the runner-week's pool, in
    the type order, rung 2's pick among them; `values` holds one finite value per candidate."""
    candidates = tuple(candidates)
    index = [TYPES.index(t) if t in TYPES and t != REST else None for t in candidates]
    if not candidates or None in index or index != sorted(set(index)):
        raise ValueError(f"the candidates are distinct non-rest types in the type order, got {candidates}")
    if rung2_pick not in candidates:
        raise ValueError(f"rung 2's pick {rung2_pick!r} is always a candidate, not in {candidates}")
    if set(values) != set(candidates) or not all(math.isfinite(float(values[t])) for t in candidates):
        raise ValueError(f"one finite value per candidate {candidates}, got {dict(values)}")
    best = min(float(values[t]) for t in candidates)
    tied = [t for t in candidates if float(values[t]) == best]
    if rung2_pick in tied:
        return rung2_pick, ("rung 2's pick, the lowest mean" if len(tied) == 1 else
                            f"a tie among {tied}: rung 2's pick")
    return tied[0], ("the lowest mean" if len(tied) == 1 else
                     f"a tie among {tied}, rung 2's pick not among them: the lower index in the type order")


def record_sha256(record: Mapping[str, object]) -> str:
    """sha256 of a record's canonical JSON (sorted keys, no spaces, ASCII)."""
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("utf-8")).hexdigest()
