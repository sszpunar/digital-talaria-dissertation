"""
type_blind: the universal fixed yardstick's policy and search. The driver, the two objectives and the per-member
record are in src/simulation/type_blind_simulation.py.

The specification
-----------------
- One ranking of the 12 session types per week (20 rankings), the same for every runner; a runner-week's pick
  is the first type in that week's ranking present in the runner's non-rest pool, stamped as the arms' picks are and
  validated by the shared load rules (`ConstraintLayer.validate`). The policy reads nothing about the runner
  but its pool: `pick` takes the week's ranking and the pool, nothing else.
- The search starts from `ACTIVITY_VOCAB`'s order, recorded by hash (`TYPE_ORDER_SHA256`); weeks 1 to 20, then a
  second sweep, exactly two, no early stop; at week w the candidate moves are "insert type t at position k" over the
  types present that week, skipping moves that change no pick; keep the challenger with the best objective (the
  lowest mean race-day pace for type_blind); accept it only if strictly better.
- Ties among equal challengers: the lower index in the type order first, then the lower k (move-to-top is k = 0).
  A challenger reached by two moves (two neighbors swapped: the upper moved down one, or the lower moved up one) is
  named by its lowest-k move.
- The search reads the practice cohort only, indices 3,000,000 to 3,000,299
  (`profile_generator.build_practice_profiles`), never the study cohort, its 48 training runners or the confirmatory
  cohort (`check_practice`).

Readings of the specification
-----------------------------
- "The types present that week": those in at least one practice runner's non-rest pool that week (the catalog's
  pools depend on the profile and week only, so they are known before any run).
- The move (t, k): within the order of the present types, t is removed and put at position k (0 = first); the
  present types are written back into the slots they held, so a type absent from every pool that week keeps its
  slot. Moves that give the same ranking are one challenger, valued once.
- "Move-to-top" is (t, 0); "the type order" is `ACTIVITY_VOCAB`'s.
- "Changes no pick": the week's pick is the same for every runner of the cohort as under the current ranking.

Checkpoints
-----------
`search(..., checkpoint=Checkpoint(...))` saves its state after the first value, after every challenger's value and
after every completed (sweep, week) step: the last step completed, the current schedule, its value, `evaluations`, the
steps so far, and the challenger values of the step in progress, in challenger order. A search started again with a
checkpoint whose header matches and whose body hash holds resumes where it stopped; before it resumes, the objective
value of the stored current schedule is computed again (not counted in `evaluations`) and must equal the stored value
exactly, else CheckpointCorrupt (possible corruption; the caller does not resume). A checkpoint that cannot be read,
whose header is another search's, or whose body does not match its sha256 is renamed aside (never deleted) and the
search starts from its beginning. The objective is deterministic in the schedule (CRN), so a resumed search makes the
same evaluations in the same order and its result is the uninterrupted one's. Without a checkpoint nothing changes.
The `Checkpoint` writes atomically: a temporary file in the same folder, flushed and fsynced, then renamed over the
last one. reference_rungs_simulation uses the same class for rung 2's per-runner checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog

WEEKS = 20
SWEEPS = 2
TYPES: Tuple[str, ...] = tuple(pg.ACTIVITY_VOCAB)   # the 12 session types, in the catalog's own order
REST = "rest"
MINIMIZE = "minimise"
MAXIMIZE = "maximise"


def _sha256(obj) -> str:
    """sha256 of the object's canonical JSON (no spaces, ASCII), the hash every schedule is recorded with."""
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


TYPE_ORDER_SHA256 = _sha256(list(TYPES))


class NotThePracticeCohort(ValueError):
    """A runner outside the practice cohort's declared indices was offered to the search or an objective."""


# ---------------------------------------------------------------------------
# The schedule
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Schedule:
    """20 rankings of the 12 types, week 1 first."""
    rankings: Tuple[Tuple[str, ...], ...]

    def __post_init__(self) -> None:
        if len(self.rankings) != WEEKS:
            raise ValueError(f"a schedule has {WEEKS} weekly rankings, not {len(self.rankings)}")
        for w, r in enumerate(self.rankings, start=1):
            if len(r) != len(TYPES) or sorted(r) != sorted(TYPES):
                raise ValueError(f"week {w}'s ranking is not an order of the 12 types: {r}")

    @classmethod
    def start(cls) -> "Schedule":
        """The start: every week's ranking is the catalog's own type order (ACTIVITY_VOCAB)."""
        return cls((TYPES,) * WEEKS)

    def ranking(self, week: int) -> Tuple[str, ...]:
        return self.rankings[week - 1]

    def with_week(self, week: int, ranking: Sequence[str]) -> "Schedule":
        out = list(self.rankings)
        out[week - 1] = tuple(ranking)
        return Schedule(tuple(out))

    def as_lists(self) -> List[List[str]]:
        return [list(r) for r in self.rankings]

    @property
    def sha256(self) -> str:
        return _sha256(self.as_lists())


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------

def _check_ranking(ranking: Sequence[str]) -> None:
    if len(ranking) != len(TYPES) or sorted(ranking) != sorted(TYPES):
        raise ValueError(f"not a ranking of the 12 types: {tuple(ranking)}")


def pick_type(ranking: Sequence[str], types: FrozenSet[str]) -> str:
    """The first type in `ranking` among `types` (a runner-week's non-rest pool types)."""
    _check_ranking(ranking)
    for t in ranking:
        if t != REST and t in types:
            return t
    raise ValueError(f"no non-rest type of the pool {sorted(types)} is in the ranking")


def pick(ranking: Sequence[str], pool: Sequence[dict]) -> dict:
    """A runner-week's pick: the pool's first candidate of the first ranked type present in its non-rest candidates.
    Reads the ranking and the pool's activity types only. Within a runner-week every candidate of a type carries the
    same RPE target (plan_catalog.build_plan_catalog: min(RPE_BY_ACTIVITY[type], the runner's ceiling)), and
    stamp_day reads only the pick's type and RPE target, so which of them is returned does not change the plan."""
    active = [c for c in pool if c["prescribed_activity_type"] != REST]
    chosen = pick_type(ranking, frozenset(c["prescribed_activity_type"] for c in active))
    return next(c for c in active if c["prescribed_activity_type"] == chosen)


def pool_types(profile, week: int) -> FrozenSet[str]:
    """The runner-week's non-rest pool types, as every driver forms the pool (build_plan_catalog, rest withheld)."""
    cat = build_plan_catalog(week, MARATHON_PHASE_SCHEDULE[week], profile)
    return frozenset(c["prescribed_activity_type"] for c in cat) - {REST}


def check_practice(profiles: Sequence) -> None:
    """Refuse anything but distinct runners of the practice cohort."""
    if not profiles:
        raise NotThePracticeCohort("no runners")
    ids = [p.runner_id for p in profiles]
    if len(set(ids)) != len(ids):
        raise NotThePracticeCohort("a runner is offered twice")
    outside = [rid for rid in ids if not pg.in_practice_range(pg.runner_index(rid))]
    if outside:
        raise NotThePracticeCohort(
            f"refused: {len(outside)} runner(s) outside the practice cohort (indices {pg.PRACTICE_FIRST_INDEX} to "
            f"{pg.PRACTICE_FIRST_INDEX + pg.PRACTICE_SIZE - 1}), e.g. {outside[:3]}; type_blind is never tuned on "
            f"the study cohort, its training runners or the confirmatory cohort")


# ---------------------------------------------------------------------------
# The move set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Move:
    """Insert `type` at `position` of the order of the types present that week (0 = first)."""
    type: str
    position: int


def moves(ranking: Sequence[str], present: FrozenSet[str]) -> List[Tuple[Move, Tuple[str, ...]]]:
    """Every (t, k) move over the present types, with the ranking it gives; the move that changes nothing is left out.
    Types are visited in the ranking's order, positions from 0."""
    _check_ranking(ranking)
    slots = [i for i, t in enumerate(ranking) if t in present and t != REST]
    sub = [ranking[i] for i in slots]
    out: List[Tuple[Move, Tuple[str, ...]]] = []
    for t in sub:
        others = [x for x in sub if x != t]
        for k in range(len(sub)):
            new_sub = others[:k] + [t] + others[k:]
            if new_sub == sub:
                continue
            new = list(ranking)
            for slot, x in zip(slots, new_sub):
                new[slot] = x
            out.append((Move(t, k), tuple(new)))
    return out


def week_picks(ranking: Sequence[str], pools: Sequence[FrozenSet[str]]) -> Tuple[str, ...]:
    """Each runner's pick in one week under `ranking`."""
    return tuple(pick_type(ranking, types) for types in pools)


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    """One visit: the week, how many moves were listed, how many changed no pick, how many distinct challengers were
    valued, and the move accepted (or None), with what settled a tie."""
    sweep: int
    week: int
    moves_listed: int
    moves_skipped: int
    challengers: int
    accepted: Optional[Tuple[Tuple[str, int], ...]]
    resolved_by: Optional[str]
    value: float
    ranking: Tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    schedule: Schedule
    value: float
    objective: str
    sense: str
    steps: Tuple[Step, ...]
    evaluations: int
    start_sha256: str
    type_order_sha256: str = TYPE_ORDER_SHA256
    runner_ids: Tuple[str, ...] = field(default=())


def _improves(sense: str, challenger: float, current: float) -> bool:
    """Strictly better: lower when minimized, higher when maximized. Equal is not an improvement."""
    if sense == MINIMIZE:
        return challenger < current
    if sense == MAXIMIZE:
        return challenger > current
    raise ValueError(f"an objective is minimized or maximized, not {sense!r}")


def _best(sense: str, values: Sequence[float]) -> float:
    return min(values) if sense == MINIMIZE else max(values)


def name_of(moves_reaching: Sequence[Move]) -> Move:
    """The move that names a challenger: its lowest-k move. A ranking is
    reached by two moves only when two neighbors are swapped, and those two moves have different k, so the name is
    unique. A challenger reachable by a move to the top is named by it."""
    return min(moves_reaching, key=lambda m: m.position)


def tie_key(move: Move) -> Tuple[int, int]:
    """The lower index in the type order first, then the lower k (move-to-top is k = 0)."""
    return TYPES.index(move.type), move.position


def _settle_tie(week: int, tied: Sequence[Tuple[str, ...]],
                reached_by: Dict[Tuple[str, ...], List[Move]]) -> Tuple[Tuple[str, ...], str]:
    """Among equal challengers, each named by its lowest-k move, the lower index
    in the type order first, then the lower k."""
    names = {r: name_of(reached_by[r]) for r in tied}
    chosen = min(tied, key=lambda r: tie_key(names[r]))
    return chosen, (f"tie rule: week {week}, a tie among "
                    f"{sorted((m.type, m.position) for m in names.values())}, each named by its lowest-k move; the "
                    f"lower index in the type order, then the lower k")


def _step_record(s: Step) -> dict:
    """A Step as the checkpoint holds it (type_blind_simulation.search_member's record form)."""
    return {"sweep": s.sweep, "week": s.week, "moves_listed": s.moves_listed, "moves_skipped": s.moves_skipped,
            "challengers": s.challengers, "accepted": [list(m) for m in s.accepted] if s.accepted else None,
            "resolved_by": s.resolved_by, "value": s.value, "ranking": list(s.ranking)}


def _step_of(d: dict) -> Step:
    accepted = tuple((str(t), int(k)) for t, k in d["accepted"]) if d["accepted"] is not None else None
    return Step(sweep=int(d["sweep"]), week=int(d["week"]), moves_listed=int(d["moves_listed"]),
                moves_skipped=int(d["moves_skipped"]), challengers=int(d["challengers"]), accepted=accepted,
                resolved_by=d["resolved_by"], value=float(d["value"]), ranking=tuple(d["ranking"]))


def search(profiles: Sequence, objective, *,
           pool_types_of: Callable[[object, int], FrozenSet[str]] = None,
           sweeps: int = SWEEPS, checkpoint: Optional["Checkpoint"] = None) -> SearchResult:
    """
    The coordinate search over one member's practice runners. `objective` has `name`, `sense` (MINIMIZE or MAXIMIZE)
    and `value(schedule) -> float`; it is deterministic in the schedule (the same draws for every schedule, CRN).
    `pool_types_of(profile, week)` gives a runner-week's non-rest pool types (default `pool_types`).
    `checkpoint`, if given, is saved and resumed from (module docstring, "Checkpoints"); None, no checkpoint.
    """
    check_practice(profiles)
    if sweeps != SWEEPS:
        raise ValueError(f"exactly {SWEEPS} sweeps, not {sweeps}")
    pool_types_of = pool_types if pool_types_of is None else pool_types_of
    pools = {w: tuple(frozenset(pool_types_of(p, w)) for p in profiles) for w in range(1, WEEKS + 1)}
    present = {w: frozenset().union(*pools[w]) for w in pools}
    sense = objective.sense
    _improves(sense, 0.0, 0.0)                                 # refuses an unknown sense before anything is valued
    current = Schedule.start()
    state = checkpoint.load() if checkpoint is not None else None
    done_at: Tuple[int, int] = (1, 0)                          # the last (sweep, week) completed
    partial: List[list] = []                                   # the step in progress's values so far
    if state is None:
        value = float(objective.value(current))
        evaluations = 1
        steps: List[Step] = []
    else:   # resume, after the stored current schedule's value is found again exactly
        try:
            current = Schedule(tuple(tuple(r) for r in state["schedule"]))
            value, evaluations = float(state["value"]), int(state["evaluations"])
            steps = [_step_of(d) for d in state["steps"]]
            done_at = (int(state["sweep"]), int(state["week"]))
            if state.get("partial") is not None:
                if (int(state["partial"]["sweep"]), int(state["partial"]["week"])) != _next_step(done_at):
                    raise ValueError("its step in progress is not the one after its last step")
                partial = [[tuple(r), float(v)] for r, v in state["partial"]["values"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorrupt(f"{checkpoint.path}: the body does not describe a search state ({exc})") from exc
        again = float(objective.value(current))                # not counted: the uninterrupted search made none
        if again != value:
            raise CheckpointCorrupt(f"{checkpoint.path}: the stored current schedule is valued {again!r} now and "
                                    f"{value!r} in the checkpoint; possible corruption, not resumed")
        checkpoint.log(f"checkpoint resumed after sweep {done_at[0]} week {done_at[1]}"
                       + (f" with {len(partial)} challenger values of the next step" if partial else "")
                       + f"; the current schedule's value checked again: equal")

    def save(values: Optional[Dict[Tuple[str, ...], float]] = None, at: Tuple[int, int] = None) -> None:
        if checkpoint is None:
            return
        # evaluations as of the last completed step: the step in progress's are counted again as it is replayed
        body = {"sweep": done_at[0], "week": done_at[1], "schedule": current.as_lists(), "value": value,
                "evaluations": evaluations - (len(values) if values else 0),
                "steps": [_step_record(s) for s in steps], "partial": None}
        if values:
            body["partial"] = {"sweep": at[0], "week": at[1], "values": [[list(r), v] for r, v in values.items()]}
        checkpoint.save(body)

    if state is None:
        save()
    for sweep in range(1, sweeps + 1):
        for week in range(1, WEEKS + 1):
            if (sweep, week) <= done_at:                       # completed before the checkpoint
                continue
            ranking = current.ranking(week)
            now = week_picks(ranking, pools[week])
            listed = moves(ranking, present[week])
            reached_by: Dict[Tuple[str, ...], List[Move]] = {}
            skipped = 0
            for move, new in listed:
                if week_picks(new, pools[week]) == now:
                    skipped += 1
                    continue
                reached_by.setdefault(new, []).append(move)
            values = {}
            for i, new in enumerate(reached_by):
                if i < len(partial):                           # valued before the checkpoint
                    if partial[i][0] != new:
                        raise CheckpointCorrupt(f"{checkpoint.path}: challenger {i + 1} of sweep {sweep} week {week} "
                                                f"is not this step's; possible corruption, not resumed")
                    values[new] = partial[i][1]
                else:
                    values[new] = float(objective.value(current.with_week(week, new)))
                evaluations += 1
                if i >= len(partial):
                    save(values, (sweep, week))
            partial = []
            accepted, resolved_by = None, None
            if values:
                best = _best(sense, list(values.values()))
                if _improves(sense, best, value):
                    tied = [r for r, v in values.items() if v == best]
                    if len(tied) == 1:
                        chosen, resolved_by = tied[0], "the one best challenger"
                    else:
                        chosen, resolved_by = _settle_tie(week, tied, reached_by)
                    accepted = tuple((m.type, m.position) for m in reached_by[chosen])
                    current, value = current.with_week(week, chosen), best
            steps.append(Step(sweep=sweep, week=week, moves_listed=len(listed), moves_skipped=skipped,
                              challengers=len(reached_by), accepted=accepted, resolved_by=resolved_by,
                              value=value, ranking=current.ranking(week)))
            done_at = (sweep, week)
            save()
    return SearchResult(schedule=current, value=value, objective=objective.name, sense=sense, steps=tuple(steps),
                        evaluations=evaluations, start_sha256=Schedule.start().sha256,
                        runner_ids=tuple(p.runner_id for p in profiles))


def _next_step(done_at: Tuple[int, int]) -> Tuple[int, int]:
    sweep, week = done_at
    return (sweep, week + 1) if week < WEEKS else (sweep + 1, 1)


# ---------------------------------------------------------------------------
# Checkpoints (module docstring)
# ---------------------------------------------------------------------------

CHECKPOINT_SCHEMA = "talaria-search-checkpoint"
CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_FILE = "checkpoint.json"


class CheckpointCorrupt(RuntimeError):
    """A checkpoint whose header and body hash hold disagrees with what the search finds again (a value, a challenger):
    possible corruption. The search does not resume; the caller reports it (study_orchestrator.EXIT_CORRUPTION)."""


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


class Checkpoint:
    """One search's checkpoint file in `directory` (CHECKPOINT_FILE): {"header", "body", "body_sha256"}. The header
    names the search (the caller's fields, with the schema and version); a file with another header, an unreadable
    one, or one whose body does not hash to body_sha256 is renamed aside and not used. `log` takes each message."""

    def __init__(self, directory: str, header: Dict[str, object], log: Callable[[str], None] = None):
        self.directory = directory
        self.path = os.path.join(directory, CHECKPOINT_FILE)
        full = {"schema": CHECKPOINT_SCHEMA, "schema_version": CHECKPOINT_SCHEMA_VERSION, **header}
        self.header = json.loads(_canonical(full).decode("utf-8"))   # as it reads back from the file
        self._log = log if log is not None else (lambda message: print(message, flush=True))
        self.saves = 0

    def log(self, message: str) -> None:
        self._log(f"[checkpoint {self.path}] {message}")

    def load(self) -> Optional[dict]:
        """The body, or None (no file, or a file refused and moved aside)."""
        if not os.path.exists(self.path):
            return None
        problem = None
        try:
            with open(self.path, "rb") as f:
                doc = json.loads(f.read().decode("utf-8"))
            if not isinstance(doc, dict) or set(doc) != {"header", "body", "body_sha256"}:
                problem = "it is not a checkpoint record"
            elif doc["header"] != self.header:
                keys = sorted(k for k in set(doc["header"]) | set(self.header)
                              if doc["header"].get(k) != self.header.get(k)) if isinstance(doc["header"], dict) else []
                problem = f"its header is not this search's (differs at {keys})"
            elif hashlib.sha256(_canonical(doc["body"])).hexdigest() != doc["body_sha256"]:
                problem = "its body does not match its sha256"
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            problem = f"it cannot be read ({type(exc).__name__}: {exc})"
        if problem is not None:
            aside = self._move_aside()
            self.log(f"refused: {problem}; moved aside to {aside}; the search starts from its beginning")
            return None
        self.log("loaded")
        return doc["body"]

    def _move_aside(self) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%S")
        aside, n = f"{self.path}.refused-{stamp}", 1
        while os.path.exists(aside):
            n += 1
            aside = f"{self.path}.refused-{stamp}-{n}"
        _replace_retrying(self.path, aside)
        return aside

    def save(self, body: Dict[str, object]) -> None:
        """Write atomically: a temporary file in the same folder, flushed and fsynced, then renamed over the file."""
        os.makedirs(self.directory, exist_ok=True)
        data = (json.dumps({"header": self.header, "body": body, "body_sha256": hashlib.sha256(_canonical(body))
                            .hexdigest()}, sort_keys=True, indent=1) + "\n").encode("utf-8")
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _replace_retrying(tmp, self.path)
        self.saves += 1


def _replace_retrying(src: str, dst: str) -> None:
    """os.replace, retried while a scanner holds a file for a moment (as study_orchestrator._replace)."""
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)
