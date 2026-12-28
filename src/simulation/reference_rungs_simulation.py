"""
reference_rungs_simulation.py
-----------------------------
Digital Talaria - the reference rungs' drivers and entry points.
The rules are in src/simulation/reference_rungs.py.

The drivers
    OpenLoopSimulation (rung 2, `ceiling-open`) and ClosedLoopSimulation (rung 3, `ceiling-closed`) are the oracle's
    driver (src/simulation/oracle_simulation.py) with `_select_plan` overridden and nothing else, as TypeBlindSimulation
    is: the week loop, the pool (rest withheld), stamp_day, the shared load rules (ConstraintLayer.validate)
    and the day loop are inherited, not copied. `simulate` is the oracle's: the 20 weeks, then the
    race-day and panel files through race_day_record.write, then the evaluation and exports. They train nothing and
    take no training seed: a reference's replicate seed names its pair (race_day_record.seed_pair_of). Each refuses a
    schedule of another member, a confirmatory store and, in prepare(), any runner set but the 300-runner
    subsample (reference_rungs.check_subsample).

The week-start state (incremental evaluation)
    A runner's state at a week start is its SimulatedPhysiology, forked (`fork()`, a deep copy with its make-up carry
    and morning record), and the five per-runner harness fields the week loop reads and writes (HARNESS_FIELDS,
    `oracle_simulation.py`, OracleSimulation.__init__ and _run_week). `capture` takes it; `restore` places a fork of
    it in a driver's PhysiologyCohort (`_by_runner`) and sets the fields. No physiology file is changed for it.

Common random numbers
    Every per-day draw is keyed on (replicate seed, runner, week, day), so a rollout or a
    search evaluation started at week w under a seed meets the draws a block under that seed meets from week w on.
    seeding.replicate_seed restores the three simulator seeds on exit and reseeds the global generators without
    restoring them; a rollout nested in a realized run is safe while no global generator is drawn on the day path.
    tests/test_reference_rungs_drivers.py (T5) pins that, and that the realized run is unchanged by rollouts.

Search and rollout plays write no log
    The week loop never reads the store (it only appends), so a search evaluation or a rollout plays into NullStore,
    which keeps nothing (T4 pins that the read is the one a log store gives). The realized runs keep the log store:
    race_day_record.write reads it for the panel file. Search and rollout drivers carry their own action-audit labels
    (SEARCH_LABEL, ROLLOUT_LABEL), so the committed run's audit file holds the committed run only.

The entry points
    `search_member` (rung 2's search for one member, on the subsample, from the member's searched type_blind schedule,
    at OPEN_LOOP_SEEDS) and `run_member` (one rung's realized run at one replicate seed).
    Neither takes draws: they read the declared constants.

Checkpoints
    `search_member(..., checkpoint_dir=...)` saves, after each runner's search, every runner's result so far
    (type_blind.Checkpoint: the same header form, atomic write, refusal and move-aside). On a start with a checkpoint
    whose header (rung, member, the subsample's profiles' sha256, the draws, the floor schedule's sha256, the code's
    sha256) and body hash hold, the runners done are taken from it; the last one's value is found again first by a
    fresh objective (`recheck_runner`: the committed picks played from week 1; the incremental objective is exact,
    reference_rungs.search_open_loop refuses otherwise) and must equal the stored value exactly, else
    type_blind.CheckpointCorrupt. Each runner's search depends on that runner, the floor and the draws only, so the
    record is the uninterrupted one's.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from src.data_gen import log_provenance
from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.evaluation import estimand as E
from src.simulation import race_day_record
from src.simulation import reference_rungs as RR
from src.simulation import run_stores
from src.simulation import run_world
from src.simulation import runner_physiology as rp
from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as TBS
from src.simulation.oracle_simulation import OracleSimulation
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed

SIMULATION_WEEKS = RR.WEEKS
DIRECTORIES = {RR.OPEN: "ceiling_open", RR.CLOSED: "ceiling_closed"}
SEARCH_LABEL = "ceiling-open-search"          # the action-audit label of rung 2's search plays
ROLLOUT_LABEL = "ceiling-closed-rollout"      # the action-audit label of rung 3's rollouts
# The per-runner fields OracleSimulation's week loop reads and writes, in OracleSimulation.__init__'s order
HARNESS_FIELDS: Tuple[str, ...] = ("_prev_actual", "_prev_prescribed", "_prev_adherence", "_last_distance",
                                   "_injury_flags")
SCHEDULE_SCHEMA = "talaria-reference-rung-schedule"
SCHEDULE_SCHEMA_VERSION = 1


class NullStore:
    """The store a search evaluation or a rollout plays into: it keeps nothing (the week loop only appends)."""

    log_dir = None

    def append(self, log) -> None:
        return None

    def append_many(self, logs) -> None:
        return None

    @contextlib.contextmanager
    def buffered(self):
        yield self

    def flush(self) -> None:
        return None

    def clear_runner(self, runner_id: str) -> None:
        return None

    def clear_all(self) -> None:
        return None

    def load_runner(self, runner_id: str) -> list:
        return []

    def load_all_runners(self) -> dict:
        return {}


def _refuse_confirmatory(stores, where: str) -> None:
    """The rungs run on the study cohort's 300-runner subsample only."""
    if stores is not None and getattr(stores, "cohort", None) != run_stores.STUDY:
        raise run_stores.RunStoresRefused(
            f"refused: {where} on a {getattr(stores, 'cohort', None)!r} store. The reference rungs run on the study "
            f"cohort's 300-runner subsample only; a confirmatory run of a rung is refused permanently")


# ---------------------------------------------------------------------------
# The drivers
# ---------------------------------------------------------------------------

class _RungDriver(OracleSimulation):
    """The oracle's driver, run as one rung for one member's schedule (module docstring)."""

    RUNG = ""

    def __init__(self, schedule: RR.RungSchedule, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C, *, log_dir: Optional[str] = None,
                 eval_dir: Optional[str] = None, store=None, label: Optional[str] = None):
        if not isinstance(schedule, RR.RungSchedule):
            raise TypeError("a rung driver runs a reference_rungs.RungSchedule")
        # checked before anything is built (the stores create their directories)
        self._run_as = (run_world.World(world).value, run_world.optimum(central_optimum_au_per_day))
        self._check_member(schedule)
        where = DIRECTORIES[self.RUNG]
        self.LOG_DIR = log_dir if log_dir is not None else os.path.join("data", where, "logs")
        self.EVAL_DIR = eval_dir if eval_dir is not None else os.path.join("data", where, "evaluation")
        self.TITLE = self.RUNG
        self.RACE_DAY_ARM = self.RUNG
        self.label = label if label is not None else self.RUNG     # the action audit's recorder (action_audit)
        self._schedule = schedule
        self._picks: Dict[str, Tuple[str, ...]] = {}
        super().__init__(world=world, central_optimum_au_per_day=central_optimum_au_per_day)
        if store is not None:
            self.store = store

    def _check_member(self, schedule: RR.RungSchedule) -> None:
        member = E.member_of(*self._run_as)
        if member is None or member != schedule.member:
            raise ValueError(f"refused: the schedule is {schedule.member}'s, and this run is world {self._run_as[0]}, "
                             f"C {self._run_as[1]!r} (member {member}); the rungs are searched and run per member")

    @property
    def schedule(self) -> RR.RungSchedule:
        return self._schedule

    @schedule.setter
    def schedule(self, value: RR.RungSchedule) -> None:
        if not isinstance(value, RR.RungSchedule):
            raise TypeError("a rung driver runs a reference_rungs.RungSchedule")
        self._check_member(value)
        self._schedule = value
        self._picks = {}

    def picks_of(self, runner_id: str) -> Tuple[str, ...]:
        """The runner's 20 picks: set_picks's, else the schedule's."""
        picks = self._picks.get(runner_id)
        return picks if picks is not None else self._schedule.of_runner(runner_id)

    def prepare(self, stores=None):
        """The oracle's prepare (load and split the cohort, the split log), refusing a confirmatory store first;
        then the runners are the 300-runner subsample, exactly, and every pick is in its runner-week's
        pool."""
        _refuse_confirmatory(stores, f"{self.RUNG}'s driver")
        super().prepare(stores)
        keep = set(RR.check_subsample(self._schedule.runner_ids, [p.runner_id for p in self._simulation]))
        self._simulation = [p for p in self._simulation if p.runner_id in keep]
        self._schedule.check_pools({p.runner_id: [RR.pool_types(p, w) for w in range(1, SIMULATION_WEEKS + 1)]
                                    for p in self._simulation})

    @staticmethod
    def _of_type(pool: Sequence[dict], week: int, runner_id: str, t: str) -> dict:
        """The pool's first candidate of type t (type_blind.pick's reading: within a runner-week every candidate of a
        type carries the same RPE target, and stamp_day reads only the type and the RPE target)."""
        for c in pool:
            if c["prescribed_activity_type"] == t:
                return c
        raise ValueError(f"{runner_id} week {week}: pick {t!r} is not in the runner-week's pool "
                         f"{sorted({c['prescribed_activity_type'] for c in pool})}")


class OpenLoopSimulation(_RungDriver):
    """Rung 2, `ceiling-open`: each runner-week's pick is its schedule's, fixed at block start."""

    RUNG = RR.OPEN

    def _select_plan(self, p, week, phase, candidates, pool, wearable):
        """The runner's week-`week` pick from the pool. phase, candidates and wearable are not read."""
        return self._of_type(pool, week, p.runner_id, self.picks_of(p.runner_id)[week - 1]), None


class ClosedLoopSimulation(_RungDriver):
    """Rung 3, `ceiling-closed`: each runner-week's pick is decided at the week start of the realized run by rollout,
    with the schedule (rung 2's searched picks) as the base and the continuation. `draws` are its own K = 8
    replicate seeds: CLOSED_LOOP_SEEDS in the study run (`realized_driver`), stand-ins in the tests. The rollouts
    play in a second driver that keeps no log (NullStore) and records under its own audit label; the realized run's
    state is forked, never changed, by them. `decisions` holds each runner-week's decision and how it was resolved;
    `rollouts` and `rollout_runner_weeks` count the plays."""

    RUNG = RR.CLOSED

    def __init__(self, schedule: RR.RungSchedule, draws: Sequence[int], world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C, *, log_dir: Optional[str] = None,
                 eval_dir: Optional[str] = None, store=None, label: Optional[str] = None):
        self.draws = RR.check_draws(draws, RR.CLOSED)
        super().__init__(schedule, world, central_optimum_au_per_day, log_dir=log_dir, eval_dir=eval_dir,
                         store=store, label=label)
        self._rollout = OpenLoopSimulation(schedule, world, central_optimum_au_per_day, log_dir=self.LOG_DIR,
                                           eval_dir=self.EVAL_DIR, store=NullStore(), label=ROLLOUT_LABEL)
        begin(self._rollout, [])
        self.decisions: Dict[Tuple[str, int], Tuple[str, str]] = {}
        self.rollouts = 0
        self.rollout_runner_weeks = 0

    def _select_plan(self, p, week, phase, candidates, pool, wearable):
        """The decision at this week start: every type of the runner-week's pool, rung 2's pick among them, rolled out
        to race day on each of the K draws from a fork of the runner's state now, continuing with rung 2's picks; the
        lowest mean wins, ties to rung 2's pick, then the type order (reference_rungs.decide_closed_loop). Reads the
        runner's true state and rung 2's schedule; phase, candidates and wearable (this week's realized reading) are
        not read."""
        base = self.picks_of(p.runner_id)
        present = {c["prescribed_activity_type"] for c in pool}
        types = tuple(t for t in RR.TYPES if t in present and t != RR.REST)
        values = rollout_table(self, p, week, base, types, self.draws, self._rollout)
        chosen, resolved_by = RR.decide_closed_loop(types, values, base[week - 1])
        self.decisions[(p.runner_id, week)] = (chosen, resolved_by)
        self.rollouts += len(types) * len(self.draws)
        self.rollout_runner_weeks += len(types) * len(self.draws) * (SIMULATION_WEEKS + 1 - week)
        return self._of_type(pool, week, p.runner_id, chosen), None


# ---------------------------------------------------------------------------
# The week-start state, plays and the read
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WeekStartState:
    """A runner at a week start: its physiology, forked, and HARNESS_FIELDS's values, in that order."""
    physiology: rp.SimulatedPhysiology
    fields: Tuple[object, ...]


def begin(driver: _RungDriver, profiles: Sequence) -> None:
    """What OracleSimulation.simulate does before week 1: a fresh PhysiologyCohort in the driver's world and C, the
    log store labeled (not a NullStore), and each runner's harness fields at their week-1 values (a test pins that a
    play from here is the driver's own simulate)."""
    driver._physiology = PhysiologyCohort(world=run_world.world_of(driver),
                                          central_optimum_au_per_day=run_world.optimum_of(driver))
    if not isinstance(driver.store, NullStore):
        run_world.label_store(driver.store.log_dir, driver._physiology.world,
                              driver._physiology.central_optimum_au_per_day)
    for p in profiles:
        driver._prev_actual[p.runner_id] = p.weekly_mileage_baseline_mi
        driver._prev_prescribed[p.runner_id] = p.weekly_mileage_baseline_mi
        driver._prev_adherence[p.runner_id] = 1.0
        driver._last_distance[p.runner_id] = 0.0
        driver._injury_flags[p.runner_id] = False


def capture(driver: _RungDriver, p) -> WeekStartState:
    """The runner's state now (at a week start): a fork of its physiology and its harness fields."""
    return WeekStartState(physiology=driver._physiology.of(p).fork(),
                          fields=tuple(getattr(driver, name)[p.runner_id] for name in HARNESS_FIELDS))


def restore(driver: _RungDriver, p, state: WeekStartState) -> None:
    """Put the runner in `state`: a fork of its physiology placed in the driver's cohort, and its harness fields."""
    driver._physiology._by_runner[p.runner_id] = state.physiology.fork()
    for name, value in zip(HARNESS_FIELDS, state.fields):
        getattr(driver, name)[p.runner_id] = value


def set_picks(driver: _RungDriver, p, picks: Sequence[str]) -> None:
    """The runner's 20 picks for the driver's next plays (a search candidate, or a rollout's)."""
    driver._picks[p.runner_id] = RR._check_picks(p.runner_id, picks)


def play(driver: _RungDriver, p, first_week: int, seed: Optional[int], last_week: int = SIMULATION_WEEKS) -> None:
    """Weeks first_week to last_week of one runner, under one replicate seed, through the driver's week loop."""
    with replicate_seed(seed), driver.store.buffered():
        for week in range(first_week, last_week + 1):
            driver._run_week([p], week, MARATHON_PHASE_SCHEDULE[week])


def read(driver: _RungDriver, p) -> float:
    """The runner's race-day pace, s/mi, after week 20: race_day_record.runner_row, then the race-day pace with the filed floor (the read
    type_blind's objective uses)."""
    row = race_day_record.runner_row(driver._physiology.of(p), p)
    return E.race_day_pace(row.raceday_performance, row.vdot0)   # s/mi


def rollout_table(driver: _RungDriver, p, week: int, base: Sequence[str], types: Sequence[str],
                  draws: Sequence[int], roll: _RungDriver) -> Dict[str, float]:
    """Rung 3's value table at the start of `week`: for each candidate type and each draw, a fork of the
    runner's state in `driver` (not changed) is played in `roll` with the candidate at `week` and `base` (rung 2's
    picks) after it, to race day, under that draw's seed, and read; each type's value is its mean over the draws."""
    state = capture(driver, p)
    base = tuple(base)
    values: Dict[str, float] = {}
    for t in types:
        set_picks(roll, p, base[:week - 1] + (t,) + base[week:])
        paces: List[float] = []
        for seed in draws:
            restore(roll, p, state)
            play(roll, p, week, seed)
            paces.append(read(roll, p))
        values[t] = math.fsum(paces) / len(paces)
    return values


# ---------------------------------------------------------------------------
# Rung 2's objective: one runner, K draws, incremental
# ---------------------------------------------------------------------------

class OpenLoopObjective:
    """The mean race-day pace of one runner over the K draws for a candidate schedule. Incremental:
    under the committed schedule, each draw's state at every week start is kept, and a candidate is played
    from the first week where it differs; `commit` makes a schedule current and replaces the kept states from there.
    `incremental=False` plays every candidate from week 1 (T3's comparator). `store="log"` plays into a log store
    (T4's comparator; it is cleared before each draw's play). `runner_weeks` counts the weeks played."""

    def __init__(self, profile, member: str, draws: Sequence[int], *, incremental: bool = True,
                 store: str = "null", workdir: Optional[str] = None):
        if store not in ("null", "log"):
            raise ValueError(f"store is 'null' or 'log', not {store!r}")
        self.profile = profile
        self.member = member
        self.draws = RR.check_draws(draws, RR.OPEN)
        self.incremental = bool(incremental)
        world, c = E.member_world_and_c(member)
        self.workdir = workdir if workdir is not None else tempfile.mkdtemp(prefix="ceiling_open_")
        self.driver = OpenLoopSimulation(RR.RungSchedule.of(member, {}), world, c,
                                         log_dir=os.path.join(self.workdir, "logs"),
                                         eval_dir=os.path.join(self.workdir, "evaluation"),
                                         store=NullStore() if store == "null" else None, label=SEARCH_LABEL)
        begin(self.driver, [profile])
        self._initial = capture(self.driver, profile)
        self._states: List[List[Optional[WeekStartState]]] = [[None] * SIMULATION_WEEKS for _ in self.draws]
        self._committed: Optional[Tuple[str, ...]] = None
        self._value: Optional[float] = None
        self.runner_weeks = 0

    def _first_week(self, picks: Tuple[str, ...]) -> Optional[int]:
        if not self.incremental or self._committed is None:
            return 1
        for week, (a, b) in enumerate(zip(picks, self._committed), start=1):
            if a != b:
                return week
        return None                                                     # the committed schedule itself

    def _play_draw(self, k: int, seed: int, first: int, keep: bool) -> float:
        p, driver = self.profile, self.driver
        if not self.incremental:
            begin(driver, [p])
        elif first == 1:
            restore(driver, p, self._initial)
        else:
            restore(driver, p, self._states[k][first - 1])
        driver.store.clear_all()
        with replicate_seed(seed), driver.store.buffered():
            for week in range(first, SIMULATION_WEEKS + 1):
                if keep:
                    self._states[k][week - 1] = capture(driver, p)
                driver._run_week([p], week, MARATHON_PHASE_SCHEDULE[week])
        self.runner_weeks += SIMULATION_WEEKS + 1 - first
        return read(driver, p)

    def _mean(self, picks: Sequence[str], keep: bool) -> Tuple[Tuple[str, ...], Optional[float]]:
        picks = RR._check_picks(self.profile.runner_id, picks)
        first = self._first_week(picks)
        if first is None:
            return picks, None
        set_picks(self.driver, self.profile, picks)
        paces = [self._play_draw(k, seed, first, keep) for k, seed in enumerate(self.draws)]
        return picks, math.fsum(paces) / len(paces)

    def value(self, picks: Sequence[str]) -> float:
        picks, v = self._mean(picks, keep=False)
        return self._value if v is None else v

    def commit(self, picks: Sequence[str]) -> float:
        picks, v = self._mean(picks, keep=self.incremental)
        if v is not None:
            self._committed, self._value = picks, v
        return self._value


def search_runner(profile, member: str, start: Sequence[str], draws: Sequence[int], *,
                  workdir: Optional[str] = None) -> RR.OpenLoopResult:
    """Rung 2's search for one runner (reference_rungs.search_open_loop), on the incremental, log-free objective."""
    pools = [RR.pool_types(profile, w) for w in range(1, SIMULATION_WEEKS + 1)]
    objective = OpenLoopObjective(profile, member, draws, incremental=True, store="null", workdir=workdir)
    return RR.search_open_loop(pools, start, objective)


# ---------------------------------------------------------------------------
# Schedule records
# ---------------------------------------------------------------------------

def schedule_record(schedule: RR.RungSchedule, **extra: object) -> Dict[str, object]:
    """A rung schedule as a record: the member, the picks and their hash, and anything the caller adds."""
    return {"schema": SCHEDULE_SCHEMA, "schema_version": SCHEDULE_SCHEMA_VERSION, "member": schedule.member,
            "member_index": E.member_index(schedule.member), "picks": schedule.as_dict(),
            "schedule_sha256": schedule.sha256, **extra}


def write_schedule(path: str, record: Mapping[str, object]) -> str:
    """Write a record as JSON (sorted keys, indent 2, LF) and return the file's sha256; refuses a record whose picks
    do not match their hash."""
    schedule = RR.RungSchedule.of(str(record["member"]), dict(record["picks"]))
    if schedule.sha256 != record["schedule_sha256"]:
        raise ValueError("the record's picks do not match its schedule hash")
    data = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def read_schedule(path: str) -> RR.RungSchedule:
    """A written record's schedule, refused unless it is a rung schedule record whose picks match their hash."""
    with open(path, "r", encoding="utf-8") as f:
        record = json.load(f)
    if (record.get("schema"), record.get("schema_version")) != (SCHEDULE_SCHEMA, SCHEDULE_SCHEMA_VERSION):
        raise ValueError(f"{path}: not a reference rung schedule record")
    schedule = RR.RungSchedule.of(record["member"], record["picks"])
    if schedule.sha256 != record["schedule_sha256"]:
        raise ValueError(f"{path}: the picks do not match the recorded schedule hash")
    return schedule


# ---------------------------------------------------------------------------
# The entry points
# ---------------------------------------------------------------------------

def recheck_runner(profile, member: str, picks: Sequence[str], draws: Sequence[int], *,
                   workdir: Optional[str] = None) -> float:
    """The value of one runner's committed picks, played from week 1 by a fresh objective (the resume check of
    rung 2's checkpoint)."""
    objective = OpenLoopObjective(profile, member, draws, incremental=True, store="null", workdir=workdir)
    return float(objective.commit(picks))


def _result_record(r: RR.OpenLoopResult) -> dict:
    return {"picks": list(r.picks), "value": r.value, "start": list(r.start), "evaluations": r.evaluations,
            "steps": [{"sweep": s.sweep, "week": s.week, "alternatives": list(s.alternatives), "accepted": s.accepted,
                       "resolved_by": s.resolved_by, "value": s.value} for s in r.steps]}


def _result_of(d: dict) -> RR.OpenLoopResult:
    return RR.OpenLoopResult(
        picks=tuple(d["picks"]), value=float(d["value"]), start=tuple(d["start"]), evaluations=int(d["evaluations"]),
        steps=tuple(RR.OpenLoopStep(sweep=int(s["sweep"]), week=int(s["week"]), alternatives=tuple(s["alternatives"]),
                                    accepted=s["accepted"], resolved_by=s["resolved_by"], value=float(s["value"]))
                    for s in d["steps"]))


def checkpoint_header(member: str, floor: TBS.ScheduleRecord, profiles: Sequence, draws: Sequence[int]) -> dict:
    """What names one member's rung 2 search in its checkpoint (type_blind.Checkpoint)."""
    return {"search": "reference_rungs_simulation.search_member", "rung": RR.OPEN, "member": member,
            "floor_schedule_sha256": floor.schedule.sha256,
            "profiles_sha256": log_provenance.profiles_sha256(profiles), "draws": list(draws),
            "code_sha256": log_provenance.generator_sha256(__file__)}


def _search_runners(member: str, floor: TBS.ScheduleRecord, profiles: Sequence, *,
                    workdir: Optional[str] = None, checkpoint_dir: Optional[str] = None) -> Dict[str, object]:
    """Rung 2's search for each runner, from its picks under the member's type_blind schedule, at the declared
    OPEN_LOOP_SEEDS; the record, with the schedule's hash and each runner's steps.
    checkpoint_dir, if given, holds the checkpoint saved after each runner (module docstring)."""
    if not isinstance(floor, TBS.ScheduleRecord) or floor.arm != RR.FLOOR or floor.member != member:
        raise ValueError(f"rung 2 starts from {member}'s searched {RR.FLOOR} schedule")
    draws = RR.check_draws(RR.OPEN_LOOP_SEEDS, RR.OPEN)
    results: Dict[str, RR.OpenLoopResult] = {}
    ordered = sorted(profiles, key=lambda q: q.runner_id)
    checkpoint = None if checkpoint_dir is None else TB.Checkpoint(
        checkpoint_dir, checkpoint_header(member, floor, ordered, draws))
    state = checkpoint.load() if checkpoint is not None else None
    if state is not None:   # resume, after the last runner's value is found again exactly
        try:
            done = [(str(rid), _result_of(d)) for rid, d in state["runners"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise TB.CheckpointCorrupt(f"{checkpoint.path}: the body does not describe rung 2's runners ({exc})") from exc
        if [rid for rid, _ in done] != [p.runner_id for p in ordered[:len(done)]]:
            raise TB.CheckpointCorrupt(f"{checkpoint.path}: its runners are not the first {len(done)} of this search's "
                                       f"order; possible corruption, not resumed")
        results.update(done)
        if done:
            last_id, last = done[-1]
            again = recheck_runner(ordered[len(done) - 1], member, last.picks, draws, workdir=workdir)
            if again != last.value:
                raise TB.CheckpointCorrupt(f"{checkpoint.path}: runner {last_id}'s picks are valued {again!r} now and "
                                           f"{last.value!r} in the checkpoint; possible corruption, not resumed")
        checkpoint.log(f"checkpoint resumed after {len(done)} of {len(ordered)} runners; the last runner's value "
                       f"checked again: equal")
    for p in ordered:
        if p.runner_id in results:   # searched before the checkpoint
            continue
        results[p.runner_id] = search_runner(p, member, RR.start_picks(p, floor.schedule), draws, workdir=workdir)
        if checkpoint is not None:
            checkpoint.save({"runners": [[rid, _result_record(r)] for rid, r in results.items()]})
    schedule = RR.RungSchedule.of(member, {rid: r.picks for rid, r in results.items()})
    world, c = E.member_world_and_c(member)
    return schedule_record(
        schedule, rung=RR.OPEN, world=world, central_optimum_au_per_day=c,
        floor_schedule_sha256=floor.schedule.sha256, type_order=list(RR.TYPES), sweeps=RR.SWEEPS,
        weeks=SIMULATION_WEEKS, draws={"k": RR.K_DRAWS, "replicate_seeds": list(draws)},
        runners={rid: {"start": list(r.start), "value": r.value, "evaluations": r.evaluations,
                       "steps": [{"sweep": s.sweep, "week": s.week, "alternatives": list(s.alternatives),
                                  "accepted": s.accepted, "resolved_by": s.resolved_by, "value": s.value}
                                 for s in r.steps]} for rid, r in results.items()},
        sources=log_provenance.source_closure(__file__), sources_sha256=log_provenance.generator_sha256(__file__),
        **log_provenance.runtime_versions())


def _study_streams() -> None:
    seeds = (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED)
    if seeds != TBS.STUDY_STREAM_SEEDS:
        raise ValueError(f"refused: the rungs play the study cohort at its own seeds {TBS.STUDY_STREAM_SEEDS}, "
                         f"not {seeds}")


def search_member(member: str, floor_schedule_path: str, *, stores=None,
                  workdir: Optional[str] = None, checkpoint_dir: Optional[str] = None) -> Dict[str, object]:
    """Rung 2's search for one member on the 300-runner study subsample, from the member's searched
    type_blind schedule, at OPEN_LOOP_SEEDS; returns the record (write it with write_schedule).
    checkpoint_dir, if given, holds the per-runner checkpoint (module docstring, "Checkpoints")."""
    _refuse_confirmatory(stores, "rung 2's search")
    E.member_index(member)
    floor = TBS.read_schedule(floor_schedule_path)
    _study_streams()
    stores = run_stores.RunStores.study() if stores is None else stores
    evaluation = stores.simulation
    ids = RR.subsample_ids([p.runner_id for p in evaluation])
    keep = set(ids)
    profiles = [p for p in evaluation if p.runner_id in keep]
    record = _search_runners(member, floor, profiles, workdir=workdir, checkpoint_dir=checkpoint_dir)
    with open(floor_schedule_path, "rb") as f:
        record["floor_schedule_file_sha256"] = hashlib.sha256(f.read()).hexdigest()
    record["cohort"] = {"name": "study", "subsample_seed": RR.SUBSAMPLE_SEED, "size": RR.SUBSAMPLE_SIZE,
                        "runner_ids": list(ids), "profiles_sha256": log_provenance.profiles_sha256(profiles)}
    return record


def realized_driver(rung: str, schedule: RR.RungSchedule, world: run_world.WorldArg = run_world.DEFAULT,
                    central_optimum_au_per_day: float = run_world.DEFAULT_C, *, log_dir: Optional[str] = None,
                    eval_dir: Optional[str] = None) -> _RungDriver:
    """The driver of one rung's realized run, reading the declared draws."""
    if rung == RR.OPEN:
        return OpenLoopSimulation(schedule, world, central_optimum_au_per_day, log_dir=log_dir, eval_dir=eval_dir)
    if rung == RR.CLOSED:
        return ClosedLoopSimulation(schedule, RR.CLOSED_LOOP_SEEDS, world, central_optimum_au_per_day,
                                    log_dir=log_dir, eval_dir=eval_dir)
    raise ValueError(f"{rung!r} is not a reference rung {RR.RUNGS}")


def run_member(member: str, rung: str, schedule_path: str, seed: int, *, stores=None,
               log_dir: Optional[str] = None, eval_dir: Optional[str] = None):
    """One rung's realized run for one member at one replicate seed, on the 300-runner study
    subsample only: rung 2 plays the schedule; rung 3 decides by rollout with the schedule as its base. The
    race-day and panel files are written through race_day_record.write (OracleSimulation.simulate)."""
    _refuse_confirmatory(stores, f"{rung}'s run")
    if rung not in RR.RUNGS:
        raise ValueError(f"{rung!r} is not a reference rung {RR.RUNGS}")
    if seed not in TBS.REALIZED_REPLICATE_SEEDS:
        raise ValueError(f"a rung is scored at the realized replicate seeds {TBS.REALIZED_REPLICATE_SEEDS}, "
                         f"not {seed}")
    schedule = read_schedule(schedule_path)
    if schedule.member != member:
        raise ValueError(f"{schedule_path} is {schedule.member}'s schedule, not {member}'s")
    _study_streams()
    world, c = E.member_world_and_c(member)
    sim = realized_driver(rung, schedule, world, c, log_dir=log_dir, eval_dir=eval_dir)
    sim.prepare(stores)
    sim.store.clear_all()
    return sim.simulate(seed)
