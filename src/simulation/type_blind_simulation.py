"""
type_blind_simulation.py
------------------------
Digital Talaria - type_blind: the driver, its two objectives and the per-member search record. The policy and the
search are in src/simulation/type_blind.py.

The driver
    TypeBlindSimulation runs one member's schedule over a cohort as every arm's driver runs its pick: it is the
    oracle's driver (src/simulation/oracle_simulation.py) with a selection that takes the week's ranking and the pool
    only, as HeuristicSimulation is. The week loop, stamping (stamp_day), the shared load rules
    (ConstraintLayer.validate) and the day loop are the oracle's own `_run_week`, inherited, not copied.
    `play` is the 20 weeks; `simulate` is `play`, then the race-day and panel files through race_day_record (with
    their manifests) and the oracle's evaluation and exports. It trains nothing and takes no training seed, as the
    references (race_day_record.seed_pair_of: a reference's replicate seed names its pair).
    It refuses a schedule searched for another member: the search is per member, and schedules may differ between
    members.

The arms, held as data (ARMS)
    `type_blind` (the universal fixed realization), searched on mean race-day pace; and its like-for-like,
    `type_blind-ll`, the same policy form, search, cohort and draws, searched on the mean simulated
    session-adherence score over non-rest, non-disrupted runner-days, descriptive only and never selected. The class
    lists (data) name either label; nothing here selects.

The objectives
    Each values a candidate schedule by playing it over the practice runners under the same K = 8 draws (common random
    numbers): the draws are 8 replicate seeds (seeding.replicate_seed), which key every per-runner stream of the 20
    weeks (adherence, wearable, week context; the global generators) by runner, week and day. The replicate seed
    already gives independent per-runner draws (adherence_model, wearable_data and week_context key each draw on the
    runner). The 8 values are TUNING_SEEDS, drawn once from `secrets`; the search reads that constant, takes no draws
    as an argument, and refuses any of the realized replicate seeds, so the tuning draws are on streams separate from
    the realized ones. The objectives still take their draws as an argument (tested on stand-ins). The physiology and
    pace streams are the study cohort's and are not replicate-seeded, as in every arm's runs. Race-day pace is computed
    through the estimand module: race_day_record.runner_row, then estimand.race_day_pace (s/mi) with its floor; the
    objective is the mean over runners and draws of per-runner pace.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from src.data_gen import log_provenance
from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.evaluation import estimand as E
from src.simulation import race_day_record   # the race-day file
from src.simulation import run_world
from src.simulation import run_stores   # the stores a run reads
from src.simulation import runner_physiology as rp
from src.simulation import type_blind as TB
from src.simulation.oracle_simulation import (
    OracleSimulation, _write_by_phase_csv, _write_by_type_csv, _write_full_report)
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed

SIMULATION_WEEKS = 20
K_DRAWS = 8
REALIZED_REPLICATE_SEEDS = tuple(r for _, r in E.SEED_PAIRS)    # the realized draws
STUDY_STREAM_SEEDS = (20261027, 20261104, 5559606655155964395)  # GENERATION_SEED, PHYSIOLOGY_SEED, PACE_SEED

# The 8 tuning draws the search reads (K = 8), drawn once by secrets.randbelow(2**32) x 8 (np.random.seed's range)
# before any search. Disjoint from the realized seed pairs and every other declared seed
# (tests/test_type_blind.py, FILED_SEEDS).
TUNING_SEEDS = (3569823068, 982049609, 674700484, 1551473303, 2286954865, 2968704518, 18123780, 1657331741)

# The arms, as data: label -> what its schedule is searched on, where it writes, and whether it may be selected
ARMS: Dict[str, Dict[str, object]] = {
    "type_blind": {"objective": "race_day_pace", "sense": TB.MINIMIZE, "directory": "type_blind",
                   "descriptive_only": False},
    "type_blind-ll": {"objective": "session_adherence", "sense": TB.MAXIMIZE, "directory": "type_blind_ll",
                      "descriptive_only": True},
}

SCHEDULE_SCHEMA = "talaria-type-blind-schedule"
SCHEDULE_SCHEMA_VERSION = 1


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"{arm!r} is not a registered type_blind arm {sorted(ARMS)}")


@dataclass(frozen=True)
class ScheduleRecord:
    """The schedule a driver runs: its arm, its member (one of the six) and its 20 rankings."""
    arm: str
    member: str
    schedule: TB.Schedule

    def __post_init__(self) -> None:
        _check_arm(self.arm)
        try:
            E.member_index(self.member)
        except E.RecordRefused as exc:
            raise ValueError(str(exc)) from exc

    @classmethod
    def start(cls, member: str, arm: str = "type_blind") -> "ScheduleRecord":
        return cls(arm=arm, member=member, schedule=TB.Schedule.start())


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------

class TypeBlindSimulation(OracleSimulation):
    """20-week marathon simulation for type_blind or its like-for-like: the oracle's week loop, with the week's
    ranking's pick (module docstring)."""

    def __init__(self, record: ScheduleRecord, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C, *,
                 log_dir: Optional[str] = None, eval_dir: Optional[str] = None):
        _check_arm(record.arm)
        # checked before anything is built (the stores create their directories)
        run_as = (run_world.World(world).value, run_world.optimum(central_optimum_au_per_day))
        member = E.member_of(*run_as)
        if member is None or member != record.member:
            raise ValueError(f"refused: the schedule is {record.member}'s, and this run is world {run_as[0]}, "
                             f"C {run_as[1]!r} (member {member}); the search is per member")
        where = str(ARMS[record.arm]["directory"])
        self.LOG_DIR = log_dir if log_dir is not None else os.path.join("data", where, "logs")
        self.EVAL_DIR = eval_dir if eval_dir is not None else os.path.join("data", where, "evaluation")
        self.TITLE = record.arm
        self.RACE_DAY_ARM = record.arm
        self.label = record.arm                                  # the action audit's recorder (action_audit)
        self.schedule_record = record
        super().__init__(world=world, central_optimum_au_per_day=central_optimum_au_per_day)

    def _select_plan(self, p, week, phase, candidates, pool, wearable):
        """The week's ranking's pick from the pool (type_blind.pick). p, phase, candidates and wearable are not read:
        the policy is the same for every runner."""
        return TB.pick(self.schedule_record.schedule.ranking(week), pool), None

    def play(self, seed=None, quiet: bool = False):
        """The 20 weeks for the runners prepare() split off (or the caller set in `_simulation`), as
        OracleSimulation.simulate runs them; returns the weekly metrics. Writes the log store only."""
        simulation = self._simulation

        self._physiology = PhysiologyCohort(world=run_world.world_of(self),
                                            central_optimum_au_per_day=run_world.optimum_of(self))
        run_world.label_store(self.store.log_dir, self._physiology.world, self._physiology.central_optimum_au_per_day)

        for p in simulation:
            self._prev_actual[p.runner_id]     = p.weekly_mileage_baseline_mi
            self._prev_prescribed[p.runner_id] = p.weekly_mileage_baseline_mi
            self._prev_adherence[p.runner_id]  = 1.0
            self._last_distance[p.runner_id]   = 0.0
            self._injury_flags[p.runner_id]    = False

        weekly_metrics = []
        with replicate_seed(seed), self.store.buffered(), run_stores.weeks(self):   # the run's streams
            for week in range(1, SIMULATION_WEEKS + 1):
                phase   = MARATHON_PHASE_SCHEDULE[week]
                metrics = self._run_week(simulation, week, phase)
                weekly_metrics.append(metrics)
                if not quiet:
                    print(f"  Week {week:>2} [{phase:<5}]  "
                          f"adherence={metrics.avg_adherence_score:.4f}  "
                          f"compliance={metrics.full_compliance_rate:.1%}")
        return weekly_metrics

    def simulate(self, seed=None):
        """`play`, then the race-day and panel files and the oracle's evaluation and exports."""
        simulation = self._simulation
        weekly_metrics = self.play(seed)

        # the race-day file, after week 20 (race_day_record.py)
        race_day_record.write(self, self.RACE_DAY_ARM, simulation, seed, training_seed=None,
                              **run_stores.stores_kw(self))

        sim_ids = [p.runner_id for p in simulation]
        report  = self.evaluator.evaluate(runner_ids=sim_ids)
        spss_path   = os.path.join(self.eval_dir, "spss_export.csv")
        report_path = os.path.join(self.eval_dir, "full_report.txt")
        _write_by_type_csv(report,  os.path.join(self.eval_dir, "by_profile_type.csv"))
        _write_by_phase_csv(report, os.path.join(self.eval_dir, "by_phase.csv"))
        self.evaluator.export_spss_csv(path=spss_path, runner_ids=sim_ids)
        _write_full_report(report, weekly_metrics, report_path, self.TITLE)
        print(f"[OK] SPSS exported  -> {spss_path}")
        print(f"[OK] Report written -> {report_path}")
        return report


# ---------------------------------------------------------------------------
# The objectives
# ---------------------------------------------------------------------------

def check_draws(draw_seeds: Sequence[int]) -> tuple:
    """K = 8 distinct integer replicate seeds, none of the realized ones."""
    seeds = tuple(draw_seeds)
    if len(seeds) != K_DRAWS or len(set(seeds)) != K_DRAWS:
        raise ValueError(f"K = {K_DRAWS} distinct draws, got {seeds}")
    if not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError(f"the draws are integer replicate seeds, got {seeds}")
    realized = sorted(set(seeds) & set(REALIZED_REPLICATE_SEEDS))
    if realized:
        raise ValueError(f"the draws are on streams separate from the realized ones; {realized} are "
                         f"the realized replicate seeds {REALIZED_REPLICATE_SEEDS}")
    return seeds


class _Objective:
    """Plays a candidate schedule over the practice runners once per draw, under the same draws for every schedule."""

    arm = "type_blind"

    def __init__(self, profiles: Sequence, member: str, draw_seeds: Sequence[int], workdir: Optional[str] = None):
        TB.check_practice(profiles)
        self.profiles = list(profiles)
        self.member = member
        self.world, self.central_optimum_au_per_day = E.member_world_and_c(member)
        self.draw_seeds = check_draws(draw_seeds)
        self.workdir = workdir if workdir is not None else tempfile.mkdtemp(prefix="type_blind_")
        self.name = str(ARMS[self.arm]["objective"])
        self.sense = str(ARMS[self.arm]["sense"])

    def _plays(self, schedule: TB.Schedule):
        """One play per draw, each yielded after its 20 weeks."""
        seeds = (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED)
        if seeds != STUDY_STREAM_SEEDS:
            raise ValueError(f"refused: the practice cohort is played at the study cohort's seeds "
                             f"{STUDY_STREAM_SEEDS}, not {seeds}")
        record = ScheduleRecord(arm=self.arm, member=self.member, schedule=schedule)
        for seed in self.draw_seeds:
            sim = TypeBlindSimulation(record, world=self.world, central_optimum_au_per_day=self.central_optimum_au_per_day,
                                      log_dir=os.path.join(self.workdir, "logs"),
                                      eval_dir=os.path.join(self.workdir, "evaluation"))
            sim._simulation = list(self.profiles)
            sim.store.clear_all()
            sim.play(seed, quiet=True)
            yield sim


class RaceDayObjective(_Objective):
    """type_blind's: the mean over the practice runners and the K draws of race-day pace, s/mi (with the
    estimand's floor)."""

    arm = "type_blind"

    def value(self, schedule: TB.Schedule) -> float:
        paces: List[float] = []
        for sim in self._plays(schedule):
            for p in self.profiles:
                row = race_day_record.runner_row(sim._physiology.of(p), p)
                paces.append(E.race_day_pace(row.raceday_performance, row.vdot0))   # s/mi
        return math.fsum(paces) / len(paces)


class AdherenceObjective(_Objective):
    """The like-for-like's: the mean simulated session-adherence score over non-rest, non-disrupted
    runner-days, over the practice runners and the K draws. Maximized."""

    arm = "type_blind-ll"

    def value(self, schedule: TB.Schedule) -> float:
        scores: List[float] = []
        for sim in self._plays(schedule):
            for p in self.profiles:
                for e in sim.store.load_runner(p.runner_id):
                    if e.prescribed_activity_type != TB.REST and e.adherence_status != "disrupted":
                        scores.append(float(e.adherence_score))
        if not scores:
            raise ValueError("no non-rest, non-disrupted runner-day to score")
        return math.fsum(scores) / len(scores)


def objective_for(arm: str, member: str, profiles: Sequence, draw_seeds: Sequence[int], workdir: Optional[str]):
    """The arm's objective (ARMS)."""
    _check_arm(arm)
    cls = {"type_blind": RaceDayObjective, "type_blind-ll": AdherenceObjective}[arm]
    return cls(profiles, member, draw_seeds, workdir=workdir)


# ---------------------------------------------------------------------------
# Per member: the search and its record
# ---------------------------------------------------------------------------

MOVE_SET = ("insert type t at position k of the order of the types present that week (in at least one practice "
            "runner's non-rest pool), written back into their slots; moves that change no runner's pick are "
            "skipped; ties: each tied challenger named by its lowest-k move, then the "
            "lower index in the type order, then the lower k (move-to-top is k = 0)")


def checkpoint_header(arm: str, member: str, profiles: Sequence, draw_seeds: Sequence[int], objective) -> dict:
    """What names one member's search in its checkpoint (type_blind.Checkpoint): the arm, the
    member, the objective and its sense, the practice profiles' sha256, the draws, and the code's sha256 (this module's
    whole source closure and the runtime versions, log_provenance.generator_sha256)."""
    return {"search": "type_blind_simulation.search_member", "arm": arm, "member": member,
            "objective": objective.name, "sense": objective.sense,
            "profiles_sha256": log_provenance.profiles_sha256(profiles), "draws": list(draw_seeds),
            "code_sha256": log_provenance.generator_sha256(__file__)}


def search_member(arm: str, member: str, workdir: Optional[str] = None,
                  profiles: Optional[Sequence] = None, checkpoint_dir: Optional[str] = None) -> Dict[str, object]:
    """Run the search for one member and return its record (each schedule recorded with its hash). The
    profiles default to the practice cohort (profile_generator.build_practice_profiles). The draws are TUNING_SEEDS,
    a constant, never an argument.
    checkpoint_dir, if given, holds the search's checkpoint (type_blind's module docstring,
    "Checkpoints"): saved as it runs, resumed from on a start, refused and moved aside if it is another search's;
    type_blind.CheckpointCorrupt if it does not agree with the search. The record is the uninterrupted one's."""
    _check_arm(arm)
    E.member_index(member)
    profiles = list(pg.build_practice_profiles() if profiles is None else profiles)
    draw_seeds = check_draws(TUNING_SEEDS)
    TB.check_practice(profiles)
    objective = objective_for(arm, member, profiles, draw_seeds, workdir)
    checkpoint = None if checkpoint_dir is None else TB.Checkpoint(
        checkpoint_dir, checkpoint_header(arm, member, profiles, draw_seeds, objective))
    result = TB.search(profiles, objective, pool_types_of=lambda p, w: TB.pool_types(p, w), checkpoint=checkpoint)
    world, c = E.member_world_and_c(member)
    return {
        "schema": SCHEDULE_SCHEMA, "schema_version": SCHEDULE_SCHEMA_VERSION,
        "arm": arm, "member": member, "member_index": E.member_index(member), "world": world,
        "central_optimum_au_per_day": c,
        "objective": result.objective, "sense": result.sense, "value": result.value,
        "schedule": result.schedule.as_lists(), "schedule_sha256": result.schedule.sha256,
        "start_sha256": result.start_sha256, "type_order": list(TB.TYPES), "type_order_sha256": result.type_order_sha256,
        "sweeps": TB.SWEEPS, "weeks": TB.WEEKS, "move_set": MOVE_SET, "evaluations": result.evaluations,
        "steps": [{"sweep": s.sweep, "week": s.week, "moves_listed": s.moves_listed, "moves_skipped": s.moves_skipped,
                   "challengers": s.challengers, "accepted": [list(m) for m in s.accepted] if s.accepted else None,
                   "resolved_by": s.resolved_by, "value": s.value, "ranking": list(s.ranking)} for s in result.steps],
        "draws": {"k": K_DRAWS, "replicate_seeds": list(draw_seeds)},
        "cohort": {"name": "practice", "first_index": pg.PRACTICE_FIRST_INDEX, "size": pg.PRACTICE_SIZE,
                   "runner_ids": [p.runner_id for p in profiles],
                   "profiles_sha256": log_provenance.profiles_sha256(profiles),
                   "stream_seeds": dict(zip(("generation", "physiology", "pace"), STUDY_STREAM_SEEDS))},
        "sources": log_provenance.source_closure(__file__),
        "sources_sha256": log_provenance.generator_sha256(__file__),
        **log_provenance.runtime_versions(),
    }


def write_schedule(path: str, record: Dict[str, object]) -> str:
    """Write a member's record as JSON (sorted keys, indent 2, LF) and return the file's sha256."""
    sched = TB.Schedule(tuple(tuple(r) for r in record["schedule"]))
    if sched.sha256 != record["schedule_sha256"]:
        raise ValueError("the record's schedule does not match its hash")
    data = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def read_schedule(path: str) -> ScheduleRecord:
    """A written record, refused unless its schedule matches its hash and its objective is its arm's."""
    with open(path, "r", encoding="utf-8") as f:
        record = json.load(f)
    if (record.get("schema"), record.get("schema_version")) != (SCHEDULE_SCHEMA, SCHEDULE_SCHEMA_VERSION):
        raise ValueError(f"{path}: not a type_blind schedule record")
    _check_arm(record["arm"])
    sched = TB.Schedule(tuple(tuple(r) for r in record["schedule"]))
    if sched.sha256 != record["schedule_sha256"]:
        raise ValueError(f"{path}: the schedule does not match its recorded hash")
    if record["objective"] != ARMS[record["arm"]]["objective"]:
        raise ValueError(f"{path}: searched on {record['objective']!r}, not {record['arm']}'s objective")
    return ScheduleRecord(arm=record["arm"], member=record["member"], schedule=sched)
