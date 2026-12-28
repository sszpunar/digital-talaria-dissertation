"""
logreg_interaction_simulation.py
--------------------------------
Digital Talaria – the narrow logistic interaction arm

A mirror of logreg_simulation.py: the same split, the same training-log generator, the same week loop and
the same world threading, with the interaction arm's recommender
(src/models/logreg/logreg_interaction_recommender.py) in logreg's place and its own directories. The
arm is fixed-class; the history handed to select_plan is not read. tuning="loro" is the
governing fit and tuning="shared_split" the variant reported beside it.

The mirrored file's description follows.
200-Runner Marathon Cohort Edition — 20-Week Plan

Executes the full 20-week evaluation simulation for the Logistic Regression
baseline model across the simulation cohort: every runner outside the
48-runner training split (2,952 of the 3,000-runner cohort).

Architecture:
    - Stratified held-out split: 8 training runners per profile type (48
      total); every other runner is a simulation runner (2,952 of 3,000)
    - Training logs generated from held-out runners via rule-based fallback
    - LogRegInteractionRecommender trained on independent training logs
    - 20-week evaluation simulation using preference-filtered plan catalog
    - SPSS export: one row per simulation runner per week (2,952 × 20 = 59,040 rows)

Usage:
    python -m src.simulation.logreg_interaction_simulation
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.profile_loader import load_profiles
from src.data_gen.performance_log import (PerformanceLog, MARATHON_PHASE_SCHEDULE,
                                         proposal_fields)
from src.data_gen.log_store import LogStore
from src.data_gen import parity_features as pf   # the plan-makers' view of the log
from src.data_gen import log_provenance
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import behavior_pick, require_rest_withheld, stamp_day
from src.data_gen.wearable_data import WearableSimulator, simulated_date
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.evaluation.evaluator import Evaluator
from src.models.logreg.logreg_interaction_recommender import LogRegInteractionRecommender
from src.simulation.adherence_model import run_day
from src.simulation import run_world
from src.simulation import race_day_record   # the race-day file
from src.simulation import run_stores   # the stores a run reads
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed
from src.simulation.training_split import build_training_split
from src.simulation.action_audit import audit_for_sim

# ---------------------------------------------------------------------------
# Simulation constants
# ---------------------------------------------------------------------------

SIMULATION_WEEKS          = 20
DAYS_PER_WEEK             = 7
GLOBAL_RANDOM_SEED        = 42

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

LOG_DIR       = os.path.join("data", "logreg_interaction", "logs")
TRAINING_DIR  = os.path.join("data", "logreg_interaction", "training_logs")
EVAL_DIR      = os.path.join("data", "logreg_interaction", "evaluation")
MODEL_PATH    = os.path.join("data", "logreg_interaction", "model", "logreg_interaction.pkl")
SPSS_PATH     = os.path.join(EVAL_DIR, "spss_export.csv")
BY_TYPE_PATH  = os.path.join(EVAL_DIR, "by_profile_type.csv")
BY_PHASE_PATH = os.path.join(EVAL_DIR, "by_phase.csv")
REPORT_PATH   = os.path.join(EVAL_DIR, "full_report.txt")
SPLIT_PATH    = os.path.join(EVAL_DIR, "training_split.txt")


def _make_dirs(sim=None) -> None:
    """The output directories, made when a simulation is built (logreg_simulation makes them at import): the
    simulation's own (`_path`), so the side variant makes its own; with none, the module's."""
    path = (lambda name: globals()[name]) if sim is None else sim._path
    for _d in [path("LOG_DIR"), path("TRAINING_DIR"), path("EVAL_DIR"), os.path.dirname(path("MODEL_PATH"))]:
        os.makedirs(_d, exist_ok=True)


def _path_of(sim, name: str) -> str:
    """The simulation's own path where it has `_path`; else the module's constant, read at call time
    (a caller may pass a stand-in for the instance, as tests/test_training_log_reuse.py
    does to `_generate_training_logs`)."""
    path = getattr(sim, "_path", None)
    return globals()[name] if path is None else path(name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rule_based_select(candidates: List[dict]) -> dict:
    non_rest = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
    return non_rest[0] if non_rest else candidates[0]


@dataclass
class WeeklyMetrics:
    week_number:          int
    training_phase:       str
    avg_adherence_score:  float
    full_compliance_rate: float


def _write_split_log(training: List[RunnerProfile],
                     simulation: List[RunnerProfile], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Digital Talaria – LogReg interaction arm Training Split\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Training runners ({len(training)}):\n")
        for p in sorted(training, key=lambda x: x.runner_id):
            f.write(f"  {p.runner_id}\n")
        f.write(f"\nSimulation runners ({len(simulation)}):\n")
        for p in sorted(simulation, key=lambda x: x.runner_id):
            f.write(f"  {p.runner_id}\n")


def _write_by_type_csv(report: dict, path: str) -> None:
    by_type = report.get("by_profile_type", {})
    if not by_type:
        return
    fieldnames = ["profile_type"] + list(next(iter(by_type.values())).keys())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pt, m in sorted(by_type.items()):
            writer.writerow({"profile_type": pt, **m})


def _write_by_phase_csv(report: dict, path: str) -> None:
    by_phase = report.get("by_phase", {})
    if not by_phase:
        return
    fieldnames = ["training_phase"] + list(next(iter(by_phase.values())).keys())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for phase in ["base", "build", "peak", "taper"]:
            if phase in by_phase:
                writer.writerow({"training_phase": phase, **by_phase[phase]})


def _write_full_report(report: dict, weekly_metrics: List[WeeklyMetrics],
                       path: str) -> None:
    agg = report.get("aggregate", {})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("  DIGITAL TALARIA — Logistic Interaction Arm Simulation Report\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"  Cohort  : {len(report.get('by_runner', {}))} simulation runners\n")
        f.write(f"  Weeks   : {SIMULATION_WEEKS}\n")
        f.write(f"  Goal    : Full Marathon\n\n")
        f.write("WEEKLY ADHERENCE\n" + "-" * 40 + "\n")
        for wm in weekly_metrics:
            f.write(f"  Week {wm.week_number:>2} [{wm.training_phase:<5}]  "
                    f"avg={wm.avg_adherence_score:.4f}  "
                    f"compliance={wm.full_compliance_rate:.1%}\n")
        f.write(f"\nOVERALL\n" + "-" * 40 + "\n")
        f.write(f"  Mean : {agg.get('avg_adherence_score', 'N/A')}\n")
        f.write(f"  Std  : {agg.get('std_adherence_score', 'N/A')}\n")
        f.write("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# LogReg interaction-arm simulation
# ---------------------------------------------------------------------------

class LogRegInteractionSimulation:
    """20-week marathon evaluation simulation for the narrow logistic interaction arm."""

    # The race-day label and every output path are read through the
    # instance, so the side variant (LogRegInteractionSharedSimulation, below) has its own. The
    # governing arm's `_path` reads the module's constants at call time.
    RACE_DAY_ARM = "logreg-interaction"

    def _path(self, name: str) -> str:
        return globals()[name]

    def __init__(self, seed: int = GLOBAL_RANDOM_SEED,
                 world: run_world.WorldArg = run_world.DEFAULT,
                 tuning: str = "loro",
                 central_optimum_au_per_day: float = run_world.DEFAULT_C) -> None:
        _make_dirs(self)
        self.world       = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        self.seed        = seed
        self.recommender = LogRegInteractionRecommender(random_state=seed, tuning=tuning)
        self.constraint  = ConstraintLayer()
        self.store       = LogStore(log_dir=self._path("LOG_DIR"))
        self.evaluator   = Evaluator(log_dir=self._path("LOG_DIR"), eval_dir=self._path("EVAL_DIR"))
        self.eval_dir    = self._path("EVAL_DIR")   # where the matrix finds the outputs

        self._prev_actual:     Dict[str, float] = {}
        self._prev_prescribed: Dict[str, float] = {}
        self._prev_adherence:  Dict[str, float] = {}
        self._last_distance:   Dict[str, float] = {}
        self._injury_flags:    Dict[str, bool]  = {}
        self._log_history:     Dict[str, list]  = {}   # the parity features read it

    def run(self, force_restart: bool = False) -> dict:
        # The evaluation
        # store is emptied before every simulation. LogStore appends, so a
        # second run() would otherwise evaluate two runs' logs as one. force_restart
        # is kept, and changes nothing here.
        self.store.clear_all()

        self.prepare()
        return self.simulate()

    def prepare(self, stores=None) -> None:
        """
        Everything in run() before the 20 weeks: load the cohort, split it,
        write the training logs and train. The replicate matrix calls this
        once per training seed, then simulate() once per replicate.
        """
        # The stores the run reads; None is the study run
        stores = run_stores.prepare_stores(self, stores)
        profiles, training, simulation = run_stores.study_split(stores, load_profiles, build_training_split)

        # The paths through _path
        _write_split_log(training, simulation, self._path("SPLIT_PATH"))
        run_stores.mark_split_log(stores, self._path("SPLIT_PATH"))
        self._generate_training_logs(training)

        self.recommender.train(profiles, log_dir=self._path("TRAINING_DIR"))
        # The profiles train() read, kept so the matrix can hash the rows it fitted on
        # (replicate_matrix._own_training_rows_sha256)
        self._training_profiles = profiles
        self.recommender.save(path=self._path("MODEL_PATH"))
        self._simulation = simulation

    def simulate(self, seed: Optional[int] = None) -> dict:
        """
        The 20 weeks for the runners prepare() split off, then the
        evaluation and exports. seed is the replicate seed (see
        seeding.replicate_seed); None, as in run(), seeds nothing.
        """
        simulation = self._simulation

        self._physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))
        run_world.label_store(self.store.log_dir, self._physiology.world, self._physiology.central_optimum_au_per_day)

        for p in simulation:
            self._prev_actual[p.runner_id]     = p.weekly_mileage_baseline_mi
            self._prev_prescribed[p.runner_id] = p.weekly_mileage_baseline_mi
            self._prev_adherence[p.runner_id]  = 1.0
            self._last_distance[p.runner_id]   = 0.0
            self._injury_flags[p.runner_id]    = False
            self._log_history[p.runner_id]     = []

        weekly_metrics: List[WeeklyMetrics] = []
        with replicate_seed(seed), self.store.buffered(), run_stores.weeks(self):   # C's streams
            for week in range(1, SIMULATION_WEEKS + 1):
                phase   = MARATHON_PHASE_SCHEDULE[week]
                metrics = self._run_week(simulation, week, phase)
                weekly_metrics.append(metrics)
                print(f"  Week {week:>2} [{phase:<5}]  "
                      f"adherence={metrics.avg_adherence_score:.4f}  "
                      f"compliance={metrics.full_compliance_rate:.1%}")

        # The race-day file, after week 20 (race_day_record.py)
        # The label is the class's; the paths below through _path
        race_day_record.write(self, self.RACE_DAY_ARM, simulation, seed, training_seed=self.seed,
                              **run_stores.stores_kw(self))

        sim_ids = [p.runner_id for p in simulation]
        report  = self.evaluator.evaluate(runner_ids=sim_ids)
        _write_by_type_csv(report,  self._path("BY_TYPE_PATH"))
        _write_by_phase_csv(report, self._path("BY_PHASE_PATH"))
        self.evaluator.export_spss_csv(path=self._path("SPSS_PATH"), runner_ids=sim_ids)
        _write_full_report(report, weekly_metrics, self._path("REPORT_PATH"))
        print(f"[OK] SPSS exported  -> {self._path('SPSS_PATH')}")
        print(f"[OK] Report written -> {self._path('REPORT_PATH')}")
        return report

    def _generate_training_logs(self, training: List[RunnerProfile]) -> None:
        store    = LogStore(log_dir=_path_of(self, "TRAINING_DIR"))
        existing = store.load_all_runners()
        expected = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
        # Reused only under a manifest matching on every
        # field -- profiles, generator source, runners, count. Unresolvable or
        # missing is a mismatch: the directory regenerates.
        manifest = dict(log_provenance.expected_manifest(__file__, training, expected),
                        **run_world.manifest_fields(run_world.world_of(self), run_world.optimum_of(self)))
        # Reuse only the training split's own runners, by id,
        # at full count -- never a directory of the right size holding others
        if (set(existing) == {p.runner_id for p in training}
                and sum(len(v) for v in existing.values()) == expected
                and log_provenance.manifest_matches(store.log_dir, manifest)):
            print(f"  [LogRegInteraction] Training logs exist ({expected} entries) — skipping.")
            return

        log_provenance.remove_manifest(store.log_dir)   # first: an interrupted generation leaves none
        store.clear_all()
        prev_actual:     Dict[str, float] = {}
        prev_prescribed: Dict[str, float] = {}
        prev_adherence:  Dict[str, float] = {}
        injury_flags:    Dict[str, bool]  = {}
        physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))

        for p in training:
            prev_actual[p.runner_id]     = p.weekly_mileage_baseline_mi
            prev_prescribed[p.runner_id] = p.weekly_mileage_baseline_mi
            prev_adherence[p.runner_id]  = 1.0
            injury_flags[p.runner_id]    = False

        print(f"  [LogRegInteraction] Generating training logs for {len(training)} runners...")

        with store.buffered():
            for week in range(1, SIMULATION_WEEKS + 1):
                phase = MARATHON_PHASE_SCHEDULE[week]
                for p in training:
                    candidates = build_plan_catalog(week, phase, p)
                    # The runner-week's wearable record, which the evaluation weeks also pass the simulator
                    wearable   = WearableSimulator.generate(p, week_number=week, day_number=1, record_date=simulated_date(week, 1))
                    week_vol   = 0.0
                    last_adh   = prev_adherence[p.runner_id]

                    for candidate in candidates:
                        # Stamp the week's volume before this day, as _run_week() does
                        candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)
                        # The week's
                        # arm-blind behavior pick, stamped as the evaluation weeks stamp it.
                        selected = stamp_day(candidate, behavior_pick(candidates, p.runner_id, week))
                        proposed = ProposedPlan(
                            runner_id=p.runner_id,
                            week_number=week,
                            day_number=candidate["day_number"],
                            training_phase=phase,
                            proposed_activity_type=selected["prescribed_activity_type"],
                            proposed_distance_mi=selected["prescribed_distance_mi"],
                            proposed_duration_min=selected["prescribed_duration_min"],
                            proposed_rpe_target=selected["prescribed_rpe_target"],
                            proposed_weekly_volume_mi=selected["prescribed_weekly_volume_mi"],
                            previous_week_actual_volume_mi=prev_actual[p.runner_id],
                            previous_week_prescribed_volume_mi=prev_prescribed[p.runner_id],
                            adherence_score_last_week=prev_adherence[p.runner_id],
                            is_injured=injury_flags[p.runner_id],
                        )
                        report = self.constraint.validate(proposed)

                        (actual_dist, actual_dur, actual_rpe,
                         adh_status, adh_score) = run_day(
                            runner_physiology=physiology.of(p),
                            profile=p,
                            activity_type=report.corrected_activity_type,
                            prescribed_distance_mi=report.corrected_distance_mi,
                            prescribed_duration_min=report.corrected_duration_min,
                            prescribed_rpe_target=report.corrected_rpe_target,
                            week_number=week,
                            day_number=candidate["day_number"],
                            wearable=wearable,
                        )

                        if report.corrected_activity_type != "rest":
                            week_vol += actual_dist
                            last_adh  = adh_score

                        injury_flags[p.runner_id] = (adh_status == "injury")

                        store.append(PerformanceLog(
                            **proposal_fields(proposed),   # the plan proposed to the constraint layer
                            runner_id=p.runner_id,
                            week_number=week,
                            day_number=candidate["day_number"],
                            training_phase=phase,
                            prescribed_activity_type=report.corrected_activity_type,
                            prescribed_distance_mi=report.corrected_distance_mi,
                            prescribed_duration_min=report.corrected_duration_min,
                            prescribed_rpe_target=report.corrected_rpe_target,
                            prescribed_weekly_volume_mi=report.corrected_weekly_volume_mi,
                            weekly_volume_at_entry_mi=candidate["weekly_volume_at_entry_mi"],
                            actual_distance_mi=actual_dist,
                            actual_duration_min=actual_dur,
                            actual_rpe_reported=actual_rpe,
                            adherence_status=adh_status,
                            adherence_score=adh_score,
                            progressive_overload_compliant=report.progressive_overload_compliant,
                            periodization_compliant=report.periodization_compliant,
                            ten_percent_rule_compliant=report.ten_percent_rule_compliant,
                        ))

                    prev_actual[p.runner_id]     = week_vol
                    prev_prescribed[p.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
                    prev_adherence[p.runner_id]  = last_adh

        total = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
        print(f"  [LogRegInteraction] Training logs written: {total} -> {_path_of(self, 'TRAINING_DIR')}")
        log_provenance.write_manifest(store.log_dir, manifest)   # last: every log is written

    def _record(self, runner_id: str, log: PerformanceLog) -> None:
        """The day's entry, to the store and to the runner's in-memory history,
        which the parity features read at the next selection.
        The same object goes to both, as sasrec_simulation does. The history takes it only if it is observed
        (pf.observed): a missed session is a gap there, and the store keeps it."""
        self.store.append(log)
        self._log_history[runner_id].extend(pf.observed([log]))   # a missed session is a gap here; the store keeps it

    def _run_week(self, simulation: List[RunnerProfile],
                  week: int, phase: str) -> WeeklyMetrics:
        adh_sum      = 0.0
        active_days  = 0
        comply_count = 0
        total_active = 0

        for p in simulation:
            candidates = build_plan_catalog(week, phase, p)
            week_vol   = 0.0
            last_adh   = self._prev_adherence[p.runner_id]
            last_dist  = self._last_distance[p.runner_id]
            is_injured = self._injury_flags[p.runner_id]

            # Wearable data for this runner-week, passed to the adherence
            # simulator only, so that the simulated runner is the same in
            # every arm. The recommender does not receive it.
            wearable = WearableSimulator.generate(p, week_number=week, day_number=1, record_date=simulated_date(week, 1))

            require_rest_withheld()   # HARNESS_OFFERS_REST_CANDIDATE (harness_action_space.py)
            active   = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool     = active if active else candidates
            selected = self.recommender.select_plan(p, pool, self._log_history[p.runner_id])
            audit_for_sim(self).record_selection(p.runner_id, week, pool, selected)

            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)

                if candidate["prescribed_activity_type"] == "rest":
                    day_plan = candidate
                else:
                    day_plan = stamp_day(candidate, selected)   # its own class only

                proposed = ProposedPlan(
                    runner_id=p.runner_id,
                    week_number=week,
                    day_number=candidate["day_number"],
                    training_phase=phase,
                    proposed_activity_type=day_plan["prescribed_activity_type"],
                    proposed_distance_mi=day_plan["prescribed_distance_mi"],
                    proposed_duration_min=day_plan["prescribed_duration_min"],
                    proposed_rpe_target=day_plan["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=day_plan["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=self._prev_actual[p.runner_id],
                    previous_week_prescribed_volume_mi=self._prev_prescribed[p.runner_id],
                    adherence_score_last_week=self._prev_adherence[p.runner_id],
                    is_injured=is_injured,
                )
                report = self.constraint.validate(proposed)
                audit_for_sim(self).record_correction(proposed, report)

                (actual_dist, actual_dur, actual_rpe,
                 adh_status, adh_score) = run_day(
                    runner_physiology=self._physiology.of(p),
                    profile=p,
                    activity_type=report.corrected_activity_type,
                    prescribed_distance_mi=report.corrected_distance_mi,
                    prescribed_duration_min=report.corrected_duration_min,
                    prescribed_rpe_target=report.corrected_rpe_target,
                    week_number=week,
                    day_number=candidate["day_number"],
                    wearable=wearable,
                )

                if report.corrected_activity_type != "rest":
                    week_vol     += actual_dist
                    last_adh      = adh_score
                    last_dist     = actual_dist
                    adh_sum      += adh_score
                    active_days  += 1
                    total_active += 1
                    if (report.progressive_overload_compliant and
                            report.periodization_compliant and
                            report.ten_percent_rule_compliant):
                        comply_count += 1

                is_injured = (adh_status == "injury")

                self._record(p.runner_id, PerformanceLog(
                    **proposal_fields(proposed),   # the plan proposed to the constraint layer
                    runner_id=p.runner_id,
                    week_number=week,
                    day_number=candidate["day_number"],
                    training_phase=phase,
                    prescribed_activity_type=report.corrected_activity_type,
                    prescribed_distance_mi=report.corrected_distance_mi,
                    prescribed_duration_min=report.corrected_duration_min,
                    prescribed_rpe_target=report.corrected_rpe_target,
                    prescribed_weekly_volume_mi=report.corrected_weekly_volume_mi,
                    weekly_volume_at_entry_mi=candidate["weekly_volume_at_entry_mi"],
                    actual_distance_mi=actual_dist,
                    actual_duration_min=actual_dur,
                    actual_rpe_reported=actual_rpe,
                    adherence_status=adh_status,
                    adherence_score=adh_score,
                    progressive_overload_compliant=report.progressive_overload_compliant,
                    periodization_compliant=report.periodization_compliant,
                    ten_percent_rule_compliant=report.ten_percent_rule_compliant,
                ))
                self._injury_flags[p.runner_id] = is_injured

            self._prev_actual[p.runner_id]     = week_vol
            self._prev_prescribed[p.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
            self._prev_adherence[p.runner_id]  = last_adh
            self._last_distance[p.runner_id]   = last_dist

        avg_adh     = adh_sum / active_days if active_days > 0 else 0.0
        comply_rate = comply_count / total_active if total_active > 0 else 1.0

        return WeeklyMetrics(
            week_number=week,
            training_phase=phase,
            avg_adherence_score=round(avg_adh, 4),
            full_compliance_rate=round(comply_rate, 4),
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# The side variant, as its own matrix configuration
# ---------------------------------------------------------------------------

SHARED_SPLIT_ARM = "logreg-interaction-shared"
SHARED_SPLIT_ROOT = os.path.join("data", "logreg_interaction_shared")
SHARED_SPLIT_PATHS = {
    "LOG_DIR":       os.path.join(SHARED_SPLIT_ROOT, "logs"),
    "TRAINING_DIR":  os.path.join(SHARED_SPLIT_ROOT, "training_logs"),
    "EVAL_DIR":      os.path.join(SHARED_SPLIT_ROOT, "evaluation"),
    "MODEL_PATH":    os.path.join(SHARED_SPLIT_ROOT, "model", "logreg_interaction.pkl"),
    "SPSS_PATH":     os.path.join(SHARED_SPLIT_ROOT, "evaluation", "spss_export.csv"),
    "BY_TYPE_PATH":  os.path.join(SHARED_SPLIT_ROOT, "evaluation", "by_profile_type.csv"),
    "BY_PHASE_PATH": os.path.join(SHARED_SPLIT_ROOT, "evaluation", "by_phase.csv"),
    "REPORT_PATH":   os.path.join(SHARED_SPLIT_ROOT, "evaluation", "full_report.txt"),
    "SPLIT_PATH":    os.path.join(SHARED_SPLIT_ROOT, "evaluation", "training_split.txt"),
}


class LogRegInteractionSharedSimulation(LogRegInteractionSimulation):
    """The side variant: the interaction arm at tuning="shared_split", its own
    configuration, under the same training seeds and in both worlds as every configuration, with its own directories
    (shared with the governing arm) and its own race-day label. Excluded from the governing fixed maximum
    and reported as its own value and in the governing fit's place: the estimand's class lists (its `excluded` and
    `substitutes`), data the estimand reads, not this driver. The governing tuning is refused here: it is
    logreg-interaction's configuration."""

    RACE_DAY_ARM = SHARED_SPLIT_ARM

    def _path(self, name: str) -> str:
        return SHARED_SPLIT_PATHS[name]

    def __init__(self, seed: int = GLOBAL_RANDOM_SEED,
                 world: run_world.WorldArg = run_world.DEFAULT,
                 tuning: str = "shared_split",
                 central_optimum_au_per_day: float = run_world.DEFAULT_C) -> None:
        if tuning != "shared_split":
            raise ValueError(f"refused: {SHARED_SPLIT_ARM} is the side variant, tuning='shared_split'; "
                             f"tuning={tuning!r} is the governing fit, logreg-interaction's configuration")
        super().__init__(seed=seed, world=world, tuning=tuning, central_optimum_au_per_day=central_optimum_au_per_day)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Digital Talaria — LogReg interaction-arm Simulation")
    parser.add_argument("--restart", action="store_true", help="Clear logs before running.")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  LogReg interaction arm 20-Week Marathon Simulation")
    print("=" * 60)

    sim = LogRegInteractionSimulation()
    sim.run(force_restart=args.restart)