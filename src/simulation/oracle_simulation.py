"""
oracle_simulation.py
--------------------
Digital Talaria – Oracle Arm (Adherence Ceiling)
200-Runner Marathon Cohort Edition — 20-Week Plan

For each runner-week the oracle plays every candidate plan against the
adherence simulator and commits to the one that produces the highest
adherence. It is not a model and needs no training. Its mean adherence is
the ceiling of the plan space every arm selects from.

Candidates:
    The pool is the runner-week's active catalog candidates, built
    exactly as every arm builds it. A candidate is played the way every
    arm applies its weekly pick: its activity type and RPE target on every
    active day, at that day's distance, through the shared ConstraintLayer,
    with the runner-week wearable passed to the simulator. The candidate
    with the highest total adherence over the 7 days wins (rest days score
    1.0 for every candidate); ties go to the earliest candidate in
    catalog order. The TFN's safety gate (Component 8) is a model
    component, not part of the shared plan space, and is not applied.

Common random numbers:
    simulate_adherence() seeds its draw from ADHERENCE_SEED, the runner,
    the week and the day only (adherence_model.py, Reproducibility), never
    from the plan. Every candidate of a runner-week is therefore played
    against the same draws, and the committed week against the same draws
    again, so the oracle selects the best candidate rather than the
    luckiest one.

No side effects:
    _play_week() reads the per-runner state and writes nothing: no log, no
    state and no catalog dict. The runner's true physiology is played
    forward on a fork() for each candidate week (runner_physiology), so a
    candidate's earlier days shape its later ones without touching the
    committed state. Only _run_week() commits: it plays the
    winner through the same day loop as every other arm, logs its days and
    updates the state.

Heuristic:
    HeuristicSimulation is the runner-blind reference arm. It plays its
    pick through the same week loop, with its own store and outputs, and
    selects by the pool's composition alone: the (activity type, RPE
    target) group with the most candidates, ties to the group that appears
    first in the pool, and that group's first candidate. It reads nothing
    about the runner, the history or the simulator, and trains nothing.

Usage:
    python -m src.simulation.oracle_simulation
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.data_gen.profile_loader import load_profiles
from src.data_gen.performance_log import (PerformanceLog, MARATHON_PHASE_SCHEDULE,
                                         proposal_fields)
from src.data_gen.log_store import LogStore
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import require_rest_withheld, stamp_day
from src.data_gen.wearable_data import WearableData, WearableSimulator, simulated_date
from src.data_gen.profile_generator import RunnerProfile
from src.constraints.constraint_layer import ConstraintLayer, ConstraintReport, ProposedPlan
from src.evaluation.evaluator import Evaluator
from src.simulation.adherence_model import run_day
from src.simulation import run_world
from src.simulation import race_day_record
from src.simulation import run_stores
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed
from src.simulation.training_split import build_training_split
from src.simulation.action_audit import audit_for_sim

SIMULATION_WEEKS          = 20
DAYS_PER_WEEK             = 7

LOG_DIR       = os.path.join("data", "oracle", "logs")
EVAL_DIR      = os.path.join("data", "oracle", "evaluation")
SPSS_PATH     = os.path.join(EVAL_DIR, "spss_export.csv")
BY_TYPE_PATH  = os.path.join(EVAL_DIR, "by_profile_type.csv")
BY_PHASE_PATH = os.path.join(EVAL_DIR, "by_phase.csv")
REPORT_PATH   = os.path.join(EVAL_DIR, "full_report.txt")
SPLIT_PATH    = os.path.join(EVAL_DIR, "training_split.txt")

HEURISTIC_LOG_DIR  = os.path.join("data", "heuristic", "logs")
HEURISTIC_EVAL_DIR = os.path.join("data", "heuristic", "evaluation")

# LogStore and Evaluator create a class's LOG_DIR and EVAL_DIR when it is
# constructed, so importing this module writes nothing.


@dataclass
class WeeklyMetrics:
    week_number:          int
    training_phase:       str
    avg_adherence_score:  float
    full_compliance_rate: float


@dataclass
class DayOutcome:
    """One day of a played runner-week: the constraint report and the simulator's output."""
    report:              ConstraintReport
    actual_distance_mi:  float
    actual_duration_min: float
    actual_rpe_reported: int
    adherence_status:    str
    adherence_score:     float


def _write_split_log(training, simulation, path, title="Oracle"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Digital Talaria – {title} Training Split\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Training runners ({len(training)}):\n")
        for p in sorted(training, key=lambda x: x.runner_id):
            f.write(f"  {p.runner_id}\n")
        f.write(f"\nSimulation runners ({len(simulation)}):\n")
        for p in sorted(simulation, key=lambda x: x.runner_id):
            f.write(f"  {p.runner_id}\n")


def _write_by_type_csv(report, path):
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


def _write_by_phase_csv(report, path):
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


def _write_full_report(report, weekly_metrics, path, title="Oracle"):
    agg = report.get("aggregate", {})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"  DIGITAL TALARIA — {title} Simulation Report\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"  Cohort  : {len(report.get('by_runner', {}))} simulation runners\n")
        f.write(f"  Weeks   : {SIMULATION_WEEKS}\n\n")
        f.write("WEEKLY ADHERENCE\n" + "-" * 40 + "\n")
        for wm in weekly_metrics:
            f.write(f"  Week {wm.week_number:>2} [{wm.training_phase:<5}]  "
                    f"avg={wm.avg_adherence_score:.4f}  "
                    f"compliance={wm.full_compliance_rate:.1%}\n")
        f.write(f"\nOVERALL\n" + "-" * 40 + "\n")
        f.write(f"  Mean : {agg.get('avg_adherence_score', 'N/A')}\n")
        f.write(f"  Std  : {agg.get('std_adherence_score', 'N/A')}\n")
        f.write("=" * 70 + "\n")


class OracleSimulation:
    """20-week marathon evaluation simulation for the oracle arm."""

    # Where the arm writes (its log store and its evaluation outputs), and
    # the name its reports carry
    LOG_DIR  = LOG_DIR
    EVAL_DIR = EVAL_DIR
    TITLE    = "Oracle"
    RACE_DAY_ARM = "oracle"

    def __init__(self, world: run_world.WorldArg = run_world.DEFAULT, central_optimum_au_per_day: float = run_world.DEFAULT_C):
        self.world       = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        self.eval_dir    = self.EVAL_DIR
        self.constraint  = ConstraintLayer()
        self.store       = LogStore(log_dir=self.LOG_DIR)
        self.evaluator   = Evaluator(log_dir=self.LOG_DIR, eval_dir=self.EVAL_DIR)
        self._prev_actual:     Dict[str, float] = {}
        self._prev_prescribed: Dict[str, float] = {}
        self._prev_adherence:  Dict[str, float] = {}
        self._last_distance:   Dict[str, float] = {}
        self._injury_flags:    Dict[str, bool]  = {}

    def run(self, force_restart=False):
        # The evaluation store is emptied before every simulation: LogStore
        # appends, so a second run() would otherwise evaluate two runs' logs
        # as one. force_restart changes nothing here.
        self.store.clear_all()

        self.prepare()
        return self.simulate()

    def prepare(self, stores=None):
        """
        Everything in run() before the 20 weeks: load the cohort, split it
        and write the split log. The oracle trains nothing. The replicate
        matrix calls this once, then simulate() once per replicate.
        """
        # The stores the run reads; None is the study run
        stores = run_stores.prepare_stores(self, stores)
        profiles, training, simulation = run_stores.study_split(stores, load_profiles, build_training_split)
        _write_split_log(training, simulation, os.path.join(self.eval_dir, "training_split.txt"), self.TITLE)
        run_stores.mark_split_log(stores, os.path.join(self.eval_dir, "training_split.txt"))
        self._simulation = simulation

    def simulate(self, seed=None):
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

        weekly_metrics = []
        with replicate_seed(seed), self.store.buffered(), run_stores.weeks(self):
            for week in range(1, SIMULATION_WEEKS + 1):
                phase   = MARATHON_PHASE_SCHEDULE[week]
                metrics = self._run_week(simulation, week, phase)
                weekly_metrics.append(metrics)
                print(f"  Week {week:>2} [{phase:<5}]  "
                      f"adherence={metrics.avg_adherence_score:.4f}  "
                      f"compliance={metrics.full_compliance_rate:.1%}")

        # The race-day file, after week 20 (race_day_record.py)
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

    def _proposed_plan(
        self,
        p:          RunnerProfile,
        week:       int,
        phase:      str,
        candidate:  dict,
        day_plan:   dict,
        is_injured: bool,
    ) -> ProposedPlan:
        """The ProposedPlan every arm builds for one day of its weekly pick."""
        return ProposedPlan(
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

    def _play_week(
        self,
        p:          RunnerProfile,
        week:       int,
        phase:      str,
        candidates: List[dict],
        selected:   dict,
        wearable:   WearableData,
    ) -> List[DayOutcome]:
        """
        Play one runner-week with selected's activity type and RPE target
        on every active day of its own class (running or non-running), as every
        arm applies its weekly pick.

        Reads the per-runner state and writes nothing: the outcome of each
        day is returned, not logged, and no state or catalog dict is
        changed.
        """
        outcomes   = []
        is_injured = self._injury_flags[p.runner_id]
        counterfactual = self._physiology.of(p).fork()
        for candidate in candidates:
            if candidate["prescribed_activity_type"] == "rest":
                day_plan = candidate
            else:
                day_plan = stamp_day(candidate, selected)
            report = self.constraint.validate(
                self._proposed_plan(p, week, phase, candidate, day_plan, is_injured)
            )
            day = DayOutcome(report, *run_day(
                runner_physiology=counterfactual,
                profile=p,
                activity_type=report.corrected_activity_type,
                prescribed_distance_mi=report.corrected_distance_mi,
                prescribed_duration_min=report.corrected_duration_min,
                prescribed_rpe_target=report.corrected_rpe_target,
                week_number=week,
                day_number=candidate["day_number"],
                wearable=wearable,
            ))
            is_injured = (day.adherence_status == "injury")
            outcomes.append(day)
        return outcomes

    def _select_plan(
        self,
        p:          RunnerProfile,
        week:       int,
        phase:      str,
        candidates: List[dict],
        pool:       List[dict],
        wearable:   WearableData,
    ) -> Tuple[dict, List[DayOutcome]]:
        """
        Return the pool candidate whose week produces the highest total
        adherence, and that week's outcomes. Ties go to the earliest
        candidate in catalog order.
        """
        best, best_week, best_total = pool[0], None, -float("inf")
        for candidate in pool:
            outcomes = self._play_week(p, week, phase, candidates, candidate, wearable)
            total    = sum(day.adherence_score for day in outcomes)
            if total > best_total:
                best, best_week, best_total = candidate, outcomes, total
        return best, best_week

    def _run_week(self, simulation, week, phase):
        adh_sum = active_days = comply_count = total_active = 0

        for p in simulation:
            candidates = build_plan_catalog(week, phase, p)
            week_vol   = 0.0
            last_adh   = self._prev_adherence[p.runner_id]
            last_dist  = self._last_distance[p.runner_id]
            is_injured = self._injury_flags[p.runner_id]

            # Wearable data for this runner-week, passed to the adherence
            # simulator, as in every other arm.
            wearable = WearableSimulator.generate(p, week_number=week, day_number=1, record_date=simulated_date(week, 1))

            require_rest_withheld()   # HARNESS_OFFERS_REST_CANDIDATE (harness_action_space.py)
            active      = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool        = active if active else candidates
            selected, _ = self._select_plan(p, week, phase, candidates, pool, wearable)
            audit_for_sim(self).record_selection(p.runner_id, week, pool, selected)

            # Commit: the selected candidate, through the same day loop as
            # every other arm.
            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)
                if candidate["prescribed_activity_type"] == "rest":
                    day_plan = candidate
                else:
                    day_plan = stamp_day(candidate, selected)

                proposed = self._proposed_plan(
                    p, week, phase, candidate, day_plan, is_injured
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
                self.store.append(PerformanceLog(
                    **proposal_fields(proposed),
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
        return WeeklyMetrics(week, phase, round(avg_adh, 4), round(comply_rate, 4))


class HeuristicSimulation(OracleSimulation):
    """
    20-week marathon evaluation simulation for the heuristic arm, the
    runner-blind reference: the oracle's week loop, with a selection that
    reads the pool's composition only (module docstring, Heuristic).
    """

    LOG_DIR  = HEURISTIC_LOG_DIR
    EVAL_DIR = HEURISTIC_EVAL_DIR
    TITLE    = "Heuristic"
    RACE_DAY_ARM = "heuristic"

    def _select_plan(
        self,
        p:          RunnerProfile,
        week:       int,
        phase:      str,
        candidates: List[dict],
        pool:       List[dict],
        wearable:   WearableData,
    ) -> Tuple[dict, None]:
        """
        Return the first candidate of the pool's largest (activity type,
        RPE target) group, ties to the group that appears first in the
        pool, and no outcomes: nothing is played. p, week, phase,
        candidates and wearable are not read.
        """
        sizes: Dict[Tuple[str, int], int] = {}
        for c in pool:
            group = (c["prescribed_activity_type"], c["prescribed_rpe_target"])
            sizes[group] = sizes.get(group, 0) + 1
        largest = max(sizes, key=sizes.get)        # the first of equal sizes, in pool order
        return next(c for c in pool
                    if (c["prescribed_activity_type"], c["prescribed_rpe_target"]) == largest), None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Digital Talaria — Oracle Simulation")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    print("\n" + "=" * 60)
    print("  Oracle 20-Week Marathon Simulation")
    print("=" * 60)
    OracleSimulation().run(force_restart=args.restart)
