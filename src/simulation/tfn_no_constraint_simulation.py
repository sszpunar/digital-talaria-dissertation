"""
tfn_no_constraint_simulation.py
-------------------------------
Digital Talaria - TFN Subtractive Ablation: No Constraint Layer
20-Week Evaluation Simulation

Subtractive ablation variant of the complete TFN architecture that removes
the constraint layer's progression and periodization rules from plan
execution:

    RQ1 - progressive overload, with its partial-adherence and abstention
          volume adjustments (constraint_layer.py, "Disruption handling
          (extends RQ1)")
    RQ2 - periodization
    RQ3 - 10% Rule

Each day's plan is executed as the TFN proposed it. Kept:
    - the TFN's safety gate (Component 8), part of the recommender
    - the constraint layer's injury protocol, a safety rule rather than a
      progression rule: on a day the runner is injured, the layer's
      correction applies as in every other arm

Everything else is the TFN arm's (tfn_simulation.py, config TFN): the same
plan catalog, the same training logs (rule-based selection through the
constraint layer, so the history the model learns from is unchanged), the
same graph pool, and the same seeding, construction and training order.
The trained model is therefore the TFN arm's, and the contrast is the
constraint layer at execution only.

Each day logs the executed plan with the constraint layer's verdict on it:
the same compliance flags every arm logs for its proposals. Here a False
flag marks a violation that was executed rather than corrected.

Directory layout:
    data/tfn_no_constraint/
        training_logs/
        logs/
        evaluation/
            spss_export.csv
            by_profile_type.csv
            by_phase.csv
            full_report.txt
        training_split.txt

Usage:
    python -m src.simulation.tfn_no_constraint_simulation --restart
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np

from src.data_gen.performance_log import (PerformanceLog, MARATHON_PHASE_SCHEDULE,
                                         proposal_fields)
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import behavior_pick, require_rest_withheld, stamp_day
from src.data_gen.log_store import LogStore
from src.data_gen import parity_features as pf   # the plan-makers' view of the log
from src.data_gen import log_provenance
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.profile_loader import load_profiles
from src.data_gen.wearable_data import WearableSimulator, simulated_date
from src.constraints.constraint_layer import ConstraintLayer, ConstraintReport, ProposedPlan
from src.evaluation.evaluator import Evaluator
from src.models.tfn.tfn_recommender import TFNConfig, TFNRecommender
from src.models.tfn import tfn_recommender as _tfr   # STUDY_LOAD_RATIO_RULES_ACT, read at construction
from src.simulation.adherence_model import run_day
from src.simulation import run_world
from src.simulation import race_day_record   # the race-day file
from src.simulation import run_stores   # the stores a run reads
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed
from src.simulation.training_split import build_training_split
from src.simulation.output_reuse import reevaluation_requested
from src.simulation.action_audit import audit_for_sim

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ABLATION_LABEL: str = "TFN-no-constraint"

ROOT_DIR: str = os.path.join("data", "tfn_no_constraint")
TRAINING_LOG_DIR: str = os.path.join(ROOT_DIR, "training_logs")
LOG_DIR: str = os.path.join(ROOT_DIR, "logs")
EVAL_DIR: str = os.path.join(ROOT_DIR, "evaluation")
SPLIT_PATH: str = os.path.join(ROOT_DIR, "training_split.txt")
SPSS_PATH: str = os.path.join(EVAL_DIR, "spss_export.csv")
BY_TYPE_PATH: str = os.path.join(EVAL_DIR, "by_profile_type.csv")
BY_PHASE_PATH: str = os.path.join(EVAL_DIR, "by_phase.csv")
REPORT_PATH: str = os.path.join(EVAL_DIR, "full_report.txt")

SIMULATION_WEEKS: int = 20
DAYS_PER_WEEK: int = 7
GLOBAL_RANDOM_SEED: int = 42


# ---------------------------------------------------------------------------
# Constraint layer without its progression and periodization rules
# ---------------------------------------------------------------------------

class NoConstraintLayer:
    """
    The constraint layer with its progression (RQ1, RQ3) and periodization
    (RQ2) corrections removed.

    validate() returns the ConstraintLayer's report on the proposed plan
    with the proposed values in place of the corrected ones, so the plan
    passes unchanged while the compliance flags and violation messages
    still record what the layer found. On a day the runner is injured the
    ConstraintLayer's report is returned as is: its injury protocol is
    kept.
    """

    def __init__(self) -> None:
        self._layer = ConstraintLayer()

    def validate(self, plan: ProposedPlan) -> ConstraintReport:
        report = self._layer.validate(plan)
        if report.disruption_scenario == "injury":
            return report
        return replace(
            report,
            corrected_activity_type=plan.proposed_activity_type,
            corrected_distance_mi=round(plan.proposed_distance_mi, 2),
            corrected_duration_min=round(plan.proposed_duration_min, 1),
            corrected_rpe_target=plan.proposed_rpe_target,
            corrected_weekly_volume_mi=round(plan.proposed_weekly_volume_mi, 2),
            progressive_overload_correction=None,
            periodization_correction=None,
            ten_percent_correction=None,
        )


# ---------------------------------------------------------------------------
# Rule-based selector for training log generation
# ---------------------------------------------------------------------------

def _rule_based_select(candidates: List[dict]) -> dict:
    """
    Select a candidate plan using a simple rule-based heuristic.
    Prefers active days over rest; among active days returns the first.
    Identical to tfn_simulation._rule_based_select().
    """
    active = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
    return active[0] if active else candidates[0]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class WeeklyMetrics:
    """Per-week simulation summary for progress reporting."""
    week_number: int
    training_phase: str
    avg_adherence_score: float
    full_compliance_rate: float


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _write_split_log(
    training: List[RunnerProfile],
    simulation: List[RunnerProfile],
    path: str,
) -> None:
    """Write training/simulation cohort assignment log to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Ablation: {ABLATION_LABEL}\n")
        f.write("Removed: constraint layer RQ1-RQ3 corrections at execution\n\n")
        f.write(f"Training runners ({len(training)}):\n")
        for profile in training:
            f.write(f"  {profile.runner_id}\n")
        f.write(f"\nSimulation runners ({len(simulation)}):\n")
        for profile in simulation:
            f.write(f"  {profile.runner_id}\n")


def _write_by_type_csv(report: dict, path: str) -> None:
    """Write per-profile-type adherence summary to CSV."""
    # The evaluator's dict, whole, as the five baselines write it.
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
    """Write per-training-phase adherence summary to CSV."""
    # The evaluator's dict, whole, as the five baselines write it.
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


def _write_full_report(
    report: dict,
    weekly_metrics: List[WeeklyMetrics],
    path: str,
) -> None:
    """Write full narrative simulation report to disk."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"TFN Subtractive Ablation Report - {ABLATION_LABEL}\n")
        f.write("=" * 60 + "\n\n")
        f.write("Ablation: constraint layer progression (RQ1, RQ3) and\n")
        f.write("periodization (RQ2) corrections removed at execution.\n")
        f.write("Kept: TFN safety gate; constraint layer injury protocol.\n\n")
        aggregate = report.get("aggregate", {})
        mean_adherence = aggregate.get("avg_adherence_score", 0.0)
        n_runners = aggregate.get("total_entries", 0) // (SIMULATION_WEEKS * DAYS_PER_WEEK)
        f.write(f"Overall mean adherence: {mean_adherence:.4f}\n")
        f.write(f"Runners evaluated:      {n_runners}\n\n")
        f.write("Weekly summary:\n")
        for wm in weekly_metrics:
            f.write(
                f"  Week {wm.week_number:02d} [{wm.training_phase:6s}]  "
                f"adherence={wm.avg_adherence_score:.4f}  "
                f"compliance={wm.full_compliance_rate:.4f}\n"
            )


def _read_simulation_ids_from_split_log(split_path: str) -> List[str]:
    """Parse simulation runner IDs from the training split log file."""
    simulation_ids: List[str] = []
    in_simulation_section = False
    with open(split_path, encoding="utf-8") as f:
        for line in f:
            if "Simulation runners" in line:
                in_simulation_section = True
                continue
            if in_simulation_section and line.strip():
                simulation_ids.append(line.strip())
    return simulation_ids


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

class TFNNoConstraintSimulation:
    """
    Runs the full 20-week evaluation simulation for the TFN-no-constraint
    subtractive ablation configuration.

    Uses the complete TFN recommender (TFNConfig.tfn()), trained as the TFN
    arm is, and executes each day's proposed plan through NoConstraintLayer
    instead of ConstraintLayer.
    """

    def __init__(self, seed: int = GLOBAL_RANDOM_SEED,
                 world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C) -> None:
        self.world = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        self._seed = seed
        os.makedirs(ROOT_DIR, exist_ok=True)
        os.makedirs(TRAINING_LOG_DIR, exist_ok=True)
        os.makedirs(EVAL_DIR, exist_ok=True)

        self._recommender: Optional[TFNRecommender] = None
        self._constraint = NoConstraintLayer()
        self._store = LogStore(log_dir=LOG_DIR)
        self._evaluator = Evaluator(log_dir=LOG_DIR, eval_dir=EVAL_DIR)

        self._prev_actual: Dict[str, float] = {}
        self._prev_prescribed: Dict[str, float] = {}
        self._prev_adherence: Dict[str, float] = {}
        self._last_distance: Dict[str, float] = {}
        self._rec_adherence: Dict[str, float] = {}   # the recommender's carry
        self._injury_flags: Dict[str, bool] = {}
        self._log_history: Dict[str, List[PerformanceLog]] = {}

    def _generate_training_logs(self, training: List[RunnerProfile]) -> None:
        """
        Generate independent training logs with rule-based selection through
        the constraint layer, identical to tfn_simulation's.

        The constraint layer stays here: these logs are the history the
        model learns from, and keeping them unchanged keeps the trained
        model the TFN arm's. Skips generation if logs already exist at the
        expected count.
        """
        store = LogStore(log_dir=TRAINING_LOG_DIR)
        existing = store.load_all_runners()
        expected = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK

        # And only under a manifest matching on every field -- profiles, generator source, runners, count.
        # Unresolvable or missing is a mismatch: the directory regenerates.
        manifest = dict(log_provenance.expected_manifest(__file__, training, expected),
                        **run_world.manifest_fields(run_world.world_of(self), run_world.optimum_of(self)))
        # Reuse only the training split's own runners, by id,
        # at full count -- never a directory of the right size holding others
        if (set(existing) == {p.runner_id for p in training}
                and sum(len(v) for v in existing.values()) == expected
                and log_provenance.manifest_matches(store.log_dir, manifest)):
            print(f"  [{ABLATION_LABEL}] Training logs exist ({expected} entries) - skipping.")
            return

        log_provenance.remove_manifest(store.log_dir)   # first: an interrupted generation leaves none
        store.clear_all()
        constraint = ConstraintLayer()

        prev_actual = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
        prev_prescribed = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
        prev_adherence = {p.runner_id: 1.0 for p in training}
        injury_flags = {p.runner_id: False for p in training}
        physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))

        print(f"  [{ABLATION_LABEL}] Generating training logs for {len(training)} runners...")

        with store.buffered():
            for week in range(1, SIMULATION_WEEKS + 1):
                phase = MARATHON_PHASE_SCHEDULE[week]
                for p in training:
                    candidates = build_plan_catalog(week, phase, p)
                    # The runner-week's wearable record, which the evaluation weeks also pass the simulator
                    wearable = WearableSimulator.generate(p, week_number=week, day_number=1, record_date=simulated_date(week, 1))
                    week_vol = 0.0
                    last_adh = prev_adherence[p.runner_id]

                    for candidate in candidates:
                        candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)
                        # The week's arm-blind behavior pick, stamped as the evaluation weeks stamp it.
                        selected = stamp_day(candidate, behavior_pick(candidates, p.runner_id, week))

                        if candidate["prescribed_activity_type"] == "rest":
                            day_plan = candidate
                        else:
                            day_plan = {
                                **candidate,
                                "prescribed_activity_type": selected["prescribed_activity_type"],
                                "prescribed_rpe_target": selected["prescribed_rpe_target"],
                            }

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
                            previous_week_actual_volume_mi=prev_actual[p.runner_id],
                            previous_week_prescribed_volume_mi=prev_prescribed[p.runner_id],
                            adherence_score_last_week=prev_adherence[p.runner_id],
                            is_injured=injury_flags[p.runner_id],
                        )
                        report = constraint.validate(proposed)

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
                            last_adh = adh_score

                        injury_flags[p.runner_id] = adh_status == "injury"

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

                    prev_actual[p.runner_id] = week_vol
                    prev_prescribed[p.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
                    prev_adherence[p.runner_id] = last_adh

        total = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
        print(f"  [{ABLATION_LABEL}] Training logs written: {total} entries -> {TRAINING_LOG_DIR}")
        log_provenance.write_manifest(store.log_dir, manifest)   # last: every log is written

    def _run_week(
        self,
        simulation: List[RunnerProfile],
        week: int,
        phase: str,
    ) -> WeeklyMetrics:
        """
        Run one simulation week for all evaluation runners.

        Identical to tfn_simulation.TFNConfigSimulation._run_week() except
        that each day's plan goes through NoConstraintLayer.
        """
        assert self._recommender is not None
        adh_sum = 0.0
        active_days = 0
        comply_count = 0
        total_active = 0

        for p in simulation:
            candidates = build_plan_catalog(week, phase, p)
            week_vol = 0.0
            last_adh = self._prev_adherence[p.runner_id]
            last_dist = self._last_distance[p.runner_id]
            rec_adh   = self._rec_adherence[p.runner_id]   # the recommender's carry
            is_injured = self._injury_flags[p.runner_id]
            log_history = self._log_history[p.runner_id]

            wearable = WearableSimulator.generate(p, week_number=week, day_number=1, record_date=simulated_date(week, 1))

            require_rest_withheld()   # HARNESS_OFFERS_REST_CANDIDATE (harness_action_space.py)
            active_candidates = [
                c for c in candidates if c["prescribed_activity_type"] != "rest"
            ]
            pool = active_candidates if active_candidates else candidates

            selected = self._recommender.select_plan(
                profile=p,
                candidates=pool,
                log_history=log_history,
                prev_adherence=rec_adh,
                wearable=wearable,   # the gate's input; the context drops it without use_wearable
            )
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
                report = self._constraint.validate(proposed)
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
                    week_vol += actual_dist
                    last_adh = adh_score
                    last_dist = actual_dist
                    adh_sum += adh_score
                    active_days += 1
                    total_active += 1
                    if (
                        report.progressive_overload_compliant
                        and report.periodization_compliant
                        and report.ten_percent_rule_compliant
                    ):
                        comply_count += 1

                is_injured = adh_status == "injury"

                daily_log = PerformanceLog(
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
                )
                self._store.append(daily_log)
                log_history.extend(pf.observed([daily_log]))   # a missed session is a gap here; the store keeps it
                if pf.observed([daily_log]) and daily_log.prescribed_activity_type != "rest":
                    # The recommender's carry advances only on an observed non-rest entry, as the
                    # trainers' week-start carry does on the same view; _prev_adherence stays the constraint layer's
                    rec_adh = daily_log.adherence_score
                self._injury_flags[p.runner_id] = is_injured

            self._prev_actual[p.runner_id] = week_vol
            self._prev_prescribed[p.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
            self._prev_adherence[p.runner_id] = last_adh
            self._last_distance[p.runner_id] = last_dist
            self._rec_adherence[p.runner_id] = rec_adh
            self._log_history[p.runner_id] = log_history

        avg_adh = adh_sum / active_days if active_days > 0 else 0.0
        comply_rate = comply_count / total_active if total_active > 0 else 1.0
        return WeeklyMetrics(
            week_number=week,
            training_phase=phase,
            avg_adherence_score=round(avg_adh, 4),
            full_compliance_rate=round(comply_rate, 4),
        )

    def _evaluate_and_export(self, weekly_metrics: List[WeeklyMetrics]) -> dict:
        """Evaluate results and export SPSS CSV and narrative report."""
        simulation_ids = _read_simulation_ids_from_split_log(SPLIT_PATH)

        report = self._evaluator.evaluate(runner_ids=simulation_ids)
        _write_by_type_csv(report, BY_TYPE_PATH)
        _write_by_phase_csv(report, BY_PHASE_PATH)
        self._evaluator.export_spss_csv(path=SPSS_PATH, runner_ids=simulation_ids)
        _write_full_report(report, weekly_metrics, REPORT_PATH)

        print(f"[OK] SPSS exported  -> {SPSS_PATH}")
        print(f"[OK] Report written -> {REPORT_PATH}")
        return report

    def run(self, force_restart: bool = False, *,
            reevaluate_existing_logs: bool = False) -> dict:
        """
        Execute the full 20-week simulation for TFN-no-constraint.

        Seeding, training log generation, recommender construction and
        training follow tfn_simulation.TFNSimulation.run() for the TFN
        config, in that order. The TFN's components seed and draw from
        NumPy's global generator when they are constructed and trained, so
        the order is what makes the trained model the TFN arm's.

        Args:
            force_restart: If True, clears logs and reruns from scratch.
            reevaluate_existing_logs: If True -- and only then -- evaluate
                the evaluation logs already on disk instead of simulating
                (output_reuse.reevaluation_requested).

        Returns:
            Evaluation report dict.
        """
        all_profiles, training, simulation = self._prepare_data()

        # No automatic skip -- run() simulates, as every other arm's run() does -- unless
        # the caller asked to re-evaluate the logs already on disk
        expected = len(simulation) * SIMULATION_WEEKS * DAYS_PER_WEEK
        if reevaluation_requested(reevaluate_existing_logs, force_restart,
                                  self._store, expected, ABLATION_LABEL):
            run_world.require_store(self._store.log_dir, run_world.world_of(self), run_world.optimum_of(self))
            return self._evaluate_and_export([])

        # The evaluation store is emptied before every simulation, because LogStore appends.
        # force_restart is refused together with reevaluate_existing_logs=True (above); otherwise it
        # changes nothing.
        self._store.clear_all()

        self._train(all_profiles, training)
        return self.simulate()

    def _prepare_data(self, stores=None) -> tuple:
        """
        Seed, load the cohort, split it and write the training logs: run()
        up to its skip check. Returns (all_profiles, training, simulation).
        """
        np.random.seed(self._seed)

        # the stores the run reads; None is the study run
        stores = run_stores.prepare_stores(self, stores)
        all_profiles, training, simulation = run_stores.study_split(stores, load_profiles, build_training_split)

        _write_split_log(training, simulation, SPLIT_PATH)
        run_stores.mark_split_log(stores, SPLIT_PATH)
        self._generate_training_logs(training)
        self._split = (training, simulation)
        return all_profiles, training, simulation

    def _train(self, all_profiles, training) -> None:
        """Construct and train the recommender, as run() does after its skip check."""
        self._recommender = TFNRecommender(
            config=TFNConfig.tfn(),
            random_seed=self._seed,
            load_ratio_rules_act=_tfr.STUDY_LOAD_RATIO_RULES_ACT,   # the study's gate
            world=run_world.world_of(self),   # graph.npz records it
            central_optimum_au_per_day=run_world.optimum_of(self),   # and its C
        )
        self._recommender.train(
            profiles=all_profiles,
            log_dir=TRAINING_LOG_DIR,
            graph_pool=training,
        )

    def prepare(self, stores=None) -> None:
        """
        run() up to the 20 weeks, without its skip check: seed, load the
        cohort, split it, write the training logs and train. The replicate
        matrix calls this once per training seed, then simulate() once per
        replicate.
        """
        all_profiles, training, _ = self._prepare_data(stores)
        self._train(all_profiles, training)

    def simulate(self, seed: Optional[int] = None) -> dict:
        """
        The 20 weeks for the runners _prepare_data() split off, then the
        evaluation and exports. seed is the replicate seed: it seeds the
        weeks (see seeding.replicate_seed) and restarts the MC Dropout
        masks' generator. None, as in run(), seeds nothing.
        """
        _, simulation = self._split
        if seed is not None and self._recommender.uq_wrapper is not None:
            self._recommender.uq_wrapper.reseed(seed)
        # The scored runners are registered after training, for both cohorts
        run_stores.attach_scored(self._recommender, simulation)

        self._physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))
        run_world.label_store(self._store.log_dir, self._physiology.world, self._physiology.central_optimum_au_per_day)

        for p in simulation:
            self._prev_actual[p.runner_id] = p.weekly_mileage_baseline_mi
            self._prev_prescribed[p.runner_id] = p.weekly_mileage_baseline_mi
            self._prev_adherence[p.runner_id] = 1.0
            self._last_distance[p.runner_id] = 0.0
            self._rec_adherence[p.runner_id] = 1.0
            self._injury_flags[p.runner_id] = False
            self._log_history[p.runner_id] = []

        weekly_metrics: List[WeeklyMetrics] = []
        print(f"\n[{ABLATION_LABEL}] Starting 20-week simulation...")

        with replicate_seed(seed), self._store.buffered(), run_stores.weeks(self):   # C's streams
            for week in range(1, SIMULATION_WEEKS + 1):
                phase = MARATHON_PHASE_SCHEDULE[week]
                metrics = self._run_week(simulation, week, phase)
                weekly_metrics.append(metrics)
                print(
                    f"  [{ABLATION_LABEL}] Week {week:02d} [{phase:6s}]  "
                    f"adherence={metrics.avg_adherence_score:.4f}  "
                    f"compliance={metrics.full_compliance_rate:.4f}"
                )

        # The race-day file, after week 20 (race_day_record.py)
        race_day_record.write(self, ABLATION_LABEL, simulation, seed, training_seed=self._seed,
                              **run_stores.stores_kw(self))

        return self._evaluate_and_export(weekly_metrics)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Digital Talaria - TFN Subtractive Ablation: No Constraint Layer"
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Clear simulation logs before running.",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Digital Talaria - TFN Subtractive Ablation")
    print(f"  Configuration: {ABLATION_LABEL}")
    print("=" * 60)

    sim = TFNNoConstraintSimulation()
    report = sim.run(force_restart=args.restart)

    print(f"\n{'=' * 60}")
    print(f"  {ABLATION_LABEL} Complete")
    print(f"  Mean adherence: {report.get('aggregate', {}).get('avg_adherence_score', 0.0):.4f}")
