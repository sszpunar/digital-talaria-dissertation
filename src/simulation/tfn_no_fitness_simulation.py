"""
tfn_no_fitness_simulation.py
----------------------------
Digital Talaria - TFN Subtractive Ablation: No Fitness-Level Features
20-Week Evaluation Simulation

Subtractive ablation variant of the complete TFN architecture that excludes
runner fitness-level indicators from the runner feature vector consumed by
all TFN components.

Fitness-level fields zeroed for each runner:
    - vo2_proxy                  (aerobic capacity proxy)
    - weekly_mileage_baseline_mi (training volume baseline)
    - training_age_years         (running experience)

All seven TFN architectural components remain active. A deep copy of each
runner profile is created with these three fields set to 0.0 before any
component consumes them. The original profile is retained for adherence
simulation and plan catalog construction to preserve realistic outputs.

Comparison baseline: Complete TFN (M = 0.8141)
Research question:   RQ5 - To what extent do individual TFN architectural
                     components contribute to runner adherence score?

Directory layout:
    data/tfn_no_fitness/
        training_logs/
        evaluation/
            spss_export.csv     (one row per evaluation runner per week: 2,952 x 20)
            by_profile_type.csv
            by_phase.csv
            full_report.txt
        training_split.txt

References:
    Banister et al. (1975)      - physiological state encoder
    Velickovic et al. (2018)    - graph attention networks
    Vaswani et al. (2017)       - attention mechanism
    Gal & Ghahramani (2016)     - MC Dropout
    Caruana (1997)              - multi-task learning
    Sheikholeslami et al. (2021)- ablation study methodology
"""

from __future__ import annotations

import copy
import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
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

ABLATION_LABEL: str = "TFN-no-fitness"

ROOT_DIR: str = os.path.join("data", "tfn_no_fitness")
TRAINING_LOG_DIR: str = os.path.join(ROOT_DIR, "training_logs")
EVAL_DIR: str = os.path.join(ROOT_DIR, "evaluation")
MODEL_DIR: str = os.path.join(ROOT_DIR, "model")
SPLIT_PATH: str = os.path.join(ROOT_DIR, "training_split.txt")
SPSS_PATH: str = os.path.join(EVAL_DIR, "spss_export.csv")
BY_TYPE_PATH: str = os.path.join(EVAL_DIR, "by_profile_type.csv")
BY_PHASE_PATH: str = os.path.join(EVAL_DIR, "by_phase.csv")
REPORT_PATH: str = os.path.join(EVAL_DIR, "full_report.txt")

SIMULATION_WEEKS: int = 20
DAYS_PER_WEEK: int = 7
GLOBAL_RANDOM_SEED: int = 42

# Fields that comprise the composite fitness tier score
FITNESS_FIELDS_TO_ZERO: Tuple[str, ...] = (
    "vo2_proxy",
    "weekly_mileage_baseline_mi",
    "training_age_years",
)


# ---------------------------------------------------------------------------
# Fitness feature zeroing
# ---------------------------------------------------------------------------

def _zero_fitness_features(profile: RunnerProfile) -> RunnerProfile:
    """
    Return a deep copy of the runner profile with fitness-level fields
    set to 0.0.

    Fields zeroed:
        vo2_proxy                  - aerobic capacity proxy
        weekly_mileage_baseline_mi - training volume baseline
        training_age_years         - running experience

    All other profile fields are preserved unchanged. This isolates the
    contribution of fitness-level context specifically without altering
    other physiological or lifestyle attributes.

    Args:
        profile: Original RunnerProfile.

    Returns:
        Modified RunnerProfile copy with fitness fields zeroed.
    """
    modified = copy.deepcopy(profile)
    for field in FITNESS_FIELDS_TO_ZERO:
        if hasattr(modified, field):
            setattr(modified, field, 0.0)
    return modified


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
        f.write(f"Zeroed fields: {', '.join(FITNESS_FIELDS_TO_ZERO)}\n\n")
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
        f.write("Ablation: Fitness-level features zeroed.\n")
        f.write(f"Fields zeroed: {', '.join(FITNESS_FIELDS_TO_ZERO)}\n")
        f.write("All other TFN components and features active.\n\n")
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
    """
    Parse simulation runner IDs from the training split log file.

    Using the split log rather than load_profiles() minus training IDs
    ensures _evaluate_and_export() works correctly on both the fresh-run
    and already-complete branches, regardless of whether training_profiles
    is populated at call time.

    Args:
        split_path: Path to the training_split.txt file.

    Returns:
        List of runner ID strings for the simulation cohort.
    """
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

class TFNNoFitnessSimulation:
    """
    Runs the full 20-week evaluation simulation for the TFN-no-fitness
    subtractive ablation configuration.

    Uses the complete TFN recommender (TFNConfig.tfn()) but applies
    _zero_fitness_features() to each runner profile before passing it
    to select_plan() and to training data construction. The scorer
    therefore learns from and infers against fitness-zeroed profiles
    consistently.

    The original (unmodified) profile is used for adherence simulation
    and plan catalog construction to preserve realistic behavioral
    outputs independent of the plan selection mechanism.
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
        os.makedirs(MODEL_DIR, exist_ok=True)

        # Built in _train(), after _prepare_data() seeds NumPy, as TFN's and
        # TFN-no-constraint's are. The recommender holds its own generators,
        # seeded from self._seed as TFN's are, so the scorer's
        # epoch order is TFN's; its held-out runners are the shared set every
        # early-stopping arm holds out
        self._recommender: Optional[TFNRecommender] = None
        self._constraint = ConstraintLayer()
        self._store = LogStore(log_dir=os.path.join(ROOT_DIR, "logs"))
        self._evaluator = Evaluator(
            log_dir=os.path.join(ROOT_DIR, "logs"),
            eval_dir=EVAL_DIR,
        )

        self._prev_actual: Dict[str, float] = {}
        self._prev_prescribed: Dict[str, float] = {}
        self._prev_adherence: Dict[str, float] = {}
        self._last_distance: Dict[str, float] = {}
        self._rec_adherence: Dict[str, float] = {}   # the recommender's carry
        self._injury_flags: Dict[str, bool] = {}
        self._log_history: Dict[str, List[PerformanceLog]] = {}

    def _generate_training_logs(self, training: List[RunnerProfile]) -> None:
        """
        Generate shared independent training logs using fitness-zeroed
        profiles and rule-based selection.

        Zeroing is applied during log generation so that training
        conditions match inference conditions.
        Skips generation if logs already exist at the expected count.
        """
        store = LogStore(log_dir=TRAINING_LOG_DIR)
        existing = store.load_all_runners()
        expected = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK

        # Reuse only under a manifest matching on every field -- profiles, generator source, runners, count.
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

        training_zeroed = [_zero_fitness_features(p) for p in training]

        prev_actual = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
        prev_prescribed = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
        prev_adherence = {p.runner_id: 1.0 for p in training}
        injury_flags = {p.runner_id: False for p in training}
        physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))

        print(f"  [{ABLATION_LABEL}] Generating training logs for {len(training)} runners...")

        with store.buffered():
            for week in range(1, SIMULATION_WEEKS + 1):
                phase = MARATHON_PHASE_SCHEDULE[week]
                for profile_orig, profile_zeroed in zip(training, training_zeroed):
                    candidates = build_plan_catalog(week, phase, profile_orig)
                    # The runner-week's wearable record, which the evaluation weeks also pass the simulator
                    wearable = WearableSimulator.generate(profile_orig, week_number=week, day_number=1, record_date=simulated_date(week, 1))
                    week_vol = 0.0
                    last_adh = prev_adherence[profile_orig.runner_id]

                    for candidate in candidates:
                        candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)
                        # The week's arm-blind behavior pick, stamped as the evaluation weeks stamp it.
                        selected = stamp_day(candidate, behavior_pick(candidates, profile_orig.runner_id, week))

                        if candidate["prescribed_activity_type"] == "rest":
                            day_plan = candidate
                        else:
                            day_plan = {
                                **candidate,
                                "prescribed_activity_type": selected["prescribed_activity_type"],
                                "prescribed_rpe_target": selected["prescribed_rpe_target"],
                            }

                        proposed = ProposedPlan(
                            runner_id=profile_orig.runner_id,
                            week_number=week,
                            day_number=candidate["day_number"],
                            training_phase=phase,
                            proposed_activity_type=day_plan["prescribed_activity_type"],
                            proposed_distance_mi=day_plan["prescribed_distance_mi"],
                            proposed_duration_min=day_plan["prescribed_duration_min"],
                            proposed_rpe_target=day_plan["prescribed_rpe_target"],
                            proposed_weekly_volume_mi=day_plan["prescribed_weekly_volume_mi"],
                            previous_week_actual_volume_mi=prev_actual[profile_orig.runner_id],
                            previous_week_prescribed_volume_mi=prev_prescribed[profile_orig.runner_id],
                            adherence_score_last_week=prev_adherence[profile_orig.runner_id],
                            is_injured=injury_flags[profile_orig.runner_id],
                        )
                        report = constraint.validate(proposed)

                        (actual_dist, actual_dur, actual_rpe,
                         adh_status, adh_score) = run_day(
                            runner_physiology=physiology.of(profile_orig),
                            profile=profile_orig,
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

                        injury_flags[profile_orig.runner_id] = adh_status == "injury"

                        store.append(PerformanceLog(
                            **proposal_fields(proposed),   # the plan proposed to the constraint layer
                            runner_id=profile_orig.runner_id,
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

                    prev_actual[profile_orig.runner_id] = week_vol
                    prev_prescribed[profile_orig.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
                    prev_adherence[profile_orig.runner_id] = last_adh

        total = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
        print(f"  [{ABLATION_LABEL}] Training logs written: {total} entries -> {TRAINING_LOG_DIR}")
        log_provenance.write_manifest(store.log_dir, manifest)   # last: every log is written

    def _run_week(
        self,
        simulation: List[RunnerProfile],
        simulation_zeroed: List[RunnerProfile],
        week: int,
        phase: str,
    ) -> WeeklyMetrics:
        """
        Run one simulation week for all evaluation runners.

        Plan selection uses fitness-zeroed profiles. Adherence simulation
        and plan catalog construction use the original profiles to
        preserve realistic behavioral outputs.
        """
        adh_sum = 0.0
        active_days = 0
        comply_count = 0
        total_active = 0

        for profile_orig, profile_zeroed in zip(simulation, simulation_zeroed):
            candidates = build_plan_catalog(week, phase, profile_orig)
            week_vol = 0.0
            last_adh = self._prev_adherence[profile_orig.runner_id]
            last_dist = self._last_distance[profile_orig.runner_id]
            rec_adh   = self._rec_adherence[profile_orig.runner_id]   # the recommender's carry
            is_injured = self._injury_flags[profile_orig.runner_id]
            log_history = self._log_history[profile_orig.runner_id]

            wearable = WearableSimulator.generate(profile_orig, week_number=week, day_number=1, record_date=simulated_date(week, 1))

            require_rest_withheld()   # HARNESS_OFFERS_REST_CANDIDATE (harness_action_space.py)
            active_candidates = [
                c for c in candidates if c["prescribed_activity_type"] != "rest"
            ]
            pool = active_candidates if active_candidates else candidates

            # Plan selection uses fitness-zeroed profile
            selected = self._recommender.select_plan(
                profile=profile_zeroed,
                candidates=pool,
                log_history=log_history,
                prev_adherence=rec_adh,
                wearable=wearable,
            )
            audit_for_sim(self).record_selection(profile_orig.runner_id, week, pool, selected)

            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)

                if candidate["prescribed_activity_type"] == "rest":
                    day_plan = candidate
                else:
                    day_plan = stamp_day(candidate, selected)   # its own class only

                proposed = ProposedPlan(
                    runner_id=profile_orig.runner_id,
                    week_number=week,
                    day_number=candidate["day_number"],
                    training_phase=phase,
                    proposed_activity_type=day_plan["prescribed_activity_type"],
                    proposed_distance_mi=day_plan["prescribed_distance_mi"],
                    proposed_duration_min=day_plan["prescribed_duration_min"],
                    proposed_rpe_target=day_plan["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=day_plan["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=self._prev_actual[profile_orig.runner_id],
                    previous_week_prescribed_volume_mi=self._prev_prescribed[profile_orig.runner_id],
                    adherence_score_last_week=self._prev_adherence[profile_orig.runner_id],
                    is_injured=is_injured,
                )
                report = self._constraint.validate(proposed)
                audit_for_sim(self).record_correction(proposed, report)

                # Adherence simulation uses original profile
                (actual_dist, actual_dur, actual_rpe,
                 adh_status, adh_score) = run_day(
                    runner_physiology=self._physiology.of(profile_orig),
                    profile=profile_orig,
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
                    runner_id=profile_orig.runner_id,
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
                self._injury_flags[profile_orig.runner_id] = is_injured

            self._prev_actual[profile_orig.runner_id] = week_vol
            self._prev_prescribed[profile_orig.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
            self._prev_adherence[profile_orig.runner_id] = last_adh
            self._last_distance[profile_orig.runner_id] = last_dist
            self._rec_adherence[profile_orig.runner_id] = rec_adh
            self._log_history[profile_orig.runner_id] = log_history

        avg_adh = adh_sum / active_days if active_days > 0 else 0.0
        comply_rate = comply_count / total_active if total_active > 0 else 1.0
        return WeeklyMetrics(
            week_number=week,
            training_phase=phase,
            avg_adherence_score=round(avg_adh, 4),
            full_compliance_rate=round(comply_rate, 4),
        )

    def _evaluate_and_export(
        self,
        weekly_metrics: List[WeeklyMetrics],
        training_profiles: List[RunnerProfile],
    ) -> dict:
        """Evaluate results and export SPSS CSV and narrative report."""
        # Read simulation IDs from the split log so this works correctly
        # on both the fresh-run and already-complete branches, regardless
        # of whether training_profiles is populated.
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
        Execute the full 20-week simulation for TFN-no-fitness.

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
            return self._evaluate_and_export([], training)

        # The evaluation store is emptied before every simulation: LogStore appends, so a
        # second run() would otherwise evaluate two runs' logs as one. force_restart is refused
        # together with reevaluate_existing_logs=True (above); otherwise it changes nothing.
        self._store.clear_all()

        self._train(all_profiles, training)
        return self.simulate()

    def _prepare_data(self, stores=None) -> tuple:
        """
        Seed, load the cohort, split it and write the training logs: run()
        up to its skip check. Returns (all_profiles, training, simulation).
        """
        np.random.seed(self._seed)

        # The stores the run reads; None is the study run.
        # Split on the original profiles; fitness zeroing is applied at
        # consumption time, not at split time.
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
        # Train on fitness-zeroed profiles so scorer matches inference conditions
        all_profiles_zeroed = [_zero_fitness_features(p) for p in all_profiles]
        self._recommender.train(
            profiles=all_profiles_zeroed,
            log_dir=TRAINING_LOG_DIR,
            graph_pool=[_zero_fitness_features(p) for p in training],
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
        training, simulation = self._split
        if seed is not None and self._recommender.uq_wrapper is not None:
            self._recommender.uq_wrapper.reseed(seed)

        simulation_zeroed = [_zero_fitness_features(p) for p in simulation]
        # The scored runners' zeroed profiles are registered after training, as it trains on zeroed
        # profiles, for both cohorts
        run_stores.attach_scored(self._recommender, simulation_zeroed)

        self._physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))
        run_world.label_store(self._store.log_dir, self._physiology.world, self._physiology.central_optimum_au_per_day)

        for profile in simulation:
            self._prev_actual[profile.runner_id] = profile.weekly_mileage_baseline_mi
            self._prev_prescribed[profile.runner_id] = profile.weekly_mileage_baseline_mi
            self._prev_adherence[profile.runner_id] = 1.0
            self._last_distance[profile.runner_id] = 0.0
            self._rec_adherence[profile.runner_id] = 1.0
            self._injury_flags[profile.runner_id] = False
            self._log_history[profile.runner_id] = []

        weekly_metrics: List[WeeklyMetrics] = []
        print(f"\n[{ABLATION_LABEL}] Starting 20-week simulation...")

        with replicate_seed(seed), self._store.buffered(), run_stores.weeks(self):   # C's streams
            for week in range(1, SIMULATION_WEEKS + 1):
                phase = MARATHON_PHASE_SCHEDULE[week]
                metrics = self._run_week(simulation, simulation_zeroed, week, phase)
                weekly_metrics.append(metrics)
                print(
                    f"  [{ABLATION_LABEL}] Week {week:02d} [{phase:6s}]  "
                    f"adherence={metrics.avg_adherence_score:.4f}  "
                    f"compliance={metrics.full_compliance_rate:.4f}"
                )

        # The race-day file, after week 20 (race_day_record.py)
        race_day_record.write(self, ABLATION_LABEL, simulation, seed, training_seed=self._seed,
                              **run_stores.stores_kw(self))

        return self._evaluate_and_export(weekly_metrics, training)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Digital Talaria - TFN Subtractive Ablation: No Fitness-Level Features"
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
    print(f"  Zeroed fields: {', '.join(FITNESS_FIELDS_TO_ZERO)}")
    print("=" * 60)

    sim = TFNNoFitnessSimulation()
    report = sim.run(force_restart=args.restart)

    print(f"\n{'=' * 60}")
    print(f"  {ABLATION_LABEL} Complete")
    print(f"  Mean adherence: {report.get('aggregate', {}).get('avg_adherence_score', 0.0):.4f}")
    print(f"{'=' * 60}")