"""
tfn_simulation.py
-----------------
Digital Talaria - Talaria Fusion Network (TFN)
Full 20-Week Evaluation Simulation with Ablation Support

Executes the complete 20-week evaluation simulation across the
simulation cohort (every runner outside the training split) for every TFN ablation configuration in ALL_CONFIGS
(the leave-one-out set).

Structure mirrors xgb_simulation.py exactly. The only differences are:
    1. TFNRecommender replaces XGBRecommender
    2. select_plan() receives log_history, prev_adherence, and wearable
    3. WearableData is generated per runner-week. The adherence simulator
       and select_plan() always receive it; use_wearable decides only
       whether the scorer's runner context includes it
    4. _generate_training_logs() generates shared logs once for all configs
    5. TFNSimulation orchestrates every config in ALL_CONFIGS

ProposedPlan construction is IDENTICAL to xgb_simulation._run_week():
    - proposed_weekly_volume_mi  = day_plan["prescribed_weekly_volume_mi"]
    - adherence_score_last_week  = self._prev_adherence[p.runner_id]
    - weekly_volume_at_entry_mi stamp applied before building day_plan

References:
    Banister et al. (1975)     - physiological state encoder
    Velickovic et al. (2018)   - graph attention networks
    Vaswani et al. (2017)      - attention mechanism
    Gal & Ghahramani (2016)    - MC Dropout
    Gabbett (2016)             - injury risk and workload
    Caruana (1997)             - multi-task learning
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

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
from src.models.tfn import tfn_recommender as _tfr   # STUDY_LOAD_RATIO_RULES_ACT, read at construction
from src.models.tfn.tfn_recommender import (
    TFNRecommender, TFNConfig, ALL_CONFIGS, ALL_LABELS
)
from src.simulation.action_audit import audit_for_sim
from src.simulation.adherence_model import run_day
from src.simulation import run_world
from src.simulation import race_day_record   # the race-day file
from src.simulation import run_stores   # the stores a run reads
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed
from src.simulation.training_split import build_training_split
from src.simulation.output_reuse import reevaluation_requested

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

TFN_ROOT          = os.path.join("data", "tfn")
TRAINING_LOG_DIR  = os.path.join(TFN_ROOT, "training_logs")
SPLIT_PATH        = os.path.join(TFN_ROOT, "training_split.txt")

SIMULATION_WEEKS          = 20
DAYS_PER_WEEK             = 7
GLOBAL_RANDOM_SEED        = 42


# ---------------------------------------------------------------------------
# Rule-based selector for training log generation
# ---------------------------------------------------------------------------

def _rule_based_select(candidates: List[dict]) -> dict:
    """
    Select a candidate plan using a simple rule-based heuristic.
    Prefers active days over rest; among active days returns the first.
    Identical to xgb_simulation._rule_based_select().
    """
    active = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
    return active[0] if active else candidates[0]


# ---------------------------------------------------------------------------
# Weekly metrics dataclass
# ---------------------------------------------------------------------------

@dataclass
class WeeklyMetrics:
    week_number:          int
    training_phase:       str
    avg_adherence_score:  float
    full_compliance_rate: float
    config_label:         str


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _write_split_log(
    training:   List[RunnerProfile],
    simulation: List[RunnerProfile],
    path:       str,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Training runners ({len(training)}):\n")
        for p in training:
            f.write(f"  {p.runner_id}\n")
        f.write(f"\nSimulation runners ({len(simulation)}):\n")
        for p in simulation:
            f.write(f"  {p.runner_id}\n")


def _write_by_type_csv(report: dict, path: str) -> None:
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
    report:         dict,
    weekly_metrics: List[WeeklyMetrics],
    label:          str,
    path:           str,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"TFN Ablation Report - {label}\n")
        f.write("=" * 60 + "\n\n")
        # The keys Evaluator.evaluate returns.
        aggregate = report.get("aggregate", {})
        f.write(f"Overall mean adherence: {aggregate.get('avg_adherence_score', 0.0):.4f}\n")
        f.write(f"Runners evaluated:      {len(report.get('by_runner', {}))}\n\n")
        f.write("Weekly summary:\n")
        for wm in weekly_metrics:
            f.write(
                f"  Week {wm.week_number:02d} [{wm.training_phase:6s}]  "
                f"adherence={wm.avg_adherence_score:.4f}  "
                f"compliance={wm.full_compliance_rate:.4f}\n"
            )


# ---------------------------------------------------------------------------
# Per-configuration simulation
# ---------------------------------------------------------------------------

class TFNConfigSimulation:
    """
    Runs the 20-week simulation for a single TFN ablation configuration.

    Structure mirrors XGBSimulation exactly:
        - _generate_training_logs()  shared, called once by orchestrator
        - _run_week()               week loop, one runner at a time

    ProposedPlan construction is identical to xgb_simulation._run_week().
    """

    def __init__(self, config: TFNConfig, seed: int = GLOBAL_RANDOM_SEED,
                 label: Optional[str] = None, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C) -> None:
        self.config = config
        self.seed   = seed   # the training seed its race-day file names
        self.world  = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        # What names the directories and reports: the configuration's label,
        # or a replicate's own (replicate_matrix.TFN_REPLICATES)
        self.label  = label = label or config.label

        # Directory layout
        base             = os.path.join(TFN_ROOT, label)
        self.log_dir     = os.path.join(base, "logs")
        self.eval_dir    = os.path.join(base, "evaluation")
        self.model_dir   = os.path.join(TFN_ROOT, "model", label)
        self.spss_path   = os.path.join(self.eval_dir, "spss_export.csv")
        self.by_type_path = os.path.join(self.eval_dir, "by_profile_type.csv")
        self.by_phase_path = os.path.join(self.eval_dir, "by_phase.csv")
        self.report_path  = os.path.join(self.eval_dir, "full_report.txt")

        os.makedirs(self.log_dir,   exist_ok=True)
        os.makedirs(self.eval_dir,  exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        self.recommender = TFNRecommender(
            config=config, random_seed=seed,
            load_ratio_rules_act=_tfr.STUDY_LOAD_RATIO_RULES_ACT,   # the study's gate
            world=run_world.world_of(self),   # graph.npz records it
            central_optimum_au_per_day=run_world.optimum_of(self),   # and its C
        )
        self.constraint = ConstraintLayer()
        self.store      = LogStore(log_dir=self.log_dir)
        self.evaluator  = Evaluator(
            log_dir=self.log_dir, eval_dir=self.eval_dir
        )

        # Per-runner state — same fields as XGBSimulation
        self._prev_actual:     Dict[str, float] = {}
        self._prev_prescribed: Dict[str, float] = {}
        self._prev_adherence:  Dict[str, float] = {}
        self._last_distance:   Dict[str, float] = {}
        self._rec_adherence:   Dict[str, float] = {}   # the recommender's carry
        self._injury_flags:    Dict[str, bool]  = {}
        self._log_history:     Dict[str, List[PerformanceLog]] = {}

    def run(
        self,
        all_profiles:        List[RunnerProfile],
        training_profiles:   List[RunnerProfile],
        simulation_profiles: List[RunnerProfile],
        force_restart:       bool = False,
        *,
        reevaluate_existing_logs: bool = False,
        stores=None,
    ) -> dict:
        """
        Execute the full 20-week simulation for this configuration.

        run() always
        trains and simulates, as every other arm's run() does. The logs
        already on disk are re-evaluated instead only when the caller passes
        reevaluate_existing_logs=True (output_reuse.reevaluation_requested).
        """
        expected = len(simulation_profiles) * SIMULATION_WEEKS * DAYS_PER_WEEK
        if reevaluation_requested(reevaluate_existing_logs, force_restart,
                                  self.store, expected, self.label):
            run_world.require_store(self.store.log_dir, run_world.world_of(self), run_world.optimum_of(self))
            return self._evaluate_and_export([], training_profiles)

        # The evaluation store is emptied before every simulation: LogStore appends, so a
        # second run would otherwise evaluate two runs' logs as one. force_restart is refused
        # together with reevaluate_existing_logs=True (above); otherwise it changes nothing.
        self.store.clear_all()

        # Train
        if stores is None:
            self.train(all_profiles, training_profiles)
        else:
            self.train(all_profiles, training_profiles, stores=stores)

        return self.simulate(simulation_profiles, training_profiles)

    def train(
        self,
        all_profiles:      List[RunnerProfile],
        training_profiles: List[RunnerProfile],
        stores=None,
    ) -> None:
        """Train this configuration's recommender, as run() does before the 20 weeks. `stores`
        is the run's run_stores.RunStores (TFNSimulation.prepare's), kept for simulate. The
        recommender registers its pool only; simulate attaches the scored runners."""
        self._stores = stores
        # the logs are shared between configurations, never between worlds
        run_world.require_training_logs(TRAINING_LOG_DIR, run_world.world_of(self), run_world.optimum_of(self))
        self.recommender.train(
            profiles=all_profiles,
            log_dir=TRAINING_LOG_DIR,
            graph_pool=training_profiles,
        )

    def simulate(
        self,
        simulation_profiles: List[RunnerProfile],
        training_profiles:   List[RunnerProfile],
        seed:                Optional[int] = None,
        stores=None,
    ) -> dict:
        """
        The 20 weeks for simulation_profiles, then the evaluation and
        exports. seed is the replicate seed: it seeds the weeks (see
        seeding.replicate_seed) and restarts the MC Dropout masks'
        generator. None, as in run(), seeds nothing.
        """
        if seed is not None and self.recommender.uq_wrapper is not None:
            self.recommender.uq_wrapper.reseed(seed)
        if stores is not None:
            self._stores = stores
        # The scored runners are registered after training, for both cohorts
        run_stores.attach_scored(self.recommender, simulation_profiles)

        # Initialize per-runner state
        self._physiology = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))
        run_world.label_store(self.store.log_dir, self._physiology.world, self._physiology.central_optimum_au_per_day)
        for p in simulation_profiles:
            self._prev_actual[p.runner_id]     = p.weekly_mileage_baseline_mi
            self._prev_prescribed[p.runner_id] = p.weekly_mileage_baseline_mi
            self._prev_adherence[p.runner_id]  = 1.0
            self._last_distance[p.runner_id]   = 0.0
            self._rec_adherence[p.runner_id]   = 1.0
            self._injury_flags[p.runner_id]    = False
            self._log_history[p.runner_id]     = []

        # Simulate 20 weeks
        weekly_metrics: List[WeeklyMetrics] = []

        with replicate_seed(seed), self.store.buffered(), run_stores.weeks(self):   # C's streams
            for week in range(1, SIMULATION_WEEKS + 1):
                phase   = MARATHON_PHASE_SCHEDULE[week]
                metrics = self._run_week(simulation_profiles, week, phase)
                weekly_metrics.append(metrics)
                print(
                    f"  [{self.label}] Week {week:02d} [{phase:6s}]  "
                    f"adherence={metrics.avg_adherence_score:.4f}  "
                    f"compliance={metrics.full_compliance_rate:.4f}"
                )

        # The race-day file, after week 20 (race_day_record.py)
        race_day_record.write(self, self.label, simulation_profiles, seed, training_seed=self.seed,
                              **run_stores.stores_kw(self))

        return self._evaluate_and_export(weekly_metrics, training_profiles)

    def _run_week(
        self,
        simulation: List[RunnerProfile],
        week:       int,
        phase:      str,
    ) -> WeeklyMetrics:
        """
        Run one week for all simulation runners.

        ProposedPlan construction is IDENTICAL to xgb_simulation._run_week():
            candidate["weekly_volume_at_entry_mi"] stamped before day_plan
            proposed_weekly_volume_mi = day_plan["prescribed_weekly_volume_mi"]
            adherence_score_last_week = self._prev_adherence[p.runner_id]
        """
        adh_sum = active_days = comply_count = total_active = 0

        for p in simulation:
            candidates  = build_plan_catalog(week, phase, p)
            week_vol    = 0.0
            last_adh    = self._prev_adherence[p.runner_id]
            last_dist   = self._last_distance[p.runner_id]
            rec_adh     = self._rec_adherence[p.runner_id]   # the recommender's carry
            is_injured  = self._injury_flags[p.runner_id]
            log_history = self._log_history[p.runner_id]

            # Wearable data for this runner-week. The adherence simulator
            # and the recommender receive it in every configuration, so the
            # simulated runner does not depend on which configuration is
            # evaluated and the safety gate always has its check-in inputs;
            # component 5 (use_wearable) decides only whether the scorer's
            # runner context includes it
            wearable = WearableSimulator.generate(
                p, week_number=week, day_number=1, record_date=simulated_date(week, 1)
            )

            # TFN selects one plan for the week from all active candidates
            require_rest_withheld()   # HARNESS_OFFERS_REST_CANDIDATE (harness_action_space.py)
            active = [c for c in candidates
                      if c["prescribed_activity_type"] != "rest"]
            pool   = active if active else candidates

            selected = self.recommender.select_plan(
                profile=p,
                candidates=pool,
                log_history=log_history,
                prev_adherence=rec_adh,
                wearable=wearable,
            )
            audit_for_sim(self).record_selection(p.runner_id, week, pool, selected)

            # Execute each day — IDENTICAL pattern to xgb_simulation._run_week
            for candidate in candidates:
                # Stamp running accumulator before building day_plan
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
                    week_vol    += actual_dist
                    last_adh     = adh_score
                    last_dist    = actual_dist
                    adh_sum     += adh_score
                    active_days += 1
                    total_active += 1
                    if (report.progressive_overload_compliant and
                            report.periodization_compliant and
                            report.ten_percent_rule_compliant):
                        comply_count += 1

                is_injured = (adh_status == "injury")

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
                self.store.append(daily_log)
                log_history.extend(pf.observed([daily_log]))   # a missed session is a gap here; the store keeps it
                if pf.observed([daily_log]) and daily_log.prescribed_activity_type != "rest":
                    # the recommender's carry advances only on an observed non-rest entry, as the
                    # trainers' week-start carry does on the same view; _prev_adherence stays the constraint layer's
                    rec_adh = daily_log.adherence_score

                self._injury_flags[p.runner_id] = is_injured

            # Update per-runner state after week completes
            self._prev_actual[p.runner_id]     = week_vol
            self._prev_prescribed[p.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
            self._prev_adherence[p.runner_id]  = last_adh
            self._last_distance[p.runner_id]   = last_dist
            self._rec_adherence[p.runner_id]   = rec_adh
            self._log_history[p.runner_id]     = log_history

        avg_adh     = adh_sum / active_days if active_days > 0 else 0.0
        comply_rate = comply_count / total_active if total_active > 0 else 1.0
        return WeeklyMetrics(
            week_number=week,
            training_phase=phase,
            avg_adherence_score=round(avg_adh, 4),
            full_compliance_rate=round(comply_rate, 4),
            config_label=self.label,
        )

    def _evaluate_and_export(
        self,
        weekly_metrics:    List[WeeklyMetrics],
        training_profiles: List[RunnerProfile],
    ) -> dict:
        training_ids   = {p.runner_id for p in training_profiles}
        stores = run_stores.of(self)
        if stores is None:
            simulation_ids = [
                p.runner_id for p in load_profiles()
                if p.runner_id not in training_ids
            ]
        else:
            # the runners of stores.simulation, in the order the expression
            # above gives: at the default S's store order less training; on a confirmatory run C's store order
            scored = {p.runner_id for p in stores.simulation}
            ordered = stores.study_profiles if stores.cohort == "study" else stores.simulation
            simulation_ids = [p.runner_id for p in ordered if p.runner_id in scored]

        report = self.evaluator.evaluate(runner_ids=simulation_ids)

        _write_by_type_csv(report,  self.by_type_path)
        _write_by_phase_csv(report, self.by_phase_path)
        self.evaluator.export_spss_csv(
            path=self.spss_path, runner_ids=simulation_ids
        )
        _write_full_report(
            report, weekly_metrics, self.label, self.report_path
        )

        print(f"[OK] SPSS exported -> {self.spss_path}")
        print(f"[OK] Report written -> {self.report_path}")
        return report


# ---------------------------------------------------------------------------
# TFN Simulation Orchestrator
# ---------------------------------------------------------------------------

class TFNSimulation:
    """
    Orchestrates every TFN ablation configuration in ALL_CONFIGS.

    Generates shared training logs once, then runs each configuration
    in ALL_CONFIGS order.

    Usage:
        sim = TFNSimulation()
        sim.run()                    # every config in ALL_CONFIGS
        sim.run(configs=["TFN"])     # specific config only
    """

    def __init__(self, seed: int = GLOBAL_RANDOM_SEED,
                 world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C) -> None:
        self.world = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        self.seed = seed
        os.makedirs(TFN_ROOT,        exist_ok=True)
        os.makedirs(TRAINING_LOG_DIR, exist_ok=True)

    def _generate_training_logs(
        self,
        training: List[RunnerProfile],
    ) -> None:
        """
        Generate shared independent training logs for all TFN configurations.

        Uses rule-based selection — identical to xgb_simulation.
        Runs once; every ablation configuration shares these logs.
        """
        store    = LogStore(log_dir=TRAINING_LOG_DIR)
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
            print(
                f"  [TFN] Training logs exist ({expected} entries) — skipping."
            )
            return

        log_provenance.remove_manifest(store.log_dir)   # first: an interrupted generation leaves none
        store.clear_all()
        constraint = ConstraintLayer()

        prev_actual     = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
        prev_prescribed = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
        prev_adherence  = {p.runner_id: 1.0   for p in training}
        injury_flags    = {p.runner_id: False  for p in training}
        physiology      = PhysiologyCohort(world=run_world.world_of(self), central_optimum_au_per_day=run_world.optimum_of(self))

        print(f"  [TFN] Generating training logs for {len(training)} runners...")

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
                        # Stamp accumulator — identical to _run_week
                        candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)

                        # The week's arm-blind behavior pick, stamped as the evaluation weeks stamp it.
                        selected = stamp_day(candidate, behavior_pick(candidates, p.runner_id, week))

                        if candidate["prescribed_activity_type"] == "rest":
                            day_plan = candidate
                        else:
                            day_plan = {
                                **candidate,
                                "prescribed_activity_type": selected["prescribed_activity_type"],
                                "prescribed_rpe_target":    selected["prescribed_rpe_target"],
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
        print(f"  [TFN] Training logs written: {total} entries -> {TRAINING_LOG_DIR}")
        log_provenance.write_manifest(store.log_dir, manifest)   # last: every log is written

    def prepare(self, stores=None) -> tuple:
        """
        Everything in run() before the configurations: seed, load the
        cohort, split it and write the shared training logs. Returns
        (all_profiles, training, simulation). The replicate matrix calls
        this once per training seed, then one configuration's train()
        once and simulate() once per replicate.
        """
        np.random.seed(self.seed)

        # the stores the run reads (kept as self.stores); None is the study run
        self.stores = stores = run_stores.prepare_stores(self, stores)
        all_profiles, training, simulation = run_stores.study_split(stores, load_profiles, build_training_split)

        _write_split_log(training, simulation, SPLIT_PATH)
        run_stores.mark_split_log(stores, SPLIT_PATH)
        self._generate_training_logs(training)
        return all_profiles, training, simulation

    def run(
        self,
        configs:       Optional[List[str]] = None,
        force_restart: bool                = False,
        *,
        reevaluate_existing_logs: bool     = False,
    ) -> Dict[str, dict]:
        """
        Run every ablation configuration in ALL_CONFIGS, in that order.

        Args:
            configs:       Optional list of config labels to run.
                           If None, runs all of ALL_CONFIGS.
            force_restart: If True, clears logs before running.
            reevaluate_existing_logs: If True -- and only then -- each
                           configuration evaluates the logs already on
                           disk instead of simulating.

        Returns:
            Dict mapping config_label -> evaluation report.
        """
        all_profiles, training, simulation = self.prepare()

        target_labels = set(configs) if configs else None
        active_configs = [
            c for c in ALL_CONFIGS
            if target_labels is None or c.label in target_labels
        ]

        if not active_configs:
            print(f"No matching configs found. Available: {ALL_LABELS}")
            return {}

        reports: Dict[str, dict] = {}

        for config in active_configs:
            sim    = TFNConfigSimulation(config, seed=self.seed, world=run_world.world_of(self),
                                         central_optimum_au_per_day=run_world.optimum_of(self))
            report = sim.run(
                all_profiles=all_profiles,
                training_profiles=training,
                simulation_profiles=simulation,
                force_restart=force_restart,
                reevaluate_existing_logs=reevaluate_existing_logs,
                **({} if getattr(self, "stores", None) is None else {"stores": self.stores}),
            )
            reports[config.label] = report

        print(f"\n{'='*60}")
        print(f"  TFN Ablation Study Complete")
        print(f"  Configurations run: {[c.label for c in active_configs]}")
        print(f"{'='*60}")

        return reports


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Digital Talaria - TFN Ablation Simulation"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help=(
            "Specific ablation config to run. One of: "
            + ", ".join(ALL_LABELS) + ". "
            "If omitted, runs all of them."
        ),
    )
    parser.add_argument(
        "--restart", action="store_true",
        help="Clear simulation logs before running.",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Digital Talaria - TFN Ablation Simulation")
    print("=" * 60)

    sim     = TFNSimulation()
    configs = [args.config] if args.config else None
    sim.run(configs=configs, force_restart=args.restart)