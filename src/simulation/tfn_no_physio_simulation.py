"""
tfn_no_physio_simulation.py
---------------------------
Digital Talaria - TFN Subtractive Ablation: No Physiological Encoder
20-Week Evaluation Simulation

Subtractive ablation variant of the complete TFN architecture that zeros
the Banister physiological state vector before concatenation into the
runner context vector passed to the cross-attention scorer.

All seven TFN architectural components remain active. The Banister encoder
still executes and computes fitness, fatigue, and readiness values, but its
3-dimensional output is replaced with a zero vector before downstream
consumption. This isolates the contribution of the physiological state
signal independently of the encoder's structural presence.

Comparison baseline: Complete TFN (M = 0.8141)
Research question:   RQ5 - To what extent do individual TFN architectural
                     components contribute to runner adherence score?

Directory layout:
    data/tfn_no_physio/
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

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.data_gen.training_load import is_running
from src.data_gen.performance_log import (PerformanceLog, MARATHON_PHASE_SCHEDULE,
                                         proposal_fields, proposed_plan)
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import behavior_pick, require_rest_withheld, stamp_day
from src.data_gen.log_store import LogStore
from src.data_gen import log_provenance
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import load_profiles, require_profiles
from src.data_gen.wearable_data import WearableSimulator, simulated_date
from src.data_gen.validation_runners import validation_runners
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.evaluation.evaluator import Evaluator
from src.models.tfn.anomaly_detector import AnomalyDetector
from src.models.tfn.banister_encoder import BanisterEncoder
from src.models.tfn.contraindication_engine import ContraindicationEngine, build_simulation_checkin
from src.models.tfn.cross_attention_scorer import _plan_features
from src.models.tfn.graph_encoder import GraphEncoder, GRAPH_OUT_DIM, response_rows
from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer
from src.models.tfn.tfn_recommender import (
    gate_device_record, gate_wearable_history, pool_without, profile_features_by_runner, PROFILE_FEATURE_DIM,
    require_log_runners_are_pool,
    build_safety_gate, gate_routes,
    record_gate,
)
from src.models.tfn import tfn_recommender as _tfr   # STUDY_LOAD_RATIO_RULES_ACT, read at construction
from src.models.tfn.uncertainty import MCDropoutWrapper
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

ABLATION_LABEL: str = "TFN-no-physio"

ROOT_DIR: str = os.path.join("data", "tfn_no_physio")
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
        f.write("Ablation: Banister physiological state vector zeroed.\n")
        f.write("All other TFN components active.\n\n")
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


# ---------------------------------------------------------------------------
# No-physio recommender
# ---------------------------------------------------------------------------

class TFNNoPhysioRecommender:
    """
    TFN recommender with Banister physiological state vector zeroed.

    Wraps the complete TFN component set but overrides context construction
    to replace the Banister state output with a zero vector before
    concatenation into the runner context passed to the cross-attention
    scorer. All other components (graph encoder, scorer, MC Dropout,
    wearable, multi-head, safety gate) remain fully active.

    Training data is constructed using the same zeroed context so that
    training and inference conditions are consistent.
    """

    # The class default is the product's gate, as TFNRecommender's, for an
    # instance built without __init__
    load_ratio_rules_act: bool = True
    # True only while train() builds the scorer's rows, as TFNRecommender's
    _graph_rows: bool = False

    def __init__(self, random_seed: int = GLOBAL_RANDOM_SEED, load_ratio_rules_act: bool = True) -> None:
        """load_ratio_rules_act: as TFNRecommender's. TFNNoPhysioSimulation
        passes STUDY_LOAD_RATIO_RULES_ACT, False: the study's gate."""
        if not isinstance(load_ratio_rules_act, bool):
            raise TypeError(f"load_ratio_rules_act must be True or False, not {load_ratio_rules_act!r}")
        self._random_seed = random_seed
        self.load_ratio_rules_act = load_ratio_rules_act
        self._trained = False
        self.held_out_runners = frozenset()   # set by train()

        self._banister_encoder = BanisterEncoder()
        self._graph_encoder = GraphEncoder(random_seed=random_seed)
        self._scorer = MultiheadCrossAttentionScorer(random_seed=random_seed)
        self._uq_wrapper: Optional[MCDropoutWrapper] = None
        self._anomaly_detector: Optional[AnomalyDetector] = None
        self._contraindication_engine: Optional[ContraindicationEngine] = None
        self._profile_features: Dict[str, np.ndarray] = {}

    @property
    def is_trained(self) -> bool:
        return self._trained

    def _build_runner_context(
        self,
        profile: RunnerProfile,
        log_history: List[PerformanceLog],
        read_day: Tuple[int, int],
    ) -> np.ndarray:
        """
        Build the RUNNER_CONTEXT_DIM-dimensional runner context vector with
        the Banister physiological state component zeroed.
        TFNRecommender._build_runner_context gives the layout. The parity
        features are appended last, as there.

        The Banister encoder executes normally but its output is discarded
        and replaced with np.zeros(3). The graph encoder embedding (32
        floats) and the profile features (19 floats, as
        TFNRecommender._build_runner_context builds them) are unchanged.

        Returns:
            float32 ndarray of shape (RUNNER_CONTEXT_DIM,) where indices 0-2 are always 0.
        """
        # Execute encoder but suppress output. It reads the log only
        self._banister_encoder.compute_state(log_history, as_of_day=pf.day_index(*read_day))
        zeroed_banister = np.zeros(3, dtype=np.float32)

        if not self._graph_rows:
            # A runner the graph was not fitted on raises, and encode() refuses an untrained block
            require_profiles([profile.runner_id], self._graph_encoder._runner_index,
                             "the graph train() registered")
            graph_embedding = self._graph_encoder.encode(profile.runner_id)
        else:
            # While train() builds the scorer's rows: a placeholder the scorer overwrites with g
            graph_embedding = np.zeros(GRAPH_OUT_DIM, dtype=np.float32)

        # A runner with no profile features raises
        require_profiles([profile.runner_id], self._profile_features,
                         "the profile features train() built")
        profile_features = self._profile_features[profile.runner_id]

        parity = pf.parity_vector(log_history, *read_day)   # as TFNRecommender
        return np.concatenate(
            [zeroed_banister, graph_embedding, profile_features, parity]
        ).astype(np.float32)

    # Registration after training, as TFNRecommender's
    def attach_ready(self) -> bool:
        return getattr(self, "_attach_reference", None) is not None

    def is_registered(self, runner_id: str) -> bool:
        return (runner_id in getattr(self, "_attach_pool_ids", frozenset())
                or runner_id in getattr(self, "_attached_ids", set()))

    def attach(self, profiles: List[RunnerProfile]) -> None:
        """The scored runners, registered after training against the stored pool statistics (graph and profile
        features); add-only; refuses before train, a pool runner, a runner attached twice, and a repeat."""
        if not self.attach_ready():
            raise RuntimeError("attach before train")
        profiles = list(profiles)
        ids = [p.runner_id for p in profiles]
        if len(set(ids)) != len(ids):
            raise ValueError("attach repeats a runner")
        pool = sorted(set(ids) & self._attach_pool_ids)
        if pool:
            raise ValueError(f"refused: {len(pool)} pool runner(s) attached, first {pool[:3]}")
        twice = sorted(set(ids) & self._attached_ids)
        if twice:
            raise ValueError(f"refused: {len(twice)} runner(s) attached twice, first {twice[:3]}")
        self._graph_encoder.attach(profiles)
        self._profile_features.update(profile_features_by_runner(profiles, self._attach_reference))
        self._attached_ids.update(ids)

    def train(
        self,
        profiles: List[RunnerProfile],
        log_dir: str,
        graph_pool: Optional[List[RunnerProfile]] = None,
    ) -> None:
        """
        Train all TFN components from pre-simulation training logs.

        Uses _build_runner_context() (zeroed physio) for training data
        construction so scorer learns from zeroed context, matching
        inference conditions exactly. graph_pool is the cohort the graph
        encoder builds its graph over (the pre-training cohort); every
        other runner in profiles is attached to it. Defaults to profiles.
        Each training day's context reads the log, the graph and the profile
        only; no device record (TFNRecommender.train).
        The held-out runners are validation_runners of the
        log's runners; the graph and the profile features are fitted on
        graph_pool without them, and the scorer early-stops on them, as in
        TFNRecommender.train.
        The same graph block as TFN's, trained
        end to end through this pipeline's scorer, its response table from
        the pool runners' scorer rows; graph_pool is required.
        """
        if graph_pool is None:
            raise ValueError("graph_pool is required with the graph block: the training runners")
        n_steps = 8
        print(f"\n[{ABLATION_LABEL}] Training pipeline starting...")
        print("  Ablation: Banister state vector zeroed at context build.")

        # the shared held-out runners, as TFNRecommender.train
        store = LogStore(log_dir=log_dir)
        all_logs = store.load_all_runners()
        self.held_out_runners = validation_runners(all_logs) if all_logs else frozenset()
        fit_pool = pool_without(profiles, graph_pool, self.held_out_runners)
        # the pool only is registered (graph_pool is required); the scored
        # runners are attached after training (attach), as TFNRecommender.train
        registered = list(graph_pool)
        self._attach_reference = list(fit_pool) if fit_pool is not None else list(registered)
        self._attach_pool_ids = frozenset(p.runner_id for p in registered)
        self._attached_ids = set()

        # Step 1: Graph encoder
        print(f"  [1/{n_steps}] Building the graph (trained with the scorer at step 3)...")
        self._graph_encoder.fit(registered, pool=fit_pool)

        # Step 2: Build scorer training data using zeroed physio context
        self._profile_features = profile_features_by_runner(registered, self._attach_reference)
        print(f"  [2/{n_steps}] Building scorer training data from {log_dir}...")
        profile_map = {p.runner_id: p for p in profiles}
        runner_context_rows: List[np.ndarray] = []
        plan_feature_rows: List[np.ndarray] = []
        target_rows: List[float] = []
        runner_id_rows: List[str] = []

        # A log runner with no profile raises: skipping it silently would drop
        # it from this arm's training rows
        require_profiles(all_logs, profile_map, "the profiles passed to TFNNoPhysioRecommender.train")
        if all_logs:   # after the profile refusal
            require_log_runners_are_pool(all_logs, graph_pool)
        # columns 3-34 of these contexts are a placeholder the scorer fills with g
        self._graph_rows = True
        try:
            for runner_id, logs in all_logs.items():
                logs = pf.observed(logs)   # the plan-makers' view, rows and inputs alike
                profile = profile_map[runner_id]   # required above: every log runner has a profile
                for log in logs:
                    if log.prescribed_activity_type == "rest":
                        # rest is in no arm's selection pool and scores 1.0 by construction
                        # (adherence_model.simulate_adherence), so it is not a training row; logreg's criterion, as TFNRecommender.train
                        continue
                    # The missed-session filter is the view on the entry list, so a missed session is neither a row
                    # nor in any row's inputs.
                    # The week's selection-time context, as TFNRecommender.train
                    prior_logs = [
                        ll for ll in logs
                        if ll.week_number < log.week_number
                    ]
                    context = self._build_runner_context(profile, prior_logs, (log.week_number, 1))
                    # the plan proposed, not the corrected plan executed
                    plan_features = _plan_features({**log.__dict__, **proposed_plan(log)})
                    runner_context_rows.append(context)
                    plan_feature_rows.append(plan_features)
                    target_rows.append(log.adherence_score)
                    runner_id_rows.append(runner_id)
        finally:
            self._graph_rows = False

        if not runner_context_rows:
            raise RuntimeError(
                f"No training data found in {log_dir}. Run pre-simulation first."
            )

        runner_contexts = np.stack(runner_context_rows).astype(np.float32)
        plan_features_arr = np.stack(plan_feature_rows).astype(np.float32)
        targets = np.array(target_rows, dtype=np.float32)
        print(f"  [2/{n_steps}] Training data: {len(targets)} entries.")
        # R from the pool runners' rows, the rows the scorer trains on
        self._graph_encoder.fit_responses({r: response_rows(l) for r, l in all_logs.items()})

        # Step 3: Train scorer
        print(f"  [3/{n_steps}] Training MultiheadCrossAttentionScorer...")
        self._scorer.train(runner_contexts, plan_features_arr, targets, groups=np.array(runner_id_rows),
                           held_out=self.held_out_runners,   # the shared held-out runners
                           graph=self._graph_encoder)   # trained end to end

        # Step 4: UQ wrapper
        print(f"  [4/{n_steps}] Fitting MC Dropout uncertainty wrapper...")
        self._uq_wrapper = MCDropoutWrapper(
            self._scorer, n_passes=50, random_seed=self._random_seed
        )

        # Steps 5-6: Stateless components
        print(f"  [5/{n_steps}] Wearable integration - none: no component reads the device record's "
              f"recovery, sleep or training load.")
        for step, name in [
            (6, "Multi-head attention"),
        ]:
            print(f"  [{step}/{n_steps}] {name} - active (no separate training step).")

        # Step 7: Multi-task scoring is not a component (tfn_recommender docstring)
        print(f"  [7/{n_steps}] Multi-task scoring - none: no labels for its heads.")

        # Step 8: Safety gate (TFNRecommender.train): no audit directory, records returned, not written
        print(f"  [8/{n_steps}] Safety gate (ContraindicationEngine, AnomalyDetector) active; load-ratio rules "
              f"{'acting' if self.load_ratio_rules_act else 'dormant (study)'}.")
        self._contraindication_engine, self._anomaly_detector = build_safety_gate(self.load_ratio_rules_act)

        self._trained = True
        print(f"\n[{ABLATION_LABEL}] Training complete.")

    def select_plan(
        self,
        profile: RunnerProfile,
        candidates: List[dict],
        log_history: List[PerformanceLog],
        prev_adherence: float,
        wearable=None,
    ) -> dict:
        """
        Select the best candidate plan using zeroed physiological context.

        Mirrors TFNRecommender.select_plan() with full config, substituting
        _build_runner_context() for context construction.
        """
        if not self._trained:
            raise RuntimeError(
                f"{ABLATION_LABEL} must be trained before calling select_plan()."
            )

        read_day       = pf.pool_read_day(candidates)   # (week, 1); also the gate's Banister read
        runner_context = self._build_runner_context(profile, log_history, read_day)

        # Safety gate pre-filter: the ContraindicationEngine first, then the
        # AnomalyDetector, as TFNRecommender.select_plan()
        if self._anomaly_detector is not None:
            week_num = candidates[0].get("week_number", 1) if candidates else 1
            rest = False
            rule = None   # the rule that routes the week, for record_gate
            device = gate_device_record(wearable, self.load_ratio_rules_act)   # ACWR only; none in a study run
            if self._contraindication_engine is not None:
                checkin = build_simulation_checkin(
                    profile, week_number=week_num, day_number=1, wearable=device,
                    checkin_date=simulated_date(week_num, 1).isoformat(),   # not today's
                    banister_state=self._banister_encoder.compute_state(
                        log_history, as_of_day=pf.day_index(*read_day)),
                )
                # The result is kept, for its rule_id.
                cleared = self._contraindication_engine.evaluate(checkin)
                rest = not cleared.cleared
                if rest:
                    # ContraindicationResult's own default, "none", where the result carries no
                    # rule_id; the record never raises where the gate does not.
                    rule = getattr(cleared, "rule_id", None) or "none"
            if not rest:
                anomaly = self._anomaly_detector.detect(
                    log_history=log_history,
                    current_week=week_num,
                    current_day=1,
                    wearable_history=gate_wearable_history(device),   # GATE_SUPPLIES_DEVICE_HISTORY
                    profile_baseline_mi=profile.weekly_mileage_baseline_mi,
                )
                rest = gate_routes(anomaly)   # requires_rest alone
                if rest:
                    # AnomalyResult's own default, "none", where the result carries no type; the record
                    # never raises where the gate does not.
                    rule = getattr(anomaly, "anomaly_type", None) or "none"
            record_gate(self, profile.runner_id, week_num, rule)   # read by nothing here
            if rest:
                # a tie goes to the running candidate.
                return min(candidates, key=lambda c: (c.get("prescribed_rpe_target", 10),
                                                      not is_running(c["prescribed_activity_type"])))

        # Scorer-based selection with MC Dropout. Each distinct
        # (activity, RPE) is scored once, as TFNRecommender.select_plan does
        best_score = -float("inf")
        best_candidate = candidates[0]
        scored = set()

        for candidate in candidates:
            if candidate.get("prescribed_activity_type") == "rest":
                continue
            action = (candidate.get("prescribed_activity_type"),
                      candidate.get("prescribed_rpe_target"))
            if action in scored:
                continue
            scored.add(action)
            plan_feat = _plan_features(candidate)
            if self._uq_wrapper is not None:
                score = self._uq_wrapper.predict_with_uncertainty(
                    runner_context, plan_feat
                ).mean_score
            else:
                score = self._scorer.score(runner_context, plan_feat)

            if score > best_score:
                best_score = score
                best_candidate = candidate

        return best_candidate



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

class TFNNoPhysioSimulation:
    """
    Runs the full 20-week evaluation simulation for the TFN-no-physio
    subtractive ablation configuration.

    Mirrors TFNConfigSimulation from tfn_simulation.py exactly, using
    TFNNoPhysioRecommender in place of TFNRecommender.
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

        self._recommender = TFNNoPhysioRecommender(
            random_seed=seed, load_ratio_rules_act=_tfr.STUDY_LOAD_RATIO_RULES_ACT)   # the study's gate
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
        Generate shared independent training logs using rule-based selection.
        Skips generation if logs already exist at the expected count.
        """
        store = LogStore(log_dir=TRAINING_LOG_DIR)
        existing = store.load_all_runners()
        expected = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK

        # and only under a manifest matching on every
        # field -- profiles, generator source, runners, count. Unresolvable or
        # missing is a mismatch: the directory regenerates.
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
                for profile in training:
                    candidates = build_plan_catalog(week, phase, profile)
                    # The runner-week's wearable record, which the evaluation weeks also pass the simulator
                    wearable = WearableSimulator.generate(profile, week_number=week, day_number=1, record_date=simulated_date(week, 1))
                    week_vol = 0.0
                    last_adh = prev_adherence[profile.runner_id]

                    for candidate in candidates:
                        candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)
                        # the week's
                        # arm-blind behavior pick, stamped as the evaluation weeks stamp it.
                        selected = stamp_day(candidate, behavior_pick(candidates, profile.runner_id, week))

                        if candidate["prescribed_activity_type"] == "rest":
                            day_plan = candidate
                        else:
                            day_plan = {
                                **candidate,
                                "prescribed_activity_type": selected["prescribed_activity_type"],
                                "prescribed_rpe_target": selected["prescribed_rpe_target"],
                            }

                        proposed = ProposedPlan(
                            runner_id=profile.runner_id,
                            week_number=week,
                            day_number=candidate["day_number"],
                            training_phase=phase,
                            proposed_activity_type=day_plan["prescribed_activity_type"],
                            proposed_distance_mi=day_plan["prescribed_distance_mi"],
                            proposed_duration_min=day_plan["prescribed_duration_min"],
                            proposed_rpe_target=day_plan["prescribed_rpe_target"],
                            proposed_weekly_volume_mi=day_plan["prescribed_weekly_volume_mi"],
                            previous_week_actual_volume_mi=prev_actual[profile.runner_id],
                            previous_week_prescribed_volume_mi=prev_prescribed[profile.runner_id],
                            adherence_score_last_week=prev_adherence[profile.runner_id],
                            is_injured=injury_flags[profile.runner_id],
                        )
                        report = constraint.validate(proposed)

                        (actual_dist, actual_dur, actual_rpe,
                         adh_status, adh_score) = run_day(
                            runner_physiology=physiology.of(profile),
                            profile=profile,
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

                        injury_flags[profile.runner_id] = (adh_status == "injury")

                        store.append(PerformanceLog(
                            **proposal_fields(proposed),
                            runner_id=profile.runner_id,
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

                    prev_actual[profile.runner_id] = week_vol
                    prev_prescribed[profile.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
                    prev_adherence[profile.runner_id] = last_adh

        total = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
        print(f"  [{ABLATION_LABEL}] Training logs written: {total} entries -> {TRAINING_LOG_DIR}")
        log_provenance.write_manifest(store.log_dir, manifest)   # last: every log is written

    def _run_week(
        self,
        simulation: List[RunnerProfile],
        week: int,
        phase: str,
    ) -> WeeklyMetrics:
        """Run one simulation week for all evaluation runners."""
        adh_sum = 0.0
        active_days = 0
        comply_count = 0
        total_active = 0

        for profile in simulation:
            candidates = build_plan_catalog(week, phase, profile)
            week_vol = 0.0
            last_adh = self._prev_adherence[profile.runner_id]
            last_dist = self._last_distance[profile.runner_id]
            rec_adh   = self._rec_adherence[profile.runner_id]   # the recommender's carry
            is_injured = self._injury_flags[profile.runner_id]
            log_history = self._log_history[profile.runner_id]

            wearable = WearableSimulator.generate(profile, week_number=week, day_number=1, record_date=simulated_date(week, 1))

            require_rest_withheld()   # HARNESS_OFFERS_REST_CANDIDATE (harness_action_space.py)
            active_candidates = [
                c for c in candidates if c["prescribed_activity_type"] != "rest"
            ]
            pool = active_candidates if active_candidates else candidates

            selected = self._recommender.select_plan(
                profile=profile,
                candidates=pool,
                log_history=log_history,
                prev_adherence=rec_adh,
                wearable=wearable,
            )
            audit_for_sim(self).record_selection(profile.runner_id, week, pool, selected)

            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(week_vol, 2)

                if candidate["prescribed_activity_type"] == "rest":
                    day_plan = candidate
                else:
                    day_plan = stamp_day(candidate, selected)   # its own class only

                proposed = ProposedPlan(
                    runner_id=profile.runner_id,
                    week_number=week,
                    day_number=candidate["day_number"],
                    training_phase=phase,
                    proposed_activity_type=day_plan["prescribed_activity_type"],
                    proposed_distance_mi=day_plan["prescribed_distance_mi"],
                    proposed_duration_min=day_plan["prescribed_duration_min"],
                    proposed_rpe_target=day_plan["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=day_plan["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=self._prev_actual[profile.runner_id],
                    previous_week_prescribed_volume_mi=self._prev_prescribed[profile.runner_id],
                    adherence_score_last_week=self._prev_adherence[profile.runner_id],
                    is_injured=is_injured,
                )
                report = self._constraint.validate(proposed)
                audit_for_sim(self).record_correction(proposed, report)

                (actual_dist, actual_dur, actual_rpe,
                 adh_status, adh_score) = run_day(
                    runner_physiology=self._physiology.of(profile),
                    profile=profile,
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
                    **proposal_fields(proposed),
                    runner_id=profile.runner_id,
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
                    # the recommender's carry advances only on an observed non-rest entry, as the
                    # trainers' week-start carry does on the same view; _prev_adherence stays the constraint layer's
                    rec_adh = daily_log.adherence_score
                self._injury_flags[profile.runner_id] = is_injured

            self._prev_actual[profile.runner_id] = week_vol
            self._prev_prescribed[profile.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
            self._prev_adherence[profile.runner_id] = last_adh
            self._last_distance[profile.runner_id] = last_dist
            self._rec_adherence[profile.runner_id] = rec_adh
            self._log_history[profile.runner_id] = log_history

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
        Execute the full 20-week simulation for TFN-no-physio.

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

        # The evaluation store is emptied before every simulation. LogStore appends, so a
        # second run() would otherwise evaluate two runs' logs as one. force_restart is
        # refused together with reevaluate_existing_logs=True (above); otherwise it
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
        """Train the recommender, as run() does after its skip check."""
        self._recommender.train(profiles=all_profiles, log_dir=TRAINING_LOG_DIR,
                                graph_pool=training)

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
        if seed is not None and self._recommender._uq_wrapper is not None:
            self._recommender._uq_wrapper.reseed(seed)
        # the scored runners are registered after training, for both cohorts
        run_stores.attach_scored(self._recommender, simulation)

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
                metrics = self._run_week(simulation, week, phase)
                weekly_metrics.append(metrics)
                print(
                    f"  [{ABLATION_LABEL}] Week {week:02d} [{phase:6s}]  "
                    f"adherence={metrics.avg_adherence_score:.4f}  "
                    f"compliance={metrics.full_compliance_rate:.4f}"
                )

        # the race-day file, after week 20 (race_day_record.py)
        race_day_record.write(self, ABLATION_LABEL, simulation, seed, training_seed=self._seed,
                              **run_stores.stores_kw(self))

        return self._evaluate_and_export(weekly_metrics, training)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Digital Talaria - TFN Subtractive Ablation: No Physiological Encoder"
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Clear simulation logs before running.",
    )
    # a confirmatory member's run through this CLI, as the matrix's
    parser.add_argument("--cohort", choices=["study", "confirmatory"], default="study")
    parser.add_argument("--member", help="The confirmatory member (its world and C are the run's).")
    parser.add_argument("--store", help="The directory generate_confirmatory_member wrote the member into.")
    args = parser.parse_args()
    if args.cohort == "confirmatory":
        from src.evaluation import estimand as _E
        if args.member is None or args.store is None:
            parser.error("--cohort confirmatory needs --member and --store")
        _world, _c = _E.member_world_and_c(args.member)
        sim = TFNNoPhysioSimulation(world=_world, central_optimum_au_per_day=_c)
        sim._store.clear_all()
        sim.prepare(stores=run_stores.RunStores.confirmatory(args.member, args.store, world=_world,
                                                             central_optimum_au_per_day=_c))
        sim.simulate()
        raise SystemExit(0)
    elif args.member is not None or args.store is not None:
        parser.error("--member and --store are for --cohort confirmatory")

    print("\n" + "=" * 60)
    print("  Digital Talaria - TFN Subtractive Ablation")
    print(f"  Configuration: {ABLATION_LABEL}")
    print("  Banister state vector zeroed; all other components active.")
    print("=" * 60)

    sim = TFNNoPhysioSimulation()
    report = sim.run(force_restart=args.restart)

    print(f"\n{'=' * 60}")
    print(f"  {ABLATION_LABEL} Complete")
    print(f"  Mean adherence: {report.get('aggregate', {}).get('avg_adherence_score', 0.0):.4f}")
    print(f"{'=' * 60}")