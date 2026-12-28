"""
two_tower_simulation.py
-----------------------
Digital Talaria – Two-Tower Baseline Simulation
200-Runner Marathon Cohort Edition — 20-Week Plan

Usage:
    python -m src.simulation.two_tower_simulation
"""

from __future__ import annotations

import csv
import os
import random
import numpy as np

os.environ["TF_DETERMINISTIC_OPS"]  = "1"
# The declared start-up, in one place (src/models/keras_startup.py), before TensorFlow
# loads.
from src.models import keras_startup  # noqa: E402
keras_startup.configure()
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import tensorflow as tf
from dataclasses import dataclass
from typing import Dict, Tuple

from src.data_gen.profile_loader import load_profiles
from src.data_gen.performance_log import (PerformanceLog, MARATHON_PHASE_SCHEDULE,
                                         proposal_fields)
from src.data_gen.log_store import LogStore
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import require_rest_withheld, stamp_day
from src.data_gen.wearable_data import WearableSimulator, simulated_date
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.evaluation.evaluator import Evaluator
from src.simulation.adherence_model import run_day
from src.simulation import run_world
from src.simulation import race_day_record
from src.simulation import run_stores   # the stores a run reads
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed
from src.simulation.training_split import build_training_split
from src.models.two_tower.runner_tower import build_runner_tower, profiles_to_tensors
from src.data_gen import parity_features as pf
from src.models.two_tower.plan_tower import build_plan_tower, plan_dict_to_tensors
from src.models.keras_inference import graph_inference
from src.training.two_tower_pretrain import NORMALIZATION_PATH, load_normalization
from src.training import two_tower_pretrain
from src.simulation.action_audit import audit_for_sim

SIMULATION_WEEKS          = 20
DAYS_PER_WEEK             = 7
GLOBAL_RANDOM_SEED        = 42

LOG_DIR       = os.path.join("data", "two_tower", "logs")
EVAL_DIR      = os.path.join("data", "two_tower", "evaluation")
PRETRAIN_DIR  = os.path.join("data", "two_tower", "pretrain")
RUNNER_WEIGHTS = os.path.join(PRETRAIN_DIR, "runner_tower.weights.h5")
PLAN_WEIGHTS   = os.path.join(PRETRAIN_DIR, "plan_tower.weights.h5")
SPSS_PATH     = os.path.join(EVAL_DIR, "spss_export.csv")
BY_TYPE_PATH  = os.path.join(EVAL_DIR, "by_profile_type.csv")
BY_PHASE_PATH = os.path.join(EVAL_DIR, "by_phase.csv")
REPORT_PATH   = os.path.join(EVAL_DIR, "full_report.txt")
SPLIT_PATH    = os.path.join(EVAL_DIR, "training_split.txt")

for _d in [LOG_DIR, EVAL_DIR, PRETRAIN_DIR]:
    os.makedirs(_d, exist_ok=True)


@dataclass
class WeeklyMetrics:
    week_number:          int
    training_phase:       str
    avg_adherence_score:  float
    full_compliance_rate: float


def _write_split_log(training, simulation, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Digital Talaria – Two-Tower Training Split\n")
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


def _write_full_report(report, weekly_metrics, path):
    agg = report.get("aggregate", {})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("  DIGITAL TALARIA — Two-Tower Simulation Report\n")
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


def _embedding(forward, cache, tensors):
    """
    A tower's embedding of one row, computed once per distinct input.

    The towers are frozen during the simulation and keep no state between
    calls, so an input with the same dtypes, shapes and bytes as an earlier
    one gets the same embedding: the cached tensor is that same call's
    result. A run therefore calls the runner tower once per distinct runner
    input and the plan tower once per distinct plan input. The
    runner input carries the parity features at the selection's read day,
    so it is not one input per runner: it can change every week.
    """
    key = tuple((t.dtype.name, tuple(t.shape), t.numpy().tobytes()) for t in tensors)
    if key not in cache:
        cache[key] = forward(*tensors)
    return cache[key]


class TwoTowerSimulation:
    """20-week marathon evaluation simulation for the Two-Tower model."""

    def __init__(self, seed=GLOBAL_RANDOM_SEED, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C):
        self.world        = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        self.seed         = seed
        self.runner_tower = build_runner_tower()
        self.plan_tower   = build_plan_tower()
        self.constraint   = ConstraintLayer()
        self.store        = LogStore(log_dir=LOG_DIR)
        self.evaluator    = Evaluator(log_dir=LOG_DIR, eval_dir=EVAL_DIR)

        self._prev_actual:     Dict[str, float] = {}
        self._prev_prescribed: Dict[str, float] = {}
        self._prev_adherence:  Dict[str, float] = {}
        self._last_distance:   Dict[str, float] = {}
        self._injury_flags:    Dict[str, bool]  = {}
        self._log_history:     Dict[str, list]  = {}   # the parity features read it

        # Graph-mode forward passes and embedding caches, set when the
        # pre-trained weights are loaded
        self._runner_forward = None
        self._plan_forward   = None
        self._runner_embs:     Dict[tuple, tf.Tensor] = {}
        self._plan_embs:       Dict[tuple, tf.Tensor] = {}
        # The pretraining's statistics for the continuous inputs, loaded
        # with the weights: selection normalizes with them, as training did
        self.normalization:    Dict[str, np.ndarray] = {}

    def run(self, force_restart=False):
        # The evaluation store is emptied before every simulation (LogStore appends).
        # force_restart is kept, and changes nothing here.
        self.store.clear_all()

        self.prepare()
        return self.simulate()

    def prepare(self, stores=None):
        """
        Everything in run() before the 20 weeks: load the cohort, split it
        and load the pre-trained weights (two_tower_pretrain trains them).
        The replicate matrix calls this once per training seed, after the
        pre-training, then simulate() once per replicate.
        """
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)

        # the stores the run reads; None is the study run
        stores = run_stores.prepare_stores(self, stores)
        profiles, training, simulation = run_stores.study_split(stores, load_profiles, build_training_split)
        _write_split_log(training, simulation, SPLIT_PATH)
        run_stores.mark_split_log(stores, SPLIT_PATH)

        # Load pre-trained weights
        self._load_pretrained_weights(profiles)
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
            self._log_history[p.runner_id]     = []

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
        race_day_record.write(self, "two_tower", simulation, seed, training_seed=self.seed,
                              **run_stores.stores_kw(self))

        sim_ids = [p.runner_id for p in simulation]
        report  = self.evaluator.evaluate(runner_ids=sim_ids)
        _write_by_type_csv(report,  BY_TYPE_PATH)
        _write_by_phase_csv(report, BY_PHASE_PATH)
        self.evaluator.export_spss_csv(path=SPSS_PATH, runner_ids=sim_ids)
        _write_full_report(report, weekly_metrics, REPORT_PATH)
        print(f"[OK] SPSS exported  -> {SPSS_PATH}")
        print(f"[OK] Report written -> {REPORT_PATH}")
        return report

    def _load_pretrained_weights(self, profiles):
        # The artifacts are loaded only under a manifest matching this run's
        # profiles, split, seed and code. Otherwise they are refused and the
        # pretraining is re-run here, as every other arm trains inside
        # prepare(); the global random state prepare() seeded is put back.
        world    = run_world.world_of(self)
        expected = two_tower_pretrain.expected_pretrain_manifest(profiles, self.seed, world,
                                                                 run_world.optimum_of(self))
        paths    = (RUNNER_WEIGHTS, PLAN_WEIGHTS, NORMALIZATION_PATH)
        # The verdict names why artifacts are refused --
        # unreadable, no manifest, changed bytes, or another cohort, split,
        # seed or code -- and the message and the error carry it. Any kind but
        # "match" refuses: the guard fails closed.
        kind, cause = two_tower_pretrain.pretrain_artifacts_verdict(expected, *paths)
        if kind != "match":
            print(f"  [Two-Tower] Pre-trained artifacts "
                  f"{two_tower_pretrain.REFUSAL_MESSAGES.get(kind, 'were refused')} -- refused "
                  f"({kind}: {cause}); retraining.")
            state = (random.getstate(), np.random.get_state())
            two_tower_pretrain.TwoTowerPretrain(seed=self.seed, world=world,
                                                central_optimum_au_per_day=run_world.optimum_of(self)).run(
                **run_stores.stores_kw(self))   # S only
            random.setstate(state[0])
            np.random.set_state(state[1])
            tf.random.set_seed(self.seed)
            kind, cause = two_tower_pretrain.pretrain_artifacts_verdict(expected, *paths, fresh=True)
            if kind != "match":
                raise RuntimeError("[Two-Tower] the retrained artifacts do not match this run "
                                   f"({os.path.dirname(RUNNER_WEIGHTS)}): {kind}: {cause}")

        for path, label in [(RUNNER_WEIGHTS,     "Runner tower weights"),
                            (PLAN_WEIGHTS,       "Plan tower weights"),
                            (NORMALIZATION_PATH, "Input normalization")]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{label} not found at '{path}'. "
                    "Run src/training/two_tower_pretrain.py first."
                )

        dummy_r = profiles_to_tensors([profiles[0]], np.zeros((1, pf.N_PARITY_FEATURES)))   # shape only
        dummy_p = plan_dict_to_tensors([{
            "prescribed_distance_mi": 8.0, "prescribed_duration_min": 80.0,
            "prescribed_rpe_target": 5, "prescribed_weekly_volume_mi": 45.0,
            "weekly_volume_at_entry_mi": 0.0, "week_number": 1,
            "day_number": 1, "prescribed_activity_type": "easy_run",
            "training_phase": "base",
        }])
        self.runner_tower(dummy_r, training=False)
        self.plan_tower(dummy_p,   training=False)

        self.runner_tower.load_weights(RUNNER_WEIGHTS)
        self.plan_tower.load_weights(PLAN_WEIGHTS)
        self.normalization = load_normalization(NORMALIZATION_PATH)
        # The pretraining rows' range, saved with the statistics; a normalization saved without it is refused
        missing = sorted({"runner_lo", "runner_hi", "plan_lo", "plan_hi"} - set(self.normalization))
        if missing:
            raise ValueError(f"no training range {missing} in '{NORMALIZATION_PATH}': saved without it; "
                             "re-run the pretraining")
        # The flagged columns' masks, saved with the statistics; refused if absent
        missing = sorted({"runner_nzv", "plan_nzv"} - set(self.normalization))
        if missing:
            raise ValueError(f"no near-zero-variance mask {missing} in '{NORMALIZATION_PATH}': saved without it; "
                             "re-run the pretraining")
        self._runner_forward = graph_inference(self.runner_tower, dummy_r)
        self._plan_forward   = graph_inference(self.plan_tower,   dummy_p)
        self._runner_embs    = {}
        self._plan_embs      = {}
        print(f"  [Two-Tower] Pre-trained weights loaded.")

    def _select_plan(self, profile, candidates, log_history):
        # The continuous inputs are normalized with the pretraining's
        # statistics: z-scoring a one-element list would set them all to 0
        norm      = self.normalization
        # The parity set at the pool's read day, appended to the
        # runner tower's continuous input and normalized with it
        parity    = pf.parity_vector(log_history, *pf.pool_read_day(candidates))
        r_tensors = profiles_to_tensors([profile], parity[np.newaxis],
                                        stats=(norm["runner_mean"], norm["runner_std"],
                                               norm["runner_lo"], norm["runner_hi"],
                                               norm["runner_nzv"]))
        r_emb     = _embedding(self._runner_forward, self._runner_embs, r_tensors)

        scores = []
        for c in candidates:
            p_tensors = plan_dict_to_tensors([{
                "prescribed_distance_mi":      c["prescribed_distance_mi"],
                "prescribed_duration_min":     c["prescribed_duration_min"],
                "prescribed_rpe_target":       c["prescribed_rpe_target"],
                "prescribed_weekly_volume_mi": c["prescribed_weekly_volume_mi"],
                "weekly_volume_at_entry_mi":   c["weekly_volume_at_entry_mi"],
                "week_number":                 c["week_number"],
                "day_number":                  c["day_number"],
                "prescribed_activity_type":    c["prescribed_activity_type"],
                "training_phase":              c["training_phase"],
            }], stats=(norm["plan_mean"], norm["plan_std"], norm["plan_lo"], norm["plan_hi"],
                       norm["plan_nzv"]))
            p_emb = _embedding(self._plan_forward, self._plan_embs, p_tensors)
            score = float(tf.reduce_sum(r_emb * p_emb).numpy())
            scores.append(score)

        return candidates[int(np.argmax(scores))]

    def _record(self, runner_id: str, log: PerformanceLog) -> None:
        """The day's entry, to the store and to the runner's in-memory history,
        which the parity features read at the next selection.
        The same object goes to both, as sasrec_simulation does. The history takes it only if it is observed
        (pf.observed): a missed session is a gap there, and the store keeps it."""
        self.store.append(log)
        self._log_history[runner_id].extend(pf.observed([log]))   # a missed session is a gap here; the store keeps it

    def _run_week(self, simulation, week, phase):
        adh_sum = active_days = comply_count = total_active = 0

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
            selected = self._select_plan(p, pool, self._log_history[p.runner_id])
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
        return WeeklyMetrics(week, phase, round(avg_adh, 4), round(comply_rate, 4))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Digital Talaria — Two-Tower Simulation")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    print("\n" + "=" * 60)
    print("  Two-Tower 20-Week Marathon Simulation")
    print("=" * 60)
    TwoTowerSimulation().run(force_restart=args.restart)