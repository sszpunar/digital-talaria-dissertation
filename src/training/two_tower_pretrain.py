"""
two_tower_pretrain.py
---------------------
Digital Talaria – Two-Tower Pre-Training
200-Runner Marathon Cohort Edition — 20-Week Plan

Pre-trains the two-tower model using vectorized batch training.
Runner and plan features are pre-stacked into numpy arrays and
processed in true batches via a @tf.function compiled step,
avoiding per-sample graph execution overhead.

Usage:
    python -m src.training.two_tower_pretrain
"""

from __future__ import annotations

import hashlib
import json
import logging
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
from typing import Dict, Iterable, List, Optional, Tuple

from src.data_gen.profile_loader import load_profiles, require_profiles
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.performance_log import (PerformanceLog, MARATHON_PHASE_SCHEDULE,
                                         proposal_fields, proposed_plan)
from src.data_gen.log_store import LogStore
from src.data_gen import log_provenance
from src.data_gen.validation_runners import validation_runners
from src.data_gen import near_zero_variance as nzv
from src.models.stop_cause import format_stop_record, stop_record
from src.models import input_range as ir
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.wearable_data import WearableSimulator, simulated_date
from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.simulation.adherence_model import run_day
from src.simulation.harness_action_space import behavior_pick, stamp_day
from src.simulation import run_world
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.training_split import build_training_split
from src.models.two_tower.runner_tower import (
    build_runner_tower, profiles_to_tensors,
    extract_continuous_features, extract_categorical_indices,
    N_CONTINUOUS_FEATURES,
)
from src.models.two_tower.plan_tower import (
    build_plan_tower, plan_dict_to_tensors,
    ACTIVITY_TYPE_VOCAB, TRAINING_PHASE_VOCAB,
)

SIMULATION_WEEKS          = 20
DAYS_PER_WEEK             = 7
GLOBAL_RANDOM_SEED        = 42

PRETRAIN_DIR   = os.path.join("data", "two_tower", "pretrain")
TRAINING_DIR   = os.path.join(PRETRAIN_DIR, "training_logs")
RUNNER_WEIGHTS = os.path.join(PRETRAIN_DIR, "runner_tower.weights.h5")
PLAN_WEIGHTS   = os.path.join(PRETRAIN_DIR, "plan_tower.weights.h5")
SPLIT_LOG_PATH = os.path.join(PRETRAIN_DIR, "training_split.txt")
REPORT_PATH    = os.path.join(PRETRAIN_DIR, "pretrain_report.txt")
# The continuous inputs' training statistics, which selection applies unchanged
NORMALIZATION_PATH = os.path.join(PRETRAIN_DIR, "normalisation.json")

# One training procedure for every early-stopping arm:
# 100 epochs and batches of 32, as sasrec, transformer and the TFN scorer
MAX_EPOCHS     = 100
BATCH_SIZE     = 32
LEARNING_RATE  = 0.001
EARLY_STOP_PAT = 5
# run() holds out the shared held-out runners, validation_runners of the
# training runners (src/data_gen/validation_runners.py), as every early-stopping arm does; it stops on their
# validation loss with patience EARLY_STOP_PAT and keeps the best validation epoch's weights. The rows' order does
# not decide which validate.

for _d in [PRETRAIN_DIR, TRAINING_DIR]:
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rule_based_select(candidates):
    non_rest = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
    return non_rest[0] if non_rest else candidates[0]


def _write_split_log(training, simulation, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Digital Talaria – Two-Tower Pre-Training Split\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Training runners ({len(training)}):\n")
        for p in sorted(training, key=lambda x: x.runner_id):
            f.write(f"  {p.runner_id}\n")
        f.write(f"\nSimulation runners ({len(simulation)}):\n")
        for p in sorted(simulation, key=lambda x: x.runner_id):
            f.write(f"  {p.runner_id}\n")


def _generate_training_logs(training, world: run_world.WorldArg = run_world.DEFAULT,
                            central_optimum_au_per_day: float = run_world.DEFAULT_C):
    store    = LogStore(log_dir=TRAINING_DIR)
    existing = store.load_all_runners()
    expected = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
    # Reused only under a manifest matching on every
    # field -- profiles, generator source, runners, count. Unresolvable or
    # missing is a mismatch: the directory regenerates.
    manifest = dict(log_provenance.expected_manifest(__file__, training, expected),
                    **run_world.manifest_fields(world, central_optimum_au_per_day))
    # Reuse only the training split's own runners, by id,
    # at full count -- never a directory of the right size holding others
    if (set(existing) == {p.runner_id for p in training}
            and sum(len(v) for v in existing.values()) == expected
            and log_provenance.manifest_matches(store.log_dir, manifest)):
        print(f"  Training logs exist ({expected} entries) — skipping.")
        return

    log_provenance.remove_manifest(store.log_dir)   # first: an interrupted generation leaves none
    store.clear_all()
    constraint      = ConstraintLayer()
    prev_actual     = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
    prev_prescribed = {p.runner_id: p.weekly_mileage_baseline_mi for p in training}
    prev_adherence  = {p.runner_id: 1.0 for p in training}
    injury_flags    = {p.runner_id: False for p in training}
    physiology      = PhysiologyCohort(world=world, central_optimum_au_per_day=central_optimum_au_per_day)

    print(f"  Generating training logs for {len(training)} runners...")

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
                        runner_id=p.runner_id, week_number=week,
                        day_number=candidate["day_number"], training_phase=phase,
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
                    report = constraint.validate(proposed)
                    ad, adr, ar, st, sc = run_day(
                        runner_physiology=physiology.of(p),
                        profile=p, activity_type=report.corrected_activity_type,
                        prescribed_distance_mi=report.corrected_distance_mi,
                        prescribed_duration_min=report.corrected_duration_min,
                        prescribed_rpe_target=report.corrected_rpe_target,
                        week_number=week, day_number=candidate["day_number"],
                        wearable=wearable,
                    )
                    if report.corrected_activity_type != "rest":
                        week_vol += ad
                        last_adh  = sc
                    injury_flags[p.runner_id] = (st == "injury")
                    store.append(PerformanceLog(
                        **proposal_fields(proposed),   # the plan proposed to the constraint layer
                        runner_id=p.runner_id, week_number=week,
                        day_number=candidate["day_number"], training_phase=phase,
                        prescribed_activity_type=report.corrected_activity_type,
                        prescribed_distance_mi=report.corrected_distance_mi,
                        prescribed_duration_min=report.corrected_duration_min,
                        prescribed_rpe_target=report.corrected_rpe_target,
                        prescribed_weekly_volume_mi=report.corrected_weekly_volume_mi,
                        weekly_volume_at_entry_mi=candidate["weekly_volume_at_entry_mi"],
                        actual_distance_mi=ad, actual_duration_min=adr,
                        actual_rpe_reported=ar, adherence_status=st, adherence_score=sc,
                        progressive_overload_compliant=report.progressive_overload_compliant,
                        periodization_compliant=report.periodization_compliant,
                        ten_percent_rule_compliant=report.ten_percent_rule_compliant,
                    ))
                prev_actual[p.runner_id]     = week_vol
                prev_prescribed[p.runner_id] = candidates[-1]["prescribed_weekly_volume_mi"]
                prev_adherence[p.runner_id]  = last_adh

    total = len(training) * SIMULATION_WEEKS * DAYS_PER_WEEK
    print(f"  Training logs written: {total} entries -> {TRAINING_DIR}")
    log_provenance.write_manifest(store.log_dir, manifest)   # last: every log is written


def _build_numpy_dataset(
    all_profiles: List[RunnerProfile],
    stats:        Optional[Dict[str, np.ndarray]] = None,
    held_out:     Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pre-stack all features into numpy arrays for vectorized batch training.

    Returns 9 arrays:
        r_cont, r_gender                                 — runner features
                                                          (r_cont: the profile's continuous
                                                          features, then the parity set at
                                                          the read day of the row's week,
                                                          (week, 1))
        p_cont, p_activity, p_phase                      — plan features
        targets                                           — adherence scores
        runner_ids                                        — each row's runner

    The mean and SD each continuous column is normalized
    with are fitted on the training runners' rows only, without the
    held-out runners' (held_out; default validation_runners of the log's
    runners, the set run() holds out), and every row is normalized with
    them. When stats is given they are stored in it (runner_mean,
    runner_std, plan_mean, plan_std), for selection to apply unchanged.

    A column the runner-level rule flags on the fit rows gets
    scale 0 (0 on every row), and the masks are stored (runner_nzv, plan_nzv).

    The profile's continuous features (runner_lo, runner_hi) and the
    plan's (plan_lo, plan_hi) are bounded to the fit rows' range, in every
    row, and stored with them; a column constant over the fit rows raises.
    """
    store       = LogStore(log_dir=TRAINING_DIR)
    profile_map = {p.runner_id: p for p in all_profiles}
    all_logs    = store.load_all_runners()

    r_cont_list     = []
    r_gender_list   = []
    p_cont_list     = []
    p_activity_list = []
    p_phase_list    = []
    targets         = []
    runner_list     = []

    # A log runner with no profile raises; skipping it silently would drop
    # it from this arm's training rows
    require_profiles(all_logs, profile_map, "the profiles passed to two_tower _build_numpy_dataset")
    for runner_id, entries in all_logs.items():
        entries = pf.observed(entries)   # the plan-makers' view, rows and inputs alike
        profile = profile_map[runner_id]   # required above: every log runner has a profile

        cont                   = extract_continuous_features(profile)
        (gi,)                  = extract_categorical_indices(profile)   # gender only

        for e in entries:
            if e.prescribed_activity_type == "rest":
                # Rest is in no arm's selection pool and scores 1.0 by construction
                # (adherence_model.simulate_adherence), so it is not a training row; logreg's criterion. The normalization
                # statistics below are over the training rows, so they move with them.
                continue
            # A missed session is neither a row nor in any row's inputs: the view on the entry list filters it.
            # The plan tower's continuous features (plan_tower.N_PLAN_CONTINUOUS_FEATURES).
            # The plan proposed, not the corrected plan executed
            plan = proposed_plan(e)
            p_cont = np.array([
                float(plan["prescribed_rpe_target"]),
                plan["prescribed_weekly_volume_mi"],
                float(e.week_number),
            ], dtype=np.float32)

            act_idx   = ACTIVITY_TYPE_VOCAB.index(plan["prescribed_activity_type"])
            phase_idx = TRAINING_PHASE_VOCAB.index(e.training_phase)

            r_cont_list.append(np.concatenate([   # the parity set, at (week, 1)
                cont, pf.parity_vector(entries, e.week_number, 1).astype(cont.dtype)]))
            r_gender_list.append(gi)
            p_cont_list.append(p_cont)
            p_activity_list.append(act_idx)
            p_phase_list.append(phase_idx)
            targets.append(float(e.adherence_score))
            runner_list.append(runner_id)

    r_cont     = np.stack(r_cont_list).astype(np.float32)
    r_gender   = np.array(r_gender_list,   dtype=np.int32)
    p_cont     = np.stack(p_cont_list).astype(np.float32)
    p_activity = np.array(p_activity_list, dtype=np.int32)
    p_phase    = np.array(p_phase_list,    dtype=np.int32)
    tgt        = np.array(targets,         dtype=np.float32)

    rids       = np.array(runner_list)

    # Normalize continuous features. The statistics are kept for selection
    # (TwoTowerSimulation), which normalizes with them unchanged. They are
    # fitted on the training runners' rows, without the
    # held-out runners'
    held = validation_runners(all_logs) if held_out is None else {str(r) for r in held_out}
    fit  = ~np.isin(rids, sorted(held))
    if not fit.any():
        raise ValueError("every row is a held-out runner's: no row to fit the normalization on")
    # The runner-level near-zero-variance rule: a column it flags on the
    # fit rows gets scale 0, on every row here and at selection (the masks are stored with the statistics).
    r_nzv = nzv.flagged_scaled_columns(r_cont[fit], rids[fit])
    p_nzv = nzv.flagged_scaled_columns(p_cont[fit], rids[fit])
    # A column constant over the fit rows is accepted and passed through unscaled
    # (ir.standardization, below).
    # The profile's continuous features and the plan's are bounded to the fit rows' range,
    # applied to every row (the held-out runners' validation rows too) and stored for selection. The fit rows
    # are unchanged by construction. The parity features, built from the runner's own history, are not bounded
    r_rng  = ir.fit_range(r_cont[fit], range(N_CONTINUOUS_FEATURES))
    p_rng  = ir.fit_range(p_cont[fit], range(p_cont.shape[1]))
    r_cont = ir.clip(r_cont, r_rng)
    p_cont = ir.clip(p_cont, p_rng)
    # Each column's mean and SD over the fit rows, except that a column exactly constant
    # over them gets mean 0 and SD 1 (passed through unscaled).
    r_mean, r_std = ir.standardization(r_cont[fit], "two_tower runner features")
    p_mean, p_std = ir.standardization(p_cont[fit], "two_tower plan features")
    r_cont = (r_cont - r_mean) / (r_std + 1e-8)
    p_cont = (p_cont - p_mean) / (p_std + 1e-8)
    r_cont = nzv.zero_flagged(r_cont, r_nzv)   # scale 0
    p_cont = nzv.zero_flagged(p_cont, p_nzv)
    if stats is not None:
        stats.update(runner_mean=r_mean, runner_std=r_std, plan_mean=p_mean, plan_std=p_std,
                     runner_lo=r_rng["lo"], runner_hi=r_rng["hi"], plan_lo=p_rng["lo"], plan_hi=p_rng["hi"])
        stats.update(runner_nzv=r_nzv.astype(np.float32), plan_nzv=p_nzv.astype(np.float32))

    return r_cont, r_gender, \
           p_cont, p_activity, p_phase, tgt, rids


def save_normalization(stats: Dict[str, np.ndarray], path: str = NORMALIZATION_PATH) -> None:
    """Write _build_numpy_dataset's statistics as JSON; each float32 value is written exactly, as a float."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: [float(x) for x in v] for k, v in sorted(stats.items())}, f, indent=1)


def load_normalization(path: str = NORMALIZATION_PATH) -> Dict[str, np.ndarray]:
    """The statistics save_normalization wrote, as the float32 arrays they were."""
    with open(path, encoding="utf-8") as f:
        return {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}


# ---------------------------------------------------------------------------
# The pretrained
# artifacts' provenance. A pretraining writes, after
# its artifacts, a manifest: the profiles (provenance.json's hash, bound to
# the training profiles), the training split, the training seed, the source
# closure of this module, the runtime versions, and each artifact's sha256.
# The simulation refuses artifacts whose manifest does not match its own run.
# ---------------------------------------------------------------------------

PRETRAIN_MANIFEST_NAME = "pretrain.manifest"

# Every False below leaves its cause in the log.
# Logging only; no return value changes, and nothing is retried or let pass.
_LOG = logging.getLogger(__name__)


def _pretrain_manifest_path(runner_weights: str) -> str:
    return os.path.join(os.path.dirname(runner_weights), PRETRAIN_MANIFEST_NAME)


def _artifact_hashes(runner_weights: str, plan_weights: str,
                     normalization: str) -> Tuple[Optional[Dict[str, str]], str]:
    """The artifacts' sha256 by key; or (None, the cause) if one cannot be read."""
    out = {}
    for key, path in (("runner_weights", runner_weights), ("plan_weights", plan_weights),
                      ("normalisation", normalization)):
        try:
            with open(path, "rb") as f:
                out[key] = hashlib.sha256(f.read()).hexdigest()
        except OSError as e:
            return None, f"{key} {path}: {type(e).__name__}: {e!r}"
    return out, ""


def _artifact_sha256(runner_weights: str, plan_weights: str,
                     normalization: str) -> Optional[Dict[str, str]]:
    out, cause = _artifact_hashes(runner_weights, plan_weights, normalization)
    if out is None:
        _LOG.warning("pretrain artifact unreadable, artifacts read as None: %s", cause)
    return out


def expected_pretrain_manifest(all_profiles: List[RunnerProfile], seed: int,
                               world: run_world.WorldArg = run_world.DEFAULT,
                               central_optimum_au_per_day: float = run_world.DEFAULT_C) -> dict:
    """The manifest a pretraining on these profiles under this seed, world and C writes, its artifacts' hashes
    aside."""
    training, _ = build_training_split(all_profiles)
    return {
        "schema":            log_provenance.SCHEMA,
        "profiles_sha256":   log_provenance.profiles_sha256(training),
        "generator_sha256":  log_provenance.generator_sha256(__file__),
        "generator_sources": log_provenance.source_closure(__file__),
        **log_provenance.runtime_versions(),
        "tensorflow":        tf.__version__,
        "runner_ids":        sorted(p.runner_id for p in training),
        "seed":              int(seed),
        **run_world.manifest_fields(world, central_optimum_au_per_day),
    }


def remove_pretrain_manifest() -> None:
    log_provenance.remove_file(_pretrain_manifest_path(RUNNER_WEIGHTS))


def write_pretrain_manifest(expected: dict) -> None:
    """After the artifacts are written: the manifest, with their hashes."""
    log_provenance.write_json_atomic(
        _pretrain_manifest_path(RUNNER_WEIGHTS),
        dict(expected, artifacts=_artifact_sha256(RUNNER_WEIGHTS, PLAN_WEIGHTS, NORMALIZATION_PATH)))


# Why artifacts are refused, as the guard's verdict.
# Any kind but "match" refuses -- the guard fails closed, and an unknown kind
# refuses too, since the caller tests for "match" alone.
REFUSAL_KINDS = ("expected_unresolved", "artifact_unreadable", "manifest_missing",
                 "manifest_unreadable", "artifact_bytes_differ", "manifest_differs")
REFUSAL_MESSAGES = {
    "expected_unresolved":   "cannot be verified: a field of this run's provenance is unresolved",
    "artifact_unreadable":   "could not be read",
    "manifest_missing":      "carry no manifest",
    "manifest_unreadable":   "carry a manifest that could not be read",
    "artifact_bytes_differ": "are not the bytes their manifest records",
    "manifest_differs":      "do not match this run's cohort, split, seed or code",
}


def _read_pretrain_manifest(path: str) -> Tuple[object, str, str]:
    """(manifest, "", "") or (None, refusal kind, cause): a missing file is told from an unreadable one."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), "", ""
    except FileNotFoundError as e:
        return None, "manifest_missing", f"{path}: {type(e).__name__}: {e!r}"
    except (OSError, ValueError) as e:
        return None, "manifest_unreadable", f"{path}: {type(e).__name__}: {e!r}"


def pretrain_artifacts_verdict(expected: dict, runner_weights: str, plan_weights: str,
                               normalization: str, fresh: bool = False) -> Tuple[str, str]:
    """
    ("match", "") only if the artifacts at these paths carry a manifest equal
    to expected on every field and their bytes are the ones it records;
    otherwise (kind, cause) with kind one of REFUSAL_KINDS. None fields as in
    pretrained_artifacts_match. Every refusal is logged with its kind and cause.
    """
    kind, cause = _verdict(expected, runner_weights, plan_weights, normalization, fresh)
    if kind != "match":
        _LOG.warning("pretrain artifacts refused (fresh=%s): %s: %s", fresh, kind, cause)
    return kind, cause


def _verdict(expected: dict, runner_weights: str, plan_weights: str, normalization: str,
             fresh: bool) -> Tuple[str, str]:
    if not fresh and any(v is None for v in expected.values()):
        return "expected_unresolved", f"expected fields None: {sorted(k for k, v in expected.items() if v is None)}"
    artifacts, cause = _artifact_hashes(runner_weights, plan_weights, normalization)
    if artifacts is None:
        return "artifact_unreadable", cause
    path = _pretrain_manifest_path(runner_weights)
    found, kind, cause = _read_pretrain_manifest(path)
    if kind:
        return kind, cause
    want = dict(expected, artifacts=artifacts)
    if found == want:
        return "match", ""
    diff, detail = _manifest_difference(found, want)
    kind = "artifact_bytes_differ" if diff == ["artifacts"] else "manifest_differs"
    return kind, f"{path} differs in fields {diff}: {detail}"


def pretrained_artifacts_match(expected: dict, runner_weights: str, plan_weights: str,
                               normalization: str, fresh: bool = False) -> bool:
    """
    True only if the artifacts at these paths carry a manifest equal to
    expected on every field, and their bytes are the ones it records. A None
    field is a mismatch. The one exception is fresh=True, the check straight
    after this process retrained them: a field unresolvable on both sides
    (profile provenance of an in-memory cohort) is let stand, since the
    artifacts were just trained on this run's profiles, split and seed.
    The same as pretrain_artifacts_verdict(...)[0] == "match", which also
    names the cause of a refusal.
    """
    return pretrain_artifacts_verdict(expected, runner_weights, plan_weights, normalization, fresh)[0] == "match"


def _manifest_difference(found: object, want: dict) -> Tuple[List[str], dict]:
    """Which fields of the manifest on disk differ from this run's, and how."""
    if not isinstance(found, dict):
        return ["<the manifest is not a JSON object>"], {"on_disk": repr(found)[:160]}
    absent = object()
    keys = sorted(set(found) | set(want))
    diff = [k for k in keys if found.get(k, absent) != want.get(k, absent)]
    detail = {}
    for k in diff:
        a, b = found.get(k, absent), want.get(k, absent)
        if isinstance(a, dict) and isinstance(b, dict):
            detail[k] = sorted(x for x in set(a) | set(b) if a.get(x, absent) != b.get(x, absent))
        else:
            detail[k] = {"on_disk": "<absent>" if a is absent else repr(a)[:160],
                         "this_run": "<absent>" if b is absent else repr(b)[:160]}
    return diff, detail


# ---------------------------------------------------------------------------
# Pre-trainer
# ---------------------------------------------------------------------------

class TwoTowerPretrain:
    """Pre-trains the two-tower model with vectorized batch training."""

    def __init__(self, seed=GLOBAL_RANDOM_SEED, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C):
        # set_random_seed reseeds `random` and np.random as well as TensorFlow, so a construction
        # would replace the caller's streams -- inside a replicate_seed block too. The
        # towers are still built under the seed, and both streams are put back
        # once they are. run() reseeds np.random at its own entry by design and is
        # bit-invariant to both streams' state there. NOT
        # restored: TensorFlow's and Keras's global seed state, which the tower
        # build reads; this constructor still sets them.
        self.seed = seed
        self.world = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        state = (random.getstate(), np.random.get_state())
        try:
            tf.keras.utils.set_random_seed(seed)
            self.runner_tower = build_runner_tower()
            self.plan_tower   = build_plan_tower()
            self.optimizer    = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])

    def _build_model_variables(self, all_profiles):
        dummy_r = profiles_to_tensors([all_profiles[0]], np.zeros((1, pf.N_PARITY_FEATURES)))   # shape only
        dummy_p = plan_dict_to_tensors([{
            "prescribed_distance_mi": 8.0, "prescribed_duration_min": 80.0,
            "prescribed_rpe_target": 5, "prescribed_weekly_volume_mi": 45.0,
            "weekly_volume_at_entry_mi": 0.0, "week_number": 1,
            "day_number": 1, "prescribed_activity_type": "easy_run",
            "training_phase": "base",
        }])
        self.runner_tower(dummy_r, training=False)
        self.plan_tower(dummy_p,   training=False)

    @tf.function
    def _train_batch(
        self,
        r_cont, r_gender,
        p_cont, p_activity, p_phase,
        target,
    ):
        with tf.GradientTape() as tape:
            r_emb = self.runner_tower(
                (r_cont, r_gender),
                training=True,
            )
            p_emb = self.plan_tower(
                (p_cont, p_activity, p_phase),
                training=True,
            )
            scores = tf.reduce_sum(r_emb * p_emb, axis=-1)
            loss   = tf.reduce_mean(tf.square(scores - target))

        grads = tape.gradient(
            loss,
            self.runner_tower.trainable_variables +
            self.plan_tower.trainable_variables,
        )
        self.optimizer.apply_gradients(zip(
            grads,
            self.runner_tower.trainable_variables +
            self.plan_tower.trainable_variables,
        ))
        return loss

    def _validation_loss(
        self,
        r_cont, r_gender,
        p_cont, p_activity, p_phase,
        target,
    ) -> float:
        """The mean squared error over the validation rows, the towers in inference mode, as
        Keras computes val_loss: no dropout, and batch normalization reads its moving statistics, which only a
        training pass updates. No gradient is taken."""
        r_emb = self.runner_tower(
            (tf.constant(r_cont), tf.constant(r_gender)),
            training=False,
        )
        p_emb = self.plan_tower(
            (tf.constant(p_cont), tf.constant(p_activity), tf.constant(p_phase)),
            training=False,
        )
        scores = tf.reduce_sum(r_emb * p_emb, axis=-1)
        return float(tf.reduce_mean(tf.square(scores - tf.constant(target))).numpy())

    def run(self, stores=None):
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)

        # The pretraining reads the study store only, stores.study_profiles
        # (stores None: load_profiles()), and splits it
        all_profiles = load_profiles() if stores is None else stores.study_profiles
        training, simulation = build_training_split(all_profiles)
        # No manifest while artifacts are being replaced
        world    = run_world.world_of(self)
        expected = expected_pretrain_manifest(all_profiles, self.seed, world, run_world.optimum_of(self))
        remove_pretrain_manifest()
        saved = False

        print("\n" + "=" * 60)
        print("  Two-Tower Pre-Training (Marathon Cohort)")
        print(f"  Training runners   : {len(training)}")
        print(f"  Simulation runners : {len(simulation)}")
        print(f"  Batch size         : {BATCH_SIZE}")
        print(f"  Max epochs         : {MAX_EPOCHS}")
        print("=" * 60 + "\n")

        _write_split_log(training, simulation, SPLIT_LOG_PATH)
        _generate_training_logs(training, world, run_world.optimum_of(self))

        print("  Building numpy training dataset...")
        # The shared held-out runners, validation_runners of the training runners, as every
        # early-stopping arm holds out. Their rows validate and are in no training batch, in builder order on
        # each side; the normalization statistics are fitted without them (_build_numpy_dataset) and applied to
        # every row, and at selection
        held_out = validation_runners(p.runner_id for p in training)
        stats = {}
        *arrays, runner_ids = _build_numpy_dataset(all_profiles, stats=stats, held_out=held_out)
        save_normalization(stats, NORMALIZATION_PATH)
        n       = len(runner_ids)
        is_val  = np.isin(runner_ids, sorted(held_out))
        n_train = n - int(is_val.sum())
        if n_train == 0 or n_train == n:
            raise ValueError(f"the held-out runners leave {n_train} training and {n - n_train} validation rows of {n}")
        val     = tuple(a[is_val] for a in arrays)
        (r_cont, r_gender,
         p_cont, p_activity, p_phase, targets) = (a[~is_val] for a in arrays)
        print(f"  Training on {n_train} entries, validating on {n - n_train} of {n} "
              f"({len(held_out)} held-out runners)  ({n_train // BATCH_SIZE + 1} batches/epoch)")

        self._build_model_variables(all_profiles)

        best_loss      = float("inf")
        patience_count = 0
        best_epoch     = 0       # the epoch whose weights are kept
        stopped_by_patience = False

        for epoch in range(1, MAX_EPOCHS + 1):
            idx        = np.random.permutation(n_train)
            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, n_train, BATCH_SIZE):
                b = idx[start:start + BATCH_SIZE]
                loss = self._train_batch(
                    tf.constant(r_cont[b]),
                    tf.constant(r_gender[b]),
                    tf.constant(p_cont[b]),
                    tf.constant(p_activity[b]),
                    tf.constant(p_phase[b]),
                    tf.constant(targets[b]),
                )
                epoch_loss += float(loss.numpy())
                n_batches  += 1

            epoch_loss /= max(n_batches, 1)
            val_loss    = self._validation_loss(*val)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:>3}/{MAX_EPOCHS}  loss={epoch_loss:.6f}  val_loss={val_loss:.6f}")

            # The validation loss, not the training loss, as the sequence arms' EarlyStopping
            # (monitor="val_loss", strict improvement, restore_best_weights=True): the weights kept are the
            # best validation epoch's
            if val_loss < best_loss:
                best_loss      = val_loss
                patience_count = 0
                best_epoch     = epoch
                self.runner_tower.save_weights(RUNNER_WEIGHTS)
                self.plan_tower.save_weights(PLAN_WEIGHTS)
                saved = True
            else:
                patience_count += 1
                if patience_count >= EARLY_STOP_PAT:
                    print(f"  Early stopping at epoch {epoch}")
                    stopped_by_patience = True
                    break

        # What ended training, and the kept epoch
        self.stop_record = stop_record(stopped_by_patience, best_epoch, epoch, MAX_EPOCHS)
        # The kept epoch's validation loss, the arm's own selection score
        self.best_val_loss = float(best_loss)
        print(f"\n  Pre-training complete. Best val_loss: {best_loss:.6f}")
        print(f"  {format_stop_record(self.stop_record)}")
        print(f"  Runner tower -> {RUNNER_WEIGHTS}")
        print(f"  Plan tower   -> {PLAN_WEIGHTS}")
        print(f"  Normalization -> {NORMALIZATION_PATH}")

        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write("Two-Tower Pre-Training Report\n")
            f.write(f"Training runners : {len(training)}\n")
            f.write(f"Training entries : {n_train}\n")
            f.write(f"Validation entries : {n - n_train}\n")
            f.write(f"Best val_loss    : {best_loss:.6f}\n")
            f.write(f"Stop             : {format_stop_record(self.stop_record)}\n")
        if saved:   # describe only artifacts this run wrote
            write_pretrain_manifest(expected)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    TwoTowerPretrain().run()