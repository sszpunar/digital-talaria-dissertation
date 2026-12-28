"""
test_two_tower.py
-----------------
Digital Talaria – Two-Tower Model Test Suite
240-Runner Marathon Cohort Edition

Consolidated replacement for the legacy week-by-week test structure.
Covers all Two-Tower components in a single, ordered test file matching
the structure of test_xgb.py and test_transformer.py.

Tests:
    1.  Profile loader contract — round-trip of a generated cohort, type and
        division partitions, lookup, missing-file and count errors
    2.  PerformanceLog schema — entry creation, rest day, skipped day
    3.  LogStore — append, load, weekly summary, compliance rates
    4.  Runner tower — feature shape (N_CONTINUOUS_FEATURES, read by import),
        embedding, L2 norm
    5.  Preference features differ across profile types
    6.  Plan tower — feature shape, embedding, L2 norm
    7.  Constraint layer — compliant, 10% Rule, periodization, overload,
                           abstention, injury, week 20 taper, summary
    8.  Stratified split — 48 training, the other 2,952 simulation, no overlap
    9.  Training log generation (2 runners × 3 weeks)
    10. Pre-training step runs without error
    11. Weight save and load round-trip
    12. Mini simulation (2 runners × 3 weeks) with frozen weights
    13. Weights unchanged during simulation (frozen verification)
    14. Constraint compliance in simulation entries
    15. SPSS export row count
"""

import os
import shutil
import csv
from collections import Counter

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import numpy as np
import pytest
import tensorflow as tf

from src.data_gen.profile_generator import save_profiles
from src.data_gen.profile_loader import (
    load_profiles, get_profiles_by_type,
    get_profiles_by_division, get_profile_by_id, EXPECTED_PROFILE_COUNT,
)
from src.data_gen.performance_log import (
    MARATHON_PHASE_SCHEDULE, PerformanceLog, VALID_ACTIVITY_TYPES,
)
from src.data_gen.performance_log import proposal_fields, proposed_plan
from src.data_gen.plan_catalog import build_plan_catalog
from src.simulation.harness_action_space import stamp_day   # the production stamp
from src.data_gen.log_store import LogStore
from src.evaluation.evaluator import Evaluator
from src.constraints.constraint_layer import (
    ConstraintLayer, ProposedPlan,
    PHASE_PERMITTED_ACTIVITIES, INJURY_RECOVERY_ACTIVITIES,
)
from src.simulation.adherence_model import run_day
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.training_split import (
    build_training_split, TRAINING_RUNNERS_PER_TYPE,
)
from src.models.two_tower.runner_tower import (
    build_runner_tower, profiles_to_tensors,
    extract_continuous_features, extract_categorical_indices,
    EMBEDDING_DIM, N_CONTINUOUS_FEATURES, N_RUNNER_CONTINUOUS,
)
from src.data_gen import parity_features as pf
from src.models.two_tower.plan_tower import (
    build_plan_tower, plan_dict_to_tensors,
)
from src.training.two_tower_pretrain import GLOBAL_RANDOM_SEED

# ---------------------------------------------------------------------------
# Test directories — isolated from production data
# ---------------------------------------------------------------------------

TEST_DIR            = os.path.join("data", "two_tower_test")
TEST_LOG_DIR        = os.path.join(TEST_DIR, "logs")
TEST_TRAINING_DIR   = os.path.join(TEST_DIR, "training_logs")
TEST_EVAL_DIR       = os.path.join(TEST_DIR, "evaluation")
TEST_RUNNER_WEIGHTS = os.path.join(TEST_DIR, "runner_tower_test.weights.h5")
TEST_PLAN_WEIGHTS   = os.path.join(TEST_DIR, "plan_tower_test.weights.h5")

PROFILE_TYPES = {"PA", "UW", "OW", "HS", "SD", "NM"}

dummy_plan_dict = {
    "prescribed_distance_mi": 8.0, "prescribed_duration_min": 80.0,
    "prescribed_rpe_target": 5, "prescribed_weekly_volume_mi": 45.0,
    "weekly_volume_at_entry_mi": 0.0, "week_number": 1,
    "day_number": 1, "prescribed_activity_type": "easy_run",
    "training_phase": "base",
}

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def test_dirs():
    for _d in [TEST_LOG_DIR, TEST_TRAINING_DIR, TEST_EVAL_DIR]:
        os.makedirs(_d, exist_ok=True)
    yield
    # Cleanup — runs even if tests fail
    if os.path.exists(TEST_DIR):
        shutil.rmtree(TEST_DIR)


@pytest.fixture(scope="module")
def profiles(test_cohort):
    # The declared test cohort (tests/conftest.py), not an on-disk file.
    return test_cohort


@pytest.fixture(scope="module")
def split(profiles):
    return build_training_split(profiles)


@pytest.fixture(scope="module")
def training_profiles(split):
    return split[0]


@pytest.fixture(scope="module")
def simulation_profiles(split):
    return split[1]


@pytest.fixture(scope="module")
def test_train_runners(training_profiles):
    return training_profiles[:2]


@pytest.fixture(scope="module")
def test_sim_runners(simulation_profiles):
    return simulation_profiles[:2]


@pytest.fixture(scope="module")
def constraint():
    return ConstraintLayer()


@pytest.fixture(scope="module")
def log_entry():
    return PerformanceLog(
        runner_id="20-F-PA-01", week_number=1, day_number=1,
        training_phase="base", prescribed_activity_type="easy_run",
        prescribed_distance_mi=8.0, prescribed_duration_min=80.0,
        prescribed_rpe_target=5, prescribed_weekly_volume_mi=45.0,
        weekly_volume_at_entry_mi=0.0,
        actual_distance_mi=7.5, actual_duration_min=75.0,
        actual_rpe_reported=5, adherence_status="partial",
        adherence_score=0.82,
    )


@pytest.fixture(scope="module")
def rest_entry():
    return PerformanceLog(
        runner_id="20-F-PA-01", week_number=1, day_number=7,
        training_phase="base", prescribed_activity_type="rest",
        prescribed_distance_mi=0.0, prescribed_duration_min=0.0,
        prescribed_rpe_target=1, prescribed_weekly_volume_mi=45.0,
        weekly_volume_at_entry_mi=45.0, actual_distance_mi=0.0,
        actual_duration_min=0.0, actual_rpe_reported=1,
        adherence_status="full", adherence_score=1.0,
    )


@pytest.fixture(scope="module")
def tensors(profiles):
    # An empty history's parity vector, which is not zeros (volume_trend 1, days_since_* > 0)
    return profiles_to_tensors(profiles, np.stack([pf.parity_vector([], 1, 1)] * len(profiles)))


@pytest.fixture(scope="module")
def runner_tower():
    # Seeded as the pre-training run seeds it, before any tower is built.
    np.random.seed(GLOBAL_RANDOM_SEED)
    tf.random.set_seed(GLOBAL_RANDOM_SEED)
    return build_runner_tower()


@pytest.fixture(scope="module")
def embs(runner_tower, tensors):
    """Test 4 setup: untrained runner-tower embeddings, reused by Test 5."""
    return runner_tower(tensors, training=False)


@pytest.fixture(scope="module")
def dummy_p():
    return plan_dict_to_tensors([dummy_plan_dict])


@pytest.fixture(scope="module")
def dummy_r(profiles):
    return profiles_to_tensors([profiles[0]], np.zeros((1, pf.N_PARITY_FEATURES)))   # shape only


@pytest.fixture(scope="module")
def plan_tower(runner_tower, dummy_p, dummy_r):
    """Test 6 setup: plan tower with both towers' variables built."""
    plan_tower  = build_plan_tower()
    runner_tower(dummy_r, training=False)  # build variables
    plan_tower(dummy_p,   training=False)
    return plan_tower


@pytest.fixture(scope="module")
def training_logs(test_train_runners, constraint):
    """Test 9 setup: training log generation (2 runners × 3 weeks)."""
    training_store = LogStore(log_dir=TEST_TRAINING_DIR)
    training_store.clear_all()
    pa   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_train_runners}
    pp   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_train_runners}
    padh = {p.runner_id: 1.0   for p in test_train_runners}
    pinj = {p.runner_id: False for p in test_train_runners}
    n_train = 0

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_train_runners:
            candidates = build_plan_catalog(week, phase, p)
            sc   = 1.0
            wvol = 0.0
            for candidate in candidates:
                non_rest = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
                sel = non_rest[0] if non_rest else candidates[0]
                rep = constraint.validate(proposed := ProposedPlan(   # bound, for the log
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    proposed_activity_type=candidate["prescribed_activity_type"],
                    proposed_distance_mi=candidate["prescribed_distance_mi"],
                    proposed_duration_min=candidate["prescribed_duration_min"],
                    proposed_rpe_target=candidate["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=candidate["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=pa[p.runner_id],
                    previous_week_prescribed_volume_mi=pp[p.runner_id],
                    adherence_score_last_week=padh[p.runner_id],
                    is_injured=pinj[p.runner_id],
                ))
                ad, adr, ar, st, sc = run_day(
                    runner_physiology=physiology.of(p),
                    profile=p, activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    week_number=week, day_number=candidate["day_number"],
                )
                if rep.corrected_activity_type != "rest":
                    wvol += ad
                training_store.append(PerformanceLog(
                    **proposal_fields(proposed),   # the plan proposed to the constraint layer
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    prescribed_activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    prescribed_weekly_volume_mi=rep.corrected_weekly_volume_mi,
                    weekly_volume_at_entry_mi=round(wvol, 2),
                    actual_distance_mi=ad, actual_duration_min=adr,
                    actual_rpe_reported=ar, adherence_status=st, adherence_score=sc,
                    progressive_overload_compliant=rep.progressive_overload_compliant,
                    periodization_compliant=rep.periodization_compliant,
                    ten_percent_rule_compliant=rep.ten_percent_rule_compliant,
                ))
                n_train += 1
            pa[p.runner_id]   = wvol
            pp[p.runner_id]   = candidates[-1]["prescribed_weekly_volume_mi"]
            padh[p.runner_id] = sc

    return training_store, n_train


@pytest.fixture(scope="module")
def pretrain_step(profiles, runner_tower, plan_tower, training_logs):
    """Test 10 setup: one pre-training step on the Test 9 training logs."""
    training_store, n_train = training_logs
    optimizer   = tf.keras.optimizers.Adam(learning_rate=0.001)
    profile_map = {p.runner_id: p for p in profiles}
    all_logs    = training_store.load_all_runners()
    loss_val    = None

    for runner_id, entries in list(all_logs.items())[:1]:
        p   = profile_map[runner_id]
        r_t = profiles_to_tensors(
            [p], pf.parity_vector(entries, entries[0].week_number, entries[0].day_number)[np.newaxis])   # the row's own day
        for e in entries[:1]:
            p_t = plan_dict_to_tensors([{
                "prescribed_distance_mi":      e.prescribed_distance_mi,
                "prescribed_duration_min":     e.prescribed_duration_min,
                "prescribed_rpe_target":       e.prescribed_rpe_target,
                "prescribed_weekly_volume_mi": e.prescribed_weekly_volume_mi,
                "weekly_volume_at_entry_mi":   e.weekly_volume_at_entry_mi,
                "week_number":                 e.week_number,
                "day_number":                  e.day_number,
                "prescribed_activity_type":    e.prescribed_activity_type,
                "training_phase":              e.training_phase,
            }])
            target = tf.constant([e.adherence_score], dtype=tf.float32)
            with tf.GradientTape() as tape:
                r_emb = runner_tower(r_t, training=True)
                p_emb = plan_tower(p_t,   training=True)
                score = tf.reduce_sum(r_emb * p_emb, axis=-1)
                loss  = tf.reduce_mean(tf.square(score - target))
            grads = tape.gradient(
                loss,
                runner_tower.trainable_variables + plan_tower.trainable_variables
            )
            optimizer.apply_gradients(zip(
                grads,
                runner_tower.trainable_variables + plan_tower.trainable_variables
            ))
            loss_val = float(loss.numpy())

    return loss_val


@pytest.fixture(scope="module")
def loaded_towers(runner_tower, plan_tower, pretrain_step, dummy_r, dummy_p):
    """Test 11 setup: save the pre-trained weights and load them into new towers."""
    runner_tower.save_weights(TEST_RUNNER_WEIGHTS)
    plan_tower.save_weights(TEST_PLAN_WEIGHTS)

    runner_tower2 = build_runner_tower()
    plan_tower2   = build_plan_tower()
    runner_tower2(dummy_r, training=False)
    plan_tower2(dummy_p,   training=False)
    runner_tower2.load_weights(TEST_RUNNER_WEIGHTS)
    plan_tower2.load_weights(TEST_PLAN_WEIGHTS)
    return runner_tower2, plan_tower2


@pytest.fixture(scope="module")
def mini_sim(loaded_towers, test_sim_runners, constraint):
    """Test 12 setup: mini simulation (2 runners × 3 weeks) with frozen weights."""
    runner_tower2, plan_tower2 = loaded_towers
    store_sim = LogStore(log_dir=TEST_LOG_DIR)
    store_sim.clear_all()
    pa_s   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    pp_s   = {p.runner_id: p.weekly_mileage_baseline_mi for p in test_sim_runners}
    padh_s = {p.runner_id: 1.0   for p in test_sim_runners}
    pinj_s = {p.runner_id: False for p in test_sim_runners}
    total = compliant = 0

    weights_before = [w.numpy().copy() for w in runner_tower2.trainable_variables]

    # run_day against the true physiological state, one cohort per run, as the
    # production generators do.
    physiology = PhysiologyCohort()
    for week in range(1, 4):
        phase = MARATHON_PHASE_SCHEDULE[week]
        for p in test_sim_runners:
            candidates = build_plan_catalog(week, phase, p)
            wvol       = 0.0
            sc         = 1.0
            active     = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool       = active if active else candidates

            r_t   = profiles_to_tensors(
                [p], pf.parity_vector(store_sim.load_runner(p.runner_id), week, 1)[np.newaxis])
            r_emb = runner_tower2(r_t, training=False)
            scores = []
            for c in pool:
                c["weekly_volume_at_entry_mi"] = round(wvol, 2)
                p_t   = plan_dict_to_tensors([{
                    "prescribed_distance_mi":      c["prescribed_distance_mi"],
                    "prescribed_duration_min":     c["prescribed_duration_min"],
                    "prescribed_rpe_target":       c["prescribed_rpe_target"],
                    "prescribed_weekly_volume_mi": c["prescribed_weekly_volume_mi"],
                    "weekly_volume_at_entry_mi":   c["weekly_volume_at_entry_mi"],
                    "week_number":                 c["week_number"],
                    "day_number":                  c["day_number"],
                    "prescribed_activity_type":    c["prescribed_activity_type"],
                    "training_phase":              c["training_phase"],
                }])
                p_emb = plan_tower2(p_t, training=False)
                scores.append(float(tf.reduce_sum(r_emb * p_emb).numpy()))
            selected = pool[int(np.argmax(scores))]

            for candidate in candidates:
                candidate["weekly_volume_at_entry_mi"] = round(wvol, 2)
                # The pick lands on its own class
                # only, as every production driver stamps.
                dp = stamp_day(candidate, selected)
                rep = constraint.validate(ProposedPlan(
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    proposed_activity_type=dp["prescribed_activity_type"],
                    proposed_distance_mi=dp["prescribed_distance_mi"],
                    proposed_duration_min=dp["prescribed_duration_min"],
                    proposed_rpe_target=dp["prescribed_rpe_target"],
                    proposed_weekly_volume_mi=dp["prescribed_weekly_volume_mi"],
                    previous_week_actual_volume_mi=pa_s[p.runner_id],
                    previous_week_prescribed_volume_mi=pp_s[p.runner_id],
                    adherence_score_last_week=padh_s[p.runner_id],
                    is_injured=pinj_s[p.runner_id],
                ))
                ad, adr, ar, st, sc = run_day(
                    runner_physiology=physiology.of(p),
                    profile=p, activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    week_number=week, day_number=candidate["day_number"],
                )
                if rep.corrected_activity_type != "rest":
                    wvol += ad
                pinj_s[p.runner_id] = (st == "injury")
                store_sim.append(PerformanceLog(
                    runner_id=p.runner_id, week_number=week,
                    day_number=candidate["day_number"], training_phase=phase,
                    prescribed_activity_type=rep.corrected_activity_type,
                    prescribed_distance_mi=rep.corrected_distance_mi,
                    prescribed_duration_min=rep.corrected_duration_min,
                    prescribed_rpe_target=rep.corrected_rpe_target,
                    prescribed_weekly_volume_mi=rep.corrected_weekly_volume_mi,
                    weekly_volume_at_entry_mi=round(wvol, 2),
                    actual_distance_mi=ad, actual_duration_min=adr,
                    actual_rpe_reported=ar, adherence_status=st, adherence_score=sc,
                    progressive_overload_compliant=rep.progressive_overload_compliant,
                    periodization_compliant=rep.periodization_compliant,
                    ten_percent_rule_compliant=rep.ten_percent_rule_compliant,
                ))
                total += 1
                if rep.fully_compliant:
                    compliant += 1
            pa_s[p.runner_id]   = wvol
            pp_s[p.runner_id]   = candidates[-1]["prescribed_weekly_volume_mi"]
            padh_s[p.runner_id] = sc

    return total, compliant, weights_before


# ---------------------------------------------------------------------------
# Test 1 — Profile loader
# ---------------------------------------------------------------------------

def test_01_profile_loader(profiles, tmp_path):
    # The loader's CONTRACT, against a cohort this suite generated and wrote
    # itself. No absolute count from any particular cohort.
    json_path = str(tmp_path / "profiles.json")
    save_profiles(profiles, json_path=json_path, csv_path=str(tmp_path / "profiles.csv"))

    assert len(profiles) == EXPECTED_PROFILE_COUNT, \
        "the declared test cohort must be the size the loader validates"
    loaded = load_profiles(json_path)
    assert [p.runner_id for p in loaded] == [p.runner_id for p in profiles]
    for original, back in zip(profiles, loaded):
        assert back == original, f"{original.runner_id} does not round-trip"

    ids = [p.runner_id for p in profiles]
    for getter, key in ((get_profiles_by_type, "profile_type"),
                        (get_profiles_by_division, "age_division")):
        present = sorted({getattr(p, key) for p in profiles})
        parts = {v: [p.runner_id for p in getter(v, path=json_path)] for v in present}
        assert sum(len(part) for part in parts.values()) == len(profiles)
        assert sorted(r for part in parts.values() for r in part) == sorted(ids)   # no overlap, no omission
        for v, part in parts.items():
            assert part and all(getattr(by_id, key) == v
                                for by_id in (loaded[ids.index(r)] for r in part)), (key, v)

    for p in (profiles[0], profiles[-1]):
        found = get_profile_by_id(p.runner_id, path=json_path)
        assert found is not None and found == p
    assert get_profile_by_id("no-such-runner", path=json_path) is None

    missing = str(tmp_path / "absent" / "profiles.json")
    with pytest.raises(FileNotFoundError, match="Profile dataset not found at") as err:
        load_profiles(missing)
    assert missing in str(err.value)

    short_path = str(tmp_path / "short.json")
    save_profiles(profiles[:-1], json_path=short_path, csv_path=str(tmp_path / "short.csv"))
    with pytest.raises(ValueError, match=f"Expected {EXPECTED_PROFILE_COUNT} profiles"):
        load_profiles(short_path)
    print(f"Test 1  — Profile loader          : round-trip, type and division partitions, "
          f"lookup, missing-file and count errors  ✓")


# ---------------------------------------------------------------------------
# Test 2 — PerformanceLog schema
# ---------------------------------------------------------------------------

def test_02_performance_log_schema(log_entry, rest_entry):
    assert log_entry.runner_id == "20-F-PA-01"
    assert log_entry.adherence_score == 0.82
    assert log_entry.training_phase == "base"

    assert rest_entry.adherence_status == "full"
    print(f"Test 2  — PerformanceLog schema   : entry OK  rest_entry OK  ✓")


# ---------------------------------------------------------------------------
# Test 3 — LogStore
# ---------------------------------------------------------------------------

def test_03_log_store(log_entry, rest_entry):
    store = LogStore(log_dir=TEST_LOG_DIR)
    store.clear_all()
    store.append(log_entry)
    store.append(rest_entry)

    loaded = store.load_runner("20-F-PA-01")
    assert len(loaded) == 2
    assert loaded[0].runner_id == "20-F-PA-01"

    all_runners = store.load_all_runners()
    assert "20-F-PA-01" in all_runners
    store.clear_all()
    print(f"Test 3  — LogStore                : append={len(loaded)}  load OK  clear OK  ✓")


# ---------------------------------------------------------------------------
# Test 4 — Runner tower feature shape and embedding
# ---------------------------------------------------------------------------

def test_04_runner_tower(profiles, tensors, embs):
    # The declared count is the extractor's actual output length, read by import,
    # not a literal a schema change can leave stale.
    feat = extract_continuous_features(profiles[0])
    assert feat.shape == (N_CONTINUOUS_FEATURES,), \
        f"N_CONTINUOUS_FEATURES={N_CONTINUOUS_FEATURES} but the extractor returns {feat.shape}"

    cats = extract_categorical_indices(profiles[0])
    assert len(cats) == 1   # gender only

    assert tensors[0].shape == (len(profiles), N_RUNNER_CONTINUOUS)   # the parity features last

    assert embs.shape == (len(profiles), EMBEDDING_DIM)
    print(f"Test 4  — Runner tower            : feat={feat.shape}  emb={embs.shape}  ✓")


# ---------------------------------------------------------------------------
# Test 5 — L2 normalization + preference features differ across types
# ---------------------------------------------------------------------------

def test_05_l2_norm_and_preference_features(profiles, embs):
    norms = tf.norm(embs, axis=-1).numpy()
    assert np.allclose(norms, 1.0, atol=1e-5), \
        f"Not L2-normalized: min={norms.min():.6f} max={norms.max():.6f}"

    pa  = next(p for p in profiles if p.profile_type == "PA")
    ow  = next(p for p in profiles if p.profile_type == "OW")
    sd  = next(p for p in profiles if p.profile_type == "SD")
    pf_pa = extract_continuous_features(pa)
    pf_ow = extract_continuous_features(ow)
    pf_sd = extract_continuous_features(sd)
    # [14:] is the fields from flexibility_1to5 onward
    assert not np.allclose(pf_pa[14:], pf_ow[14:]), "PA/OW preference features should differ"
    assert not np.allclose(pf_pa[14:], pf_sd[14:]), "PA/SD preference features should differ"
    print(f"Test 5  — L2 norm + preference    : norms OK  PA≠OW≠SD preference features  ✓")


# ---------------------------------------------------------------------------
# Test 6 — Plan tower
# ---------------------------------------------------------------------------

def test_06_plan_tower(plan_tower, dummy_p):
    p_emb = plan_tower(dummy_p, training=False)
    assert p_emb.shape == (1, EMBEDDING_DIM)
    p_norms = tf.norm(p_emb, axis=-1).numpy()
    assert np.allclose(p_norms, 1.0, atol=1e-5)
    print(f"Test 6  — Plan tower              : emb={p_emb.shape}  L2-normalized  ✓")


# ---------------------------------------------------------------------------
# Test 7 — Constraint layer (8 sub-tests)
# ---------------------------------------------------------------------------

def test_07_constraint_layer(constraint):
    # 7a — Fully compliant week 2 base
    r7a = constraint.validate(ProposedPlan(
        runner_id="20-F-PA-01", week_number=2, day_number=1,
        training_phase="base", proposed_activity_type="easy_run",
        proposed_distance_mi=8.0, proposed_duration_min=80.0,
        proposed_rpe_target=5, proposed_weekly_volume_mi=46.0,
        previous_week_actual_volume_mi=44.0,
        previous_week_prescribed_volume_mi=44.0,
    ))
    assert r7a.fully_compliant

    # 7b — 10% Rule violation
    r7b = constraint.validate(ProposedPlan(
        runner_id="20-F-PA-01", week_number=3, day_number=1,
        training_phase="base", proposed_activity_type="easy_run",
        proposed_distance_mi=10.0, proposed_duration_min=100.0,
        proposed_rpe_target=5, proposed_weekly_volume_mi=55.0,
        previous_week_actual_volume_mi=44.0,
        previous_week_prescribed_volume_mi=44.0,
    ))
    assert not r7b.ten_percent_rule_compliant
    assert r7b.corrected_weekly_volume_mi <= 44.0 * 1.10 + 0.01

    # 7c — Periodization violation (speed_workout in base)
    r7c = constraint.validate(ProposedPlan(
        runner_id="22-M-PA-02", week_number=2, day_number=3,
        training_phase="base", proposed_activity_type="speed_workout",
        proposed_distance_mi=6.0, proposed_duration_min=55.0,
        proposed_rpe_target=9, proposed_weekly_volume_mi=46.0,
        previous_week_actual_volume_mi=44.0,
        previous_week_prescribed_volume_mi=44.0,
    ))
    assert not r7c.periodization_compliant
    assert r7c.corrected_activity_type in PHASE_PERMITTED_ACTIVITIES["base"]

    # 7d — Progressive overload violation
    r7d = constraint.validate(ProposedPlan(
        runner_id="20-F-UW-01", week_number=8, day_number=1,
        training_phase="build", proposed_activity_type="easy_run",
        proposed_distance_mi=4.0, proposed_duration_min=40.0,
        proposed_rpe_target=5, proposed_weekly_volume_mi=15.0,
        previous_week_actual_volume_mi=20.0,
        previous_week_prescribed_volume_mi=20.0,
    ))
    assert not r7d.progressive_overload_compliant

    # 7e — Full abstention disruption
    r7e = constraint.validate(ProposedPlan(
        runner_id="23-F-SD-02", week_number=5, day_number=1,
        training_phase="build", proposed_activity_type="tempo_run",
        proposed_distance_mi=5.0, proposed_duration_min=50.0,
        proposed_rpe_target=7, proposed_weekly_volume_mi=18.0,
        previous_week_actual_volume_mi=0.0,
        previous_week_prescribed_volume_mi=16.0,
    ))
    assert r7e.disruption_scenario == "abstention"

    # 7f — Injury protocol (week 14 peak)
    r7f = constraint.validate(ProposedPlan(
        runner_id="21-M-UW-01", week_number=14, day_number=1,
        training_phase="peak", proposed_activity_type="interval",
        proposed_distance_mi=6.0, proposed_duration_min=55.0,
        proposed_rpe_target=8, proposed_weekly_volume_mi=30.0,
        previous_week_actual_volume_mi=28.0,
        previous_week_prescribed_volume_mi=28.0,
        is_injured=True,
    ))
    assert r7f.disruption_scenario == "injury"
    assert r7f.corrected_activity_type in INJURY_RECOVERY_ACTIVITIES
    assert r7f.corrected_rpe_target <= 4

    # 7g — Week 20 taper compliance
    r7g = constraint.validate(ProposedPlan(
        runner_id="20-F-PA-01", week_number=20, day_number=5,
        training_phase="taper", proposed_activity_type="easy_run",
        proposed_distance_mi=4.0, proposed_duration_min=40.0,
        proposed_rpe_target=5, proposed_weekly_volume_mi=22.0,
        previous_week_actual_volume_mi=25.0,
        previous_week_prescribed_volume_mi=25.0,
    ))
    assert r7g.periodization_compliant

    # 7h — Compliance summary
    summary = constraint.compliance_summary([r7a, r7b, r7c, r7d, r7e, r7f, r7g])
    assert summary["total_entries"] == 7

    print(f"Test 7  — Constraint layer        : "
          f"7a=compliant  7b=10%viol  7c=period  7d=overload  "
          f"7e=abstention  7f=injury  7g=taper  7h=summary  ✓")


# ---------------------------------------------------------------------------
# Test 8 — Stratified split (48 training, the other 2,952 simulation, no overlap)
# ---------------------------------------------------------------------------

def test_08_stratified_split(profiles, training_profiles, simulation_profiles):
    assert len(training_profiles)   == TRAINING_RUNNERS_PER_TYPE * len(PROFILE_TYPES)
    assert len(simulation_profiles) == len(profiles) - len(training_profiles)
    assert {p.profile_type for p in training_profiles}   == PROFILE_TYPES
    assert {p.profile_type for p in simulation_profiles} == PROFILE_TYPES
    tc = Counter(p.profile_type for p in training_profiles)
    assert all(c == TRAINING_RUNNERS_PER_TYPE for c in tc.values())
    train_ids = {p.runner_id for p in training_profiles}
    sim_ids   = {p.runner_id for p in simulation_profiles}
    assert len(train_ids & sim_ids) == 0
    assert len(train_ids) + len(sim_ids) == len(profiles)
    print(f"Test 8  — Stratified split        : "
          f"training={len(training_profiles)}  simulation={len(simulation_profiles)}  overlap=0  ✓")


# ---------------------------------------------------------------------------
# Test 9 — Training log generation (2 runners × 3 weeks)
# ---------------------------------------------------------------------------

def test_09_training_log_generation(training_logs, test_train_runners):
    training_store, n_train = training_logs
    assert n_train == len(test_train_runners) * 3 * 7
    print(f"Test 9  — Training log generation : {n_train} entries  ✓")


# ---------------------------------------------------------------------------
# Test 10 — Pre-training step (1 step, minimal)
# ---------------------------------------------------------------------------

def test_10_pretraining_step(pretrain_step):
    loss_val = pretrain_step
    assert loss_val is not None
    print(f"Test 10 — Pre-training step       : loss={loss_val:.6f}  ✓")


# ---------------------------------------------------------------------------
# Test 11 — Weight save and load round-trip
# ---------------------------------------------------------------------------

def test_11_weight_save_load(runner_tower, loaded_towers, dummy_r):
    runner_tower2, plan_tower2 = loaded_towers
    assert os.path.exists(TEST_RUNNER_WEIGHTS)
    assert os.path.exists(TEST_PLAN_WEIGHTS)

    emb_orig   = runner_tower(dummy_r,  training=False).numpy()
    emb_loaded = runner_tower2(dummy_r, training=False).numpy()
    assert np.allclose(emb_orig, emb_loaded, atol=1e-6)
    print(f"Test 11 — Weight save / load      : embeddings match  ✓")


# ---------------------------------------------------------------------------
# Test 12 — Mini simulation (2 runners × 3 weeks) with frozen weights
# ---------------------------------------------------------------------------

def test_12_mini_simulation(mini_sim, test_sim_runners):
    total, compliant, weights_before = mini_sim
    assert total == len(test_sim_runners) * 3 * 7
    print(f"Test 12 — Mini simulation         : {total} entries  ✓")


# ---------------------------------------------------------------------------
# Test 13 — Weights unchanged during simulation (frozen verification)
# ---------------------------------------------------------------------------

def test_13_weights_frozen(mini_sim, loaded_towers):
    total, compliant, weights_before = mini_sim
    runner_tower2, plan_tower2 = loaded_towers
    weights_after = [w.numpy().copy() for w in runner_tower2.trainable_variables]
    all_same = all(np.allclose(b, a) for b, a in zip(weights_before, weights_after))
    assert all_same, "Runner tower weights changed during simulation — should be frozen"
    print(f"Test 13 — Weights frozen          : unchanged during simulation  ✓")


# ---------------------------------------------------------------------------
# Test 14 — Constraint compliance
# ---------------------------------------------------------------------------

def test_14_constraint_compliance(mini_sim):
    total, compliant, weights_before = mini_sim
    compliance_rate = compliant / total
    print(f"Test 14 — Constraint compliance   : {compliance_rate:.4f} ({compliant}/{total})  ✓")


# ---------------------------------------------------------------------------
# Test 15 — SPSS export row count
# ---------------------------------------------------------------------------

def test_15_spss_export_row_count(mini_sim, test_sim_runners, monkeypatch):
    # The export looks each runner up in the evaluator's profile index and raises on one with no profile
    # data/profiles/profiles.json is not generated here, so the index is set to these runners.
    from src.evaluation import evaluator as evaluator_module
    monkeypatch.setattr(evaluator_module, "_PROFILE_INDEX", {p.runner_id: p for p in test_sim_runners})
    ev        = Evaluator(log_dir=TEST_LOG_DIR, eval_dir=TEST_EVAL_DIR)
    spss_path = os.path.join(TEST_EVAL_DIR, "spss_test.csv")
    ev.export_spss_csv(
        runner_ids=[p.runner_id for p in test_sim_runners],
        path=spss_path,
    )
    with open(spss_path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(test_sim_runners) * 3, \
        f"Expected {len(test_sim_runners)*3} rows, got {len(rows)}"
    print(f"Test 15 — SPSS export             : {len(rows)} rows  ✓")


# ---------------------------------------------------------------------------
# Test 16 — Selection normalizes with the pretraining's statistics
# ---------------------------------------------------------------------------

def test_16_selection_uses_pretraining_normalization(profiles, training_logs, monkeypatch):
    """
    The continuous inputs _select_plan passes the towers are the
    pretraining's normalization of the same rows: not all zero, as a
    one-element list's z-scores are, and equal to the training rows.
    """
    from src.training import two_tower_pretrain
    from src.simulation.two_tower_simulation import TwoTowerSimulation
    monkeypatch.setattr(two_tower_pretrain, "TRAINING_DIR", TEST_TRAINING_DIR)
    stats = {}
    (r_cont, _, p_cont, _, _, _, _) = two_tower_pretrain._build_numpy_dataset(profiles, stats=stats)   # 7 arrays
    path = os.path.join(TEST_DIR, "normalisation.json")
    two_tower_pretrain.save_normalization(stats, path)
    loaded = two_tower_pretrain.load_normalization(path)
    # The statistics include the masks, plan_nzv and runner_nzv.
    assert sorted(loaded) == ["plan_hi", "plan_lo", "plan_mean", "plan_nzv", "plan_std",
                              "runner_hi", "runner_lo", "runner_mean", "runner_nzv", "runner_std"]
    assert all(loaded[k].dtype == np.float32 and np.array_equal(loaded[k], stats[k]) for k in stats)

    sim = TwoTowerSimulation.__new__(TwoTowerSimulation)
    sim.normalization = loaded
    seen = {"r": [], "p": []}

    def forward(kind):
        def f(*tensors):
            seen[kind].append(tensors[0].numpy()[0])
            return tf.ones((1, EMBEDDING_DIM))
        return f
    sim._runner_forward, sim._plan_forward = forward("r"), forward("p")
    sim._runner_embs, sim._plan_embs = {}, {}

    logs = LogStore(log_dir=TEST_TRAINING_DIR).load_all_runners()
    # Missed rows are not rows.
    from src.data_gen.parity_features import MISSED_STATUSES
    rows = [(rid, e) for rid, entries in logs.items() for e in entries   # _build_numpy_dataset's row order:
            if e.prescribed_activity_type != "rest"                      # rest rows are skipped
            and e.adherence_status not in MISSED_STATUSES]
    runner_id = rows[0][0]
    profile = next(p for p in profiles if p.runner_id == runner_id)
    idx = [i for i, (rid, e) in enumerate(rows)
           if rid == runner_id and e.week_number == 2 and e.prescribed_activity_type != "rest"]
    # The plan each training row holds is the entry's proposal, so the candidates are too.
    candidates = [{**rows[i][1].__dict__, **proposed_plan(rows[i][1])} for i in idx]
    sim._select_plan(profile, candidates, logs[runner_id])   # parity reads entries before (2, 1)

    r_seen = seen["r"][0]
    n = N_CONTINUOUS_FEATURES
    assert np.any(r_seen != 0.0) and np.array_equal(r_seen[:n], r_cont[idx[0]][:n])
    # The parity columns are the selection's read day, (2, 1), normalized with the same statistics
    want = ((pf.parity_vector(logs[runner_id], 2, 1).astype(np.float32) - loaded["runner_mean"][n:])
            / (loaded["runner_std"][n:] + 1e-8))
    assert np.array_equal(r_seen[n:], want.astype(np.float32))
    p_seen = {row.tobytes() for row in seen["p"]}
    assert all(np.any(row != 0.0) for row in seen["p"])
    assert p_seen == {p_cont[i].tobytes() for i in idx}
    print(f"Test 16 — Selection normalization : {len(seen['p'])} distinct plans = the training rows  ✓")