"""
test_tfn.py
-----------
Digital Talaria – Talaria Fusion Network (TFN)
Unified test suite — all TFN components, safety layer, and integration.

Test sections:
    A — TFNConfig (labels, factory flags, leave-one-out set)   Tests   1–  6
    B — Component 1: BanisterEncoder                           Tests   7– 13
    C — Component 2: GraphEncoder                              Tests  14– 24
    D — Component 3: CrossAttentionScorer                      Tests  25– 33
    E — Component 4: MCDropoutWrapper                          Tests  34– 43
    F — Component 5: WearableData / WearableSimulator          Tests  44– 47
    G — Component 6: MultiheadCrossAttentionScorer             Tests  48– 52
    H — MultiheadMultitaskScorer (no configuration uses it)    Tests  53– 57
    I — Component 8: AnomalyDetector                           Tests  58– 62
    J — Safety: InputValidator                                 Tests  63– 72
    K — Safety: ContraindicationEngine                         Tests  73– 84
    L — PerformancePredictor                                   Tests  85– 93
    M — TFNRecommender integration                             Tests  94–105
    N — Scorer inputs and training                             Tests 106–112
    O — Wearable in training, ContraindicationEngine wired     Tests 113–116

Usage:
    python -m pytest tests/tfn/test_tfn.py
"""

from __future__ import annotations

import os
import io
import shutil
import contextlib
from datetime import date

import numpy as np
import pytest

# Data gen
from src.data_gen.performance_log import PerformanceLog, MARATHON_PHASE_SCHEDULE
from src.data_gen.wearable_data import (
    WearableData, RecoveryMetrics, CumulativeLoadMetrics,
    WearableSimulator,
)

# TFN components
from src.models.tfn.banister_encoder import (
    BanisterEncoder, BanisterState, _compute_trimp,
    TAU_FITNESS, TAU_FATIGUE,
)
from src.models.tfn.graph_encoder import (
    GraphEncoder, GRAPH_OUT_DIM, GRAPH_IN_DIM, GRAPH_HIDDEN,
    NUM_HEADS, K_NEIGHBORS,
    _extract_node_features, _build_feature_matrix,
)
from src.simulation.training_split import build_training_split   # the graph pool
from tests.tfn import graph_fixture as gf
from src.models.tfn.cross_attention_scorer import (
    CrossAttentionScorer, _plan_features,
    RUNNER_CONTEXT_DIM, PLAN_DIM, ATTN_DIM, HIDDEN_DIM,
    PHASE_VOCAB, ACTIVITY_VOCAB,
)
from src.models.tfn.uncertainty import (
    MCDropoutWrapper, UncertaintyResult,
    N_PASSES, DROPOUT_RATE, UNCERTAINTY_THRESHOLD,
)
from src.models.tfn.multihead_scorer import (
    MultiheadCrossAttentionScorer, MultiheadMultitaskScorer,
    N_HEADS, HEAD_DIM,
)
from src.models.tfn.multitask_scorer import MultitaskCrossAttentionScorer
from src.models.tfn.performance_predictor import (
    PerformancePredictor, PerformancePrediction,
    InjuryRiskTrajectory, OvertrainingRisk,
    INJURY_FORECAST_WEEKS, DIST_HALF_MI, DIST_MARATHON_MI,
    RIEGEL_EXPONENT, _riegel_prediction,
)

# Safety layer
from src.models.tfn.anomaly_detector import AnomalyDetector, AnomalyResult
from src.models.tfn.input_validator import InputValidator
from src.models.tfn.contraindication_engine import (
    ContraindicationEngine, DailyCheckin,
    build_simulation_checkin, RULE_INPUT_FIELDS,
)

# TFN recommender
from src.models.tfn.tfn_recommender import (
    TFNConfig, TFNRecommender,
    ALL_CONFIGS, ALL_LABELS, COMPONENT_CODES,
    profile_features_by_runner, PROFILE_CODE_COLUMNS, PROFILE_FEATURE_DIM,
)
from src.models.tfn.graph_encoder import PROFILE_TYPE_VOCAB, EXPERIENCE_VOCAB
from src.data_gen import parity_features as parity_mod   # `pf` is a module global below

# ===========================================================================
# Module constants and helpers
# ===========================================================================

TEST_DIR        = os.path.join("data", "tfn_test")
TEST_MODEL_DIR  = os.path.join(TEST_DIR, "model")
TEST_AUDIT_DIR  = os.path.join(TEST_DIR, "audit")
# Tests 98-105 and 109 train on XGBoost training logs generated for the test
# cohort (tests/conftest.py xgb_training_log_dir), not data/xgb/.


def ok(n, msg):
    print(f"Test {n:03d} — {msg}  ✓")


def _make_log(profile, week=1, day=1, activity="easy_run", dist=4.0,
              rpe_p=5, rpe_a=5, adherence=0.85, status="full"):
    phase = MARATHON_PHASE_SCHEDULE.get(week, "base")
    return PerformanceLog(
        runner_id=profile.runner_id,
        week_number=week, day_number=day, training_phase=phase,
        prescribed_activity_type=activity,
        prescribed_distance_mi=dist, prescribed_duration_min=dist * 10,
        prescribed_rpe_target=rpe_p, prescribed_weekly_volume_mi=dist * 6,
        # A hand-built log whose plan was executed uncorrected, so the plan proposed is the same
        proposed_activity_type=activity, proposed_distance_mi=dist, proposed_duration_min=dist * 10,
        proposed_rpe_target=rpe_p, proposed_weekly_volume_mi=dist * 6,
        weekly_volume_at_entry_mi=0.0,
        actual_distance_mi=dist * adherence,
        actual_duration_min=dist * 10 * adherence,
        actual_rpe_reported=rpe_a,
        adherence_status=status, adherence_score=adherence,
        progressive_overload_compliant=True,
        periodization_compliant=True,
        ten_percent_rule_compliant=True,
    )


def _make_wearable(profile, readiness=0.80, hrv=60.0, acwr=1.0):
    return WearableData(
        runner_id=profile.runner_id, record_date=date.today(),
        source_device="oura_ring",
        recovery=RecoveryMetrics(readiness_score=readiness, hrv_rmssd_ms=hrv),
        cumulative_load=CumulativeLoadMetrics(acwr=acwr),
    )


def _checkin(**kwargs) -> DailyCheckin:
    return DailyCheckin(
        runner_id="20-F-PA-01", checkin_date="2009-01-01",
        chest_pain_reported      =kwargs.get("chest_pain_reported"),
        palpitations_reported    =kwargs.get("palpitations_reported"),
        syncope_reported         =kwargs.get("syncope_reported"),
        unusual_breathlessness   =kwargs.get("unusual_breathlessness"),
        fever_reported           =kwargs.get("fever_reported"),
        vomiting_reported        =kwargs.get("vomiting_reported"),
        diarrhea_reported        =kwargs.get("diarrhea_reported"),
        systemic_illness         =kwargs.get("systemic_illness"),
        unable_to_bear_weight    =kwargs.get("unable_to_bear_weight"),
        joint_locking_reported   =kwargs.get("joint_locking_reported"),
        significant_swelling     =kwargs.get("significant_swelling"),
        acute_sharp_pain         =kwargs.get("acute_sharp_pain"),
        recent_procedure         =kwargs.get("recent_procedure"),
        new_medication           =kwargs.get("new_medication"),
        pregnancy_declared       =kwargs.get("pregnancy_declared"),
        medical_clearance_pending=kwargs.get("medical_clearance_pending"),
        acwr_value               =kwargs.get("acwr_value"),
        consecutive_poor_recovery=kwargs.get("consecutive_poor_recovery"),
        banister_readiness       =kwargs.get("banister_readiness"),
        not_applicable           =kwargs.get("not_applicable", ()),
    )


# Every rule input at a healthy value: the symptoms False, ACWR 1.0, no poor recovery
_HEALTHY = {**{f: False for f in RULE_INPUT_FIELDS}, "acwr_value": 1.0, "consecutive_poor_recovery": 0}


def _valid_profile(**kwargs):
    d = {
        "runner_id": "20-F-PA-01", "age": 28, "gender": "F",
        "profile_type": "PA", "height_in": 65, "weight_lbs": 135.0,
        "bmi": 22.5, "resting_hr_bpm": 54, "vo2_proxy": 52.0,
        "training_age_years": 5.0, "weekly_mileage_baseline_mi": 35.0,
        "long_run_baseline_mi": 12.0, "prior_5k_time_min": 22.0,
        "prior_half_marathon_time": 105.0, "goal_marathon_time": 230.0,
        "sleep_hours_avg": 7.5, "sleep_quality_1to5": 4,
        "stress_level_1to5": 2, "hydration_oz_per_day": 80,
        "biomech_strength_1to5": 4, "flexibility_1to5": 3,
        "joint_mobility_1to5": 4,
        "preferences": {
            "experience_level": "intermediate",
            "preferred_max_rpe": 8,
            "available_days_per_week": 5,
            "excluded_activity_types": [],
        },
    }
    d.update(kwargs)
    return d


# Candidate plans used across sections
easy_plan = {
    "week_number": 1, "day_number": 1, "training_phase": "base",
    "prescribed_activity_type": "easy_run",
    "prescribed_distance_mi": 3.0, "prescribed_duration_min": 30.0,
    "prescribed_rpe_target": 5, "prescribed_weekly_volume_mi": 18.0,
    "weekly_volume_at_entry_mi": 3.0,
}
interval_plan = {
    "week_number": 5, "day_number": 3, "training_phase": "build",
    "prescribed_activity_type": "interval",
    "prescribed_distance_mi": 6.0, "prescribed_duration_min": 55.0,
    "prescribed_rpe_target": 8, "prescribed_weekly_volume_mi": 30.0,
    "weekly_volume_at_entry_mi": 12.0,
}
rest_plan = {
    "week_number": 1, "day_number": 7, "training_phase": "base",
    "prescribed_activity_type": "rest",
    "prescribed_distance_mi": 0.0, "prescribed_duration_min": 0.0,
    "prescribed_rpe_target": 1, "prescribed_weekly_volume_mi": 18.0,
    "weekly_volume_at_entry_mi": 0.0,
}
candidates = [easy_plan, interval_plan, rest_plan]

# Synthetic scorer training arrays
rng     = np.random.default_rng(42)
n       = 80
R_train = rng.random((n, RUNNER_CONTEXT_DIM)).astype(np.float32)
P_train = rng.random((n, PLAN_DIM)).astype(np.float32)
y_train = rng.random(n).astype(np.float32)
rc      = rng.random(RUNNER_CONTEXT_DIM).astype(np.float32)
pf      = rng.random(PLAN_DIM).astype(np.float32)
rc2     = rng.random(RUNNER_CONTEXT_DIM).astype(np.float32)

# ===========================================================================
# Shared fixtures
# ===========================================================================

@pytest.fixture(scope="module", autouse=True)
def test_dir():
    yield
    shutil.rmtree(TEST_DIR, ignore_errors=True)


@pytest.fixture(scope="module")
def profiles(test_cohort):
    # The declared test cohort (tests/conftest.py), not an on-disk file.
    return test_cohort


@pytest.fixture(scope="module")
def pa_profile(profiles):
    return next(p for p in profiles if p.profile_type == "PA")


@pytest.fixture(scope="module")
def sd_profile(profiles):
    return next(p for p in profiles if p.profile_type == "SD")


@pytest.fixture(scope="module")
def hs_profile(profiles):
    return next(p for p in profiles if p.profile_type == "HS")


@pytest.fixture(scope="module")
def history_4w(pa_profile):
    """4-week training history for reuse."""
    return [_make_log(pa_profile, week=w, day=d, dist=4.0, rpe_a=6)
            for w in range(1, 5) for d in range(1, 6)]


@pytest.fixture(scope="module")
def w_high(pa_profile):
    return _make_wearable(pa_profile, readiness=0.95)


@pytest.fixture(scope="module")
def w_low(pa_profile):
    return _make_wearable(pa_profile, readiness=0.20)


# Section B
@pytest.fixture(scope="module")
def encoder():
    return BanisterEncoder()


@pytest.fixture(scope="module")
def empty_state(encoder):
    """Test 7 setup: state from an empty history, reused by Test 10."""
    return encoder.compute_state([])


# Section C
@pytest.fixture(scope="module")
def feature_matrix(profiles):
    """Test 15 setup: (X, runner_index), reused by Tests 16, 17 and 19."""
    return _build_feature_matrix(profiles)


@pytest.fixture(scope="module")
def graph_encoder(trained_recommender):
    """Tests 17-20 and 22-24: the graph block trained_recommender trained end to end (Test 21 checks the fit
    lifecycle itself)."""
    return trained_recommender.graph_encoder


# Section D
@pytest.fixture(scope="module")
def scorer():
    """Test 26 setup: CrossAttentionScorer trained on the synthetic arrays."""
    scorer = CrossAttentionScorer(random_seed=42)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        scorer.train(R_train, P_train, y_train)
    return scorer


@pytest.fixture(scope="module")
def scorer_score(scorer):
    """Test 27 setup: score s, reused by Tests 31 and 32."""
    return scorer.score(rc, pf)


# Section E
@pytest.fixture(scope="module")
def uq(scorer):
    return MCDropoutWrapper(scorer, n_passes=N_PASSES, dropout_rate=DROPOUT_RATE, random_seed=42)


@pytest.fixture(scope="module")
def uq_result(uq):
    """Test 38 setup: UncertaintyResult, reused by Tests 39–41 and 43."""
    return uq.predict_with_uncertainty(rc, pf)


# Section F
@pytest.fixture(scope="module")
def wearable(pa_profile):
    """Test 44 setup: simulated WearableData, reused by Tests 45–47."""
    return WearableSimulator.generate(pa_profile, week_number=3, day_number=2)


# Section G
@pytest.fixture(scope="module")
def mh():
    return MultiheadCrossAttentionScorer(random_seed=42)


@pytest.fixture(scope="module")
def mh_trained(mh):
    """Test 51 setup: trains the Test 49 scorer; returns (mh, training log)."""
    mh_buf = io.StringIO()
    with contextlib.redirect_stdout(mh_buf):
        mh.train(R_train, P_train, y_train)
    return mh, mh_buf


# Section H
@pytest.fixture(scope="module")
def mt():
    return MultiheadMultitaskScorer(random_seed=42)


@pytest.fixture(scope="module")
def mt_trained(mt):
    """Test 55 setup: trains the Test 53 scorer; returns (mt, training log)."""
    mt_buf = io.StringIO()
    with contextlib.redirect_stdout(mt_buf):
        mt.train(R_train, P_train, y_train)
    return mt, mt_buf


# Section I
@pytest.fixture(scope="module")
def detector():
    return AnomalyDetector()


@pytest.fixture(scope="module")
def normal_logs(pa_profile):
    return [_make_log(pa_profile, week=w, day=d)
            for w in range(1, 5) for d in range(1, 6)]


@pytest.fixture(scope="module")
def crit():
    return AnomalyResult(anomaly_detected=True, anomaly_type="X", severity="critical")


@pytest.fixture(scope="module")
def warn():
    return AnomalyResult(anomaly_detected=True, anomaly_type="X", severity="warning")


# Section J
@pytest.fixture(scope="module")
def validator():
    return InputValidator()


# Section K
@pytest.fixture(scope="module")
def engine():
    os.makedirs(TEST_AUDIT_DIR, exist_ok=True)
    return ContraindicationEngine(audit_log_dir=TEST_AUDIT_DIR)


# Section L
@pytest.fixture(scope="module")
def predictor():
    return PerformancePredictor()


@pytest.fixture(scope="module")
def bencoder():
    return BanisterEncoder()


@pytest.fixture(scope="module")
def pa_logs(pa_profile):
    return [_make_log(pa_profile, week=w, day=d) for w in range(1,13) for d in range(1,8)]


@pytest.fixture(scope="module")
def pa_banister(bencoder, pa_logs):
    return bencoder.compute_state(pa_logs)


@pytest.fixture(scope="module")
def pa_wearables(pa_profile):
    return [WearableSimulator.generate(pa_profile, week_number=wk, day_number=1) for wk in range(1,13)]


@pytest.fixture(scope="module")
def pred(predictor, pa_profile, pa_logs, pa_banister, pa_wearables):
    """Test 85 setup: PA prediction, reused by Tests 86–87 and 89–91."""
    return predictor.predict(pa_profile, pa_logs, current_week=12,
                             banister_state=pa_banister, wearable_history=pa_wearables)


# Section M
@pytest.fixture(scope="module")
def recommender():
    """Test 96 onward: the TFN recommender that trained_recommender trains."""
    return TFNRecommender(config=TFNConfig.tfn(), random_seed=42)


@pytest.fixture(scope="module")
def bgc():
    """Banister, graph and single-head scorer only."""
    config = TFNConfig(use_uncertainty=False, use_wearable=False,
                       use_multihead=False, use_safety=False)
    return TFNRecommender(config=config, random_seed=42)


@pytest.fixture(scope="module")
def trained_recommender(recommender, profiles, xgb_training_log_dir):
    """Test 98 setup: train the TFN recommender on the XGBoost training logs."""
    log_dir = xgb_training_log_dir
    # The graph block needs its pool, the runners whose logs these are
    recommender.train(profiles, log_dir=log_dir, graph_pool=build_training_split(profiles)[0])
    # train registers the pool only; the other runners are attached after
    # training, as every TFN driver attaches its scored runners
    from src.simulation import run_stores
    run_stores.attach_scored(recommender, profiles)
    return recommender


# ===========================================================================
# Section A — TFNConfig
# ===========================================================================

def test_001_tfn_config_labels():
    expected_labels = [
        ("tfn",                "TFN"),
        ("tfn_no_banister",    "TFN-noB"),
        ("tfn_no_graph",       "TFN-noG"),
        ("tfn_no_uncertainty", "TFN-noUq"),
        ("tfn_no_multihead",   "TFN-noMh"),
        ("tfn_no_safety",      "TFN-noS"),
        ("tfn_no_attention",   "TFN-noA"),
        ("tfn_b",              "TFN-B"),
    ]
    for method, label in expected_labels:
        got = getattr(TFNConfig, method)().label
        assert got == label, f"{method}: expected '{label}', got '{got}'"
    assert not hasattr(TFNConfig, "tfn_no_wearable")
    ok(1, "All 8 TFNConfig labels correct; TFN-noW struck")


def test_002_tfn_b_flags():
    cfg_b = TFNConfig.tfn_b()
    assert cfg_b.use_banister is True
    for flag in ("use_graph","use_scorer","use_attention","use_uncertainty",
                 "use_wearable","use_multihead","use_safety"):
        assert getattr(cfg_b, flag) is False
    ok(2, "TFN-B flags: only use_banister=True")


def test_003_tfn_flags_all_true():
    cfg_tfn = TFNConfig.tfn()
    for flag in ("use_banister","use_graph","use_scorer","use_attention","use_uncertainty",
                 "use_wearable","use_multihead","use_safety"):
        assert getattr(cfg_tfn, flag) is True
    ok(3, "TFN flags: all True")


def test_004_leave_one_out_flags():
    full = TFNConfig.tfn()
    for method, flag in [
        ("tfn_no_banister",    "use_banister"),
        ("tfn_no_graph",       "use_graph"),
        ("tfn_no_uncertainty", "use_uncertainty"),
        ("tfn_no_multihead",   "use_multihead"),
        ("tfn_no_safety",      "use_safety"),
        ("tfn_no_attention",   "use_attention"),
    ]:
        cfg = getattr(TFNConfig, method)()
        differ = [f for f, _ in COMPONENT_CODES
                  if getattr(cfg, f) != getattr(full, f)]
        assert differ == [flag], f"{method}: differs from tfn() in {differ}"
        assert getattr(cfg, flag) is False
    ok(4, "Each leave-one-out config differs from TFN in exactly its own flag")


def test_005_all_configs_and_labels():
    assert len(ALL_CONFIGS) == 8
    assert ALL_LABELS == [
        "TFN","TFN-noB","TFN-noG","TFN-noUq","TFN-noMh","TFN-noS","TFN-noA","TFN-B",
    ]
    # W is not in the label scheme; use_wearable stays, inert and in no label
    assert "use_wearable" not in dict(COMPONENT_CODES) and "W" not in dict(COMPONENT_CODES).values()
    # Labels name data/model directories: no two flag combinations may share one
    labels = set()
    for bits in range(2 ** len(COMPONENT_CODES)):
        cfg = TFNConfig(**{f: bool(bits >> i & 1)
                           for i, (f, _) in enumerate(COMPONENT_CODES)})
        labels.add(cfg.label)
    assert len(labels) == 2 ** len(COMPONENT_CODES)
    ok(5, f"ALL_CONFIGS=8, ALL_LABELS sequence correct, labels unique for all {2 ** len(COMPONENT_CODES)} flag combinations")


def test_006_no_retired_flags():
    for cfg in ALL_CONFIGS:
        assert not hasattr(cfg, "use_calibration")
        assert not hasattr(cfg, "use_explainability")
    ok(6, "No retired CAL/EX flags on any config")


# ===========================================================================
# Section B — Component 1: BanisterEncoder
# ===========================================================================

def test_007_empty_history_zero_state(empty_state):
    state = empty_state
    assert state.fitness == 0.0 and state.fatigue == 0.0 and state.readiness == 0.0
    ok(7, "Empty history → zero BanisterState")


def test_008_trimp_rest_vs_active(pa_profile):
    assert _compute_trimp(_make_log(pa_profile, activity="rest", dist=0.0)) == 0.0
    assert _compute_trimp(_make_log(pa_profile, dist=4.0, rpe_a=6)) > 0.0
    ok(8, "TRIMP=0 for rest, TRIMP>0 for active")


def test_009_fatigue_decays_faster():
    assert TAU_FATIGUE < TAU_FITNESS
    ok(9, f"τ_fatigue({TAU_FATIGUE}) < τ_fitness({TAU_FITNESS}): fatigue decays faster")


def test_010_state_to_array(empty_state):
    state = empty_state
    arr = state.to_array()
    assert arr.shape == (3,) and arr.dtype == np.float32
    ok(10, f"to_array() shape={arr.shape} dtype={arr.dtype}")


def test_011_fitness_non_decreasing(encoder, history_4w):
    rolling = encoder.compute_rolling_states(history_4w)
    fitness_vals = [s.fitness for s in rolling]
    assert all(fitness_vals[i] >= fitness_vals[i-1] - 1e-6 for i in range(1, len(fitness_vals)))
    ok(11, f"Fitness non-decreasing over 4 weeks (end={fitness_vals[-1]:.4f})")


def test_012_encoder_reads_no_device_record(encoder, history_4w, w_high, w_low):
    # The encoder reads the log only, and a caller that passes a device record fails instead of being silently
    # ignored.
    import inspect
    assert "wearable" not in inspect.signature(encoder.compute_state).parameters
    assert "wearable" not in inspect.signature(encoder.compute_weekly_states).parameters
    for w in (w_high, w_low):
        with pytest.raises(TypeError):
            encoder.compute_state(history_4w, wearable=w)
    from src.models.tfn.banister_encoder import K_FITNESS, K_FATIGUE
    s = encoder.compute_state(history_4w)
    assert abs(s.readiness - (K_FITNESS * s.fitness - K_FATIGUE * s.fatigue)) < 1e-4
    ok(12, "The Banister encoder takes no device record: readiness is k_f*fitness - k_g*fatigue from the log")


def test_013_is_overreaching():
    neg = BanisterState(fitness=1.0, fatigue=3.0, readiness=-2.0)
    pos = BanisterState(fitness=3.0, fatigue=1.0, readiness=2.0)
    assert neg.is_overreaching is True and pos.is_overreaching is False
    ok(13, "is_overreaching=True when readiness<0")


# ===========================================================================
# Section C — Component 2: GraphEncoder
# ===========================================================================

def test_014_node_feature_shape(pa_profile):
    # Node feature extraction
    feat = _extract_node_features(pa_profile)
    assert feat.shape == (GRAPH_IN_DIM,) and feat.dtype == np.float32
    ok(14, f"Node feature shape=({GRAPH_IN_DIM},) dtype=float32")


def test_015_feature_matrix_normalized(profiles, feature_matrix):
    # Feature matrix shape and normalization
    X, runner_index = feature_matrix
    assert X.shape == (len(profiles), GRAPH_IN_DIM)
    assert np.all(X >= 0.0) and np.all(X <= 1.0)
    ok(15, f"Feature matrix shape={X.shape}, min-max normalized to [0,1]")


def test_016_runner_index_complete(profiles, feature_matrix):
    # Runner index completeness
    X, runner_index = feature_matrix
    assert len(runner_index) == len(profiles)
    assert all(isinstance(v, int) for v in runner_index.values())
    ok(16, f"Runner index maps all {len(runner_index)} IDs to unique ints")


# Tests 17-21 each check the graph block's counterpart of the graph layer's properties.
def test_017_neighbor_kernel_shares_normalized(graph_encoder, profiles):
    # Each runner's K_NEIGHBORS kernel shares sum to 1 (the adjacency's row normalization)
    for p in profiles[:200]:
        shares = [s for _, s in graph_encoder.neighborhood(p.runner_id)]
        assert len(shares) == K_NEIGHBORS and abs(sum(shares) - 1.0) < 1e-9
    ok(17, f"Each runner's {K_NEIGHBORS} kernel shares sum to 1.0")


def test_018_neighbors_are_pool_runners_never_self(graph_encoder, profiles):
    # Exactly k distinct pool neighbors, never the runner itself (no self-loop)
    pool = set(graph_encoder.pool_ids)
    for p in profiles[:200]:
        nb = [r for r, _ in graph_encoder.neighborhood(p.runner_id)]
        assert len(set(nb)) == K_NEIGHBORS and set(nb) <= pool and p.runner_id not in nb
    ok(18, f"Each runner has {K_NEIGHBORS} distinct pool neighbors and no self-loop")


def test_019_layer_output_shape(graph_encoder, profiles):
    # The layer's head concatenation and output shapes
    ids = [p.runner_id for p in profiles[:10]]
    g, cache = graph_encoder._forward(ids)
    assert g.shape == (10, GRAPH_OUT_DIM) and cache["O"].shape == (10, NUM_HEADS * GRAPH_HIDDEN)
    ok(19, f"Layer heads concatenated to {NUM_HEADS * GRAPH_HIDDEN}, output {GRAPH_OUT_DIM}")


def test_020_output_tanh_bounded(graph_encoder, profiles):
    # tanh output
    emb = np.stack([graph_encoder.encode(p.runner_id) for p in profiles[:50]])
    assert np.all(np.abs(emb) <= 1.0) and np.any(emb < 0.0)
    ok(20, "Graph output in [-1, 1] (tanh), with negative values")


def test_021_graph_encoder_fit_lifecycle(profiles):
    # GraphEncoder lifecycle: fit builds the graph; only the scorer trains it
    graph_encoder = GraphEncoder(random_seed=42)
    assert graph_encoder.is_fitted is False and graph_encoder.is_trained is False
    with contextlib.redirect_stdout(io.StringIO()):
        graph_encoder.fit(profiles, pool=build_training_split(profiles)[0])
    assert graph_encoder.is_fitted is True and graph_encoder.n_runners == len(profiles)
    assert graph_encoder.is_trained is False
    with pytest.raises(RuntimeError, match="not trained"):
        graph_encoder.encode(profiles[0].runner_id)
    ok(21, f"GraphEncoder fit(): is_fitted=True, n_runners={graph_encoder.n_runners}, untrained until the scorer trains it")


def test_022_graph_encoder_encode(graph_encoder, pa_profile):
    emb = graph_encoder.encode(pa_profile.runner_id)
    assert emb.shape == (GRAPH_OUT_DIM,) and emb.dtype == np.float32
    ok(22, f"encode() shape=({GRAPH_OUT_DIM},) dtype=float32")


def test_023_graph_encoder_encode_all(graph_encoder, profiles):
    all_emb = graph_encoder.encode_all()
    assert len(all_emb) == len(profiles)
    assert all(v.shape == (GRAPH_OUT_DIM,) for v in all_emb.values())
    ok(23, f"encode_all() returns {len(all_emb)} embeddings, all shape ({GRAPH_OUT_DIM},)")


def test_024_pa_sd_embeddings_differ(graph_encoder, pa_profile, sd_profile):
    emb_pa = graph_encoder.encode(pa_profile.runner_id)
    emb_sd = graph_encoder.encode(sd_profile.runner_id)
    assert not np.allclose(emb_pa, emb_sd)
    ok(24, "PA and SD embeddings differ (graph is differentiating profiles)")


# ===========================================================================
# Section D — Component 3: CrossAttentionScorer
# ===========================================================================

def test_025_scorer_raises_before_training():
    scorer = CrossAttentionScorer(random_seed=42)
    try:
        scorer.score(rc, pf)
        assert False
    except RuntimeError:
        pass
    ok(25, "score() raises RuntimeError before training")


def test_026_scorer_trains(scorer):
    assert scorer.is_trained
    ok(26, "train() runs, is_trained=True")


def test_027_score_in_unit_interval(scorer_score):
    s = scorer_score
    assert 0.0 <= s <= 1.0
    ok(27, f"score()={s:.4f} in [0, 1]")


def test_028_contexts_give_different_scores(scorer):
    assert scorer.score(rc, pf) != scorer.score(rc2, pf)
    ok(28, "Different contexts → different scores")


def test_029_plan_features_shape():
    feat = _plan_features(easy_plan)
    assert feat.shape == (PLAN_DIM,) and feat.dtype == np.float32
    ok(29, f"_plan_features shape=({PLAN_DIM},)")


def test_030_select_plan_non_rest(scorer):
    best = scorer.select_plan(rc, candidates)
    assert best in candidates and best.get("prescribed_activity_type") != "rest"
    ok(30, f"select_plan() → non-rest: {best['prescribed_activity_type']}")


def test_031_scorer_save_load(scorer, scorer_score):
    s = scorer_score
    os.makedirs(TEST_MODEL_DIR, exist_ok=True)
    save_path = os.path.join(TEST_MODEL_DIR, "scorer.npz")
    scorer.save(save_path)
    scorer2 = CrossAttentionScorer(random_seed=0)
    scorer2.load(save_path)
    assert abs(scorer2.score(rc, pf) - s) < 1e-5
    ok(31, "Save/load round-trip: score consistent")


def test_032_backward_returns_all_gradients(scorer, scorer_score):
    s = scorer_score
    # Grad shapes match weight shapes — use _batch_forward cache
    scores_b, cache_b = scorer._batch_forward(
        rc.reshape(1, -1), pf.reshape(1, -1)
    )
    grads = scorer._backward(
        scores_b, np.array([s], dtype=np.float32), cache_b,
        rc.reshape(1, -1), pf.reshape(1, -1)
    )
    for name in ("W_Q","b_Q","W_K","b_K","W_V","b_V","W_h","b_h","W_o","b_o"):
        assert name in grads
    ok(32, "Backward pass returns gradients for all 10 weight matrices")


def test_033_plans_give_different_scores(scorer):
    # Different plans produce different scores for same context
    s_easy     = scorer.score(rc, _plan_features(easy_plan))
    s_interval = scorer.score(rc, _plan_features(interval_plan))
    assert s_easy != s_interval
    ok(33, f"Different plans → different scores (easy={s_easy:.4f} interval={s_interval:.4f})")


# ===========================================================================
# Section E — Component 4: MCDropoutWrapper
# ===========================================================================

def test_034_mc_dropout_rejects_untrained_scorer():
    try:
        MCDropoutWrapper(CrossAttentionScorer(random_seed=0))
        assert False
    except RuntimeError:
        pass
    ok(34, "MCDropoutWrapper raises RuntimeError on untrained scorer")


def test_035_mc_dropout_instantiates(uq, scorer):
    assert uq.scorer is scorer and uq.n_passes == N_PASSES
    ok(35, f"MCDropoutWrapper instantiates: n_passes={uq.n_passes} dropout={uq.dropout_rate}")


def test_036_dropout_forward_in_unit_interval(uq):
    single = uq._dropout_forward(rc, pf)
    assert 0.0 <= single <= 1.0
    ok(36, f"_dropout_forward()={single:.4f} in [0, 1]")


def test_037_stochastic_passes_vary(uq):
    passes = np.array([uq._dropout_forward(rc, pf) for _ in range(30)])
    assert passes.std() > 0.0
    ok(37, f"30 stochastic passes produce variance: std={passes.std():.6f}")


def test_038_predict_with_uncertainty_type(uq_result):
    result = uq_result
    assert isinstance(result, UncertaintyResult)
    ok(38, "predict_with_uncertainty returns UncertaintyResult")


def test_039_uq_mean_std_ranges(uq_result):
    result = uq_result
    assert 0.0 <= result.mean_score <= 1.0 and result.std_score >= 0.0
    ok(39, f"UQ mean={result.mean_score:.4f} std={result.std_score:.4f} valid ranges")


def test_040_uq_ci_brackets_mean(uq_result):
    result = uq_result
    assert result.ci_lower <= result.mean_score <= result.ci_upper
    ok(40, f"CI lower={result.ci_lower:.4f} ≤ mean ≤ upper={result.ci_upper:.4f}")


def test_041_is_uncertain_is_bool(uq_result):
    result = uq_result
    assert isinstance(result.is_uncertain, bool)
    ok(41, f"is_uncertain flag is bool: {result.is_uncertain}")


def test_042_contexts_give_different_uq(uq):
    r1 = uq.predict_with_uncertainty(rc, pf)
    r2 = uq.predict_with_uncertainty(rc2, pf)
    assert not (r1.mean_score == r2.mean_score and r1.std_score == r2.std_score)
    ok(42, "Different contexts → differentiated UQ intervals")


def test_043_uq_to_dict_keys(uq_result):
    result = uq_result
    result_dict = result.to_dict()
    expected_keys = {"mean_score","std_score","ci_lower","ci_upper","n_passes","is_uncertain"}
    assert set(result_dict.keys()) == expected_keys
    ok(43, f"to_dict() returns correct keys: {sorted(expected_keys)}")


# ===========================================================================
# Section F — Component 5: WearableData / WearableSimulator
# ===========================================================================

def test_044_wearable_simulator_generate(wearable, pa_profile):
    w = wearable
    assert isinstance(w, WearableData) and w.runner_id == pa_profile.runner_id
    ok(44, "WearableSimulator.generate() returns WearableData with correct runner_id")


def test_045_primary_hrv(wearable):
    w = wearable
    hrv = w.primary_hrv()
    assert hrv is None or isinstance(hrv, float)
    ok(45, f"primary_hrv()={hrv}")


def test_046_primary_readiness(wearable):
    w = wearable
    readiness = w.primary_readiness()
    assert readiness is None or (0.0 <= readiness <= 1.0)
    ok(46, f"primary_readiness()={readiness}")


def test_047_to_banister_inputs(wearable):
    w = wearable
    inputs = w.to_banister_inputs()
    assert isinstance(inputs, dict)
    for key in ("hrv_ms", "readiness_score", "resting_hr_bpm"):
        assert key in inputs, f"Missing key: {key}"
    ok(47, "to_banister_inputs() returns dict with expected keys")


# ===========================================================================
# Section G — Component 6: MultiheadCrossAttentionScorer
# ===========================================================================

def test_048_heads_times_head_dim():
    assert N_HEADS * HEAD_DIM == ATTN_DIM
    ok(48, f"N_HEADS({N_HEADS}) × HEAD_DIM({HEAD_DIM}) = ATTN_DIM({ATTN_DIM})")


def test_049_multihead_inherits_scorer(mh):
    assert isinstance(mh, CrossAttentionScorer)
    ok(49, "MultiheadCrossAttentionScorer inherits CrossAttentionScorer")


def test_050_per_head_weight_shapes(mh):
    for h in range(N_HEADS):
        assert getattr(mh, f"W_Q_{h}").shape == (RUNNER_CONTEXT_DIM, HEAD_DIM)
        assert getattr(mh, f"W_K_{h}").shape == (PLAN_DIM, HEAD_DIM)
        assert getattr(mh, f"W_V_{h}").shape == (PLAN_DIM, HEAD_DIM)
    ok(50, f"All {N_HEADS * 3} per-head weight matrices have correct shapes")


def test_051_multihead_forward(mh_trained):
    mh, mh_buf = mh_trained
    assert mh.is_trained
    mh_score, cache = mh._forward(rc, pf)
    assert 0.0 <= mh_score <= 1.0
    assert "heads" in cache and len(cache["heads"]) == N_HEADS
    ok(51, f"MH forward score={mh_score:.4f} with {N_HEADS}-head cache")


def test_052_multihead_training_label(mh_trained):
    mh, mh_buf = mh_trained
    assert "MultiheadScorer" in mh_buf.getvalue()
    ok(52, "Training log label is 'MultiheadScorer'")


# ===========================================================================
# Section H — MultiheadMultitaskScorer (no configuration uses it)
# ===========================================================================

def test_053_multitask_inherits_multihead(mt):
    assert isinstance(mt, MultiheadCrossAttentionScorer)
    ok(53, "MultiheadMultitaskScorer inherits MultiheadCrossAttentionScorer")


def test_054_secondary_head_shapes(mt):
    assert hasattr(mt, "W_inj") and mt.W_inj.shape == (HIDDEN_DIM, 1)
    assert hasattr(mt, "W_otr") and mt.W_otr.shape == (HIDDEN_DIM, 1)
    ok(54, "Secondary head weights (W_inj, W_otr) correct shapes")


def test_055_multitask_cache_scores(mt_trained):
    mt, mt_buf = mt_trained
    assert mt.is_trained
    _, cache_mt = mt._forward(rc, pf)
    assert "score_inj" in cache_mt and 0.0 <= cache_mt["score_inj"] <= 1.0
    assert "score_otr" in cache_mt and 0.0 <= cache_mt["score_otr"] <= 1.0
    ok(55, f"MHMT cache: score_inj={cache_mt['score_inj']:.4f} score_otr={cache_mt['score_otr']:.4f}")


def test_056_multitask_adherence_score(mt_trained):
    mt, mt_buf = mt_trained
    mt_adh = mt.score(rc, pf)
    assert 0.0 <= mt_adh <= 1.0
    ok(56, f"MHMT adherence score={mt_adh:.4f} in [0, 1]")


def test_057_multitask_training_label(mt_trained):
    mt, mt_buf = mt_trained
    assert "MultiheadMultitaskScorer" in mt_buf.getvalue()
    ok(57, "Training log label is 'MultiheadMultitaskScorer'")


# ===========================================================================
# Section I — Component 8: AnomalyDetector
# ===========================================================================

def test_058_no_anomaly_on_normal_history(detector, normal_logs):
    result_clean = detector.detect(normal_logs, current_week=5)
    assert not result_clean.anomaly_detected
    ok(58, "No anomaly on normal training history")


def test_059_high_acwr_anomaly(detector, pa_profile):
    low_load  = [_make_log(pa_profile, week=w, day=d, dist=2.0)
                 for w in range(1, 4) for d in range(1, 6)]
    high_load = [_make_log(pa_profile, week=w, day=d, dist=9.0)
                 for w in range(4, 6) for d in range(1, 6)]
    result_acwr = detector.detect(low_load + high_load, current_week=6)
    assert result_acwr.anomaly_detected
    assert result_acwr.anomaly_type == "ACWR_DANGER"
    assert result_acwr.severity == "critical" and result_acwr.requires_rest is True
    ok(59, f"High ACWR triggers anomaly: {result_acwr.anomaly_type}")


def test_060_hrv_depression_detected(detector, normal_logs, pa_profile):
    baseline_hrv = [_make_wearable(pa_profile, hrv=65.0) for _ in range(14)]
    result_hrv   = detector.detect(normal_logs, current_week=5,
                                    wearable_history=baseline_hrv + [_make_wearable(pa_profile, hrv=28.0)])
    assert result_hrv.anomaly_detected and result_hrv.anomaly_type == "HRV_DEPRESSION"
    ok(60, f"HRV depression detected: {result_hrv.anomaly_type} severity={result_hrv.severity}")


def test_061_requires_rest_on_critical(crit, warn):
    assert crit.requires_rest is True and warn.requires_rest is False
    ok(61, "requires_rest=True only on critical severity")


def test_062_requires_intervention_on_critical(crit):
    assert crit.requires_intervention is True
    ok(62, "requires_intervention=True on critical severity")


# ===========================================================================
# Section J — InputValidator
# ===========================================================================

def test_063_valid_profile_clears(validator):
    r = validator.validate_profile_dict(_valid_profile())
    assert r.valid and len(r.errors) == 0
    ok(63, "Valid profile dict clears")


def test_064_missing_age_rejects(validator):
    r = validator.validate_profile_dict({k: v for k, v in _valid_profile().items() if k != "age"})
    assert not r.valid and any("age" in e for e in r.errors)
    ok(64, "Missing required field 'age' rejects")


def test_065_age_hard_bound(validator):
    r = validator.validate_profile_dict(_valid_profile(age=120))
    assert not r.valid and any("age" in e for e in r.errors)
    ok(65, "Hard bound: age=120 rejects")


def test_066_sleep_soft_bound_imputes(validator):
    r = validator.validate_profile_dict(_valid_profile(sleep_hours_avg=2.5))
    assert r.valid and "sleep_hours_avg" in r.imputed
    orig, imp = r.imputed["sleep_hours_avg"]
    assert orig == 2.5 and imp == 7.0
    ok(66, f"Soft bound: sleep=2.5h warns and imputes to {imp}")


def test_067_invalid_gender_rejects(validator):
    r = validator.validate_profile_dict(_valid_profile(gender="X"))
    assert not r.valid and any("gender" in e for e in r.errors)
    ok(67, "Invalid gender 'X' rejects")


def test_068_invalid_profile_type_rejects(validator):
    r = validator.validate_profile_dict(_valid_profile(profile_type="ZZ"))
    assert not r.valid and any("profile_type" in e for e in r.errors)
    ok(68, "Invalid profile_type 'ZZ' rejects")


def test_069_uw_bmi_floor_rejects(validator):
    r = validator.validate_profile_dict(_valid_profile(profile_type="UW", bmi=15.0))
    assert not r.valid and any("16.5" in e for e in r.errors)
    ok(69, "UW BMI=15.0 rejects (clinical safety floor)")


def test_070_valid_wearable_passes(validator):
    r = validator.validate_wearable_dict({"hrv_rmssd_ms": 55.0, "spo2_pct": 97.5})
    assert r.valid and len(r.warnings) == 0
    ok(70, "Valid wearable dict passes")


def test_071_wearable_hrv_out_of_bounds(validator):
    r = validator.validate_wearable_dict({"hrv_rmssd_ms": 999.0, "spo2_pct": 97.5})
    assert r.valid and r.sanitized["hrv_rmssd_ms"] is None
    ok(71, "Wearable HRV=999 (out of bounds) → set to None, non-fatal")


def test_072_strict_mode_soft_bound(validator):
    r = validator.validate_profile_dict(_valid_profile(sleep_hours_avg=2.5), strict=True)
    assert not r.valid and any("sleep_hours_avg" in e for e in r.errors)
    ok(72, "Strict mode: soft bound violation becomes hard error")


# ===========================================================================
# Section K — ContraindicationEngine
# ===========================================================================

def test_073_healthy_checkin_clears(engine):
    r = engine.evaluate(_checkin(**_HEALTHY))
    assert r.cleared and not r.triggered and r.rule_id == "none"
    ok(73, "Healthy checkin clears (no rule fires, every rule input present)")


def test_074_chest_pain_referral(engine):
    r = engine.evaluate(_checkin(chest_pain_reported=True))
    assert not r.cleared and r.rule_id == "CARDIAC_01" and r.action == "referral"
    ok(74, "Chest pain → CARDIAC_01 → referral")


def test_075_syncope_referral(engine):
    r = engine.evaluate(_checkin(syncope_reported=True))
    assert r.rule_id == "CARDIAC_02" and r.action == "referral"
    ok(75, "Syncope → CARDIAC_02 → referral")


def test_076_fever_rest(engine):
    r = engine.evaluate(_checkin(fever_reported=True))
    assert not r.cleared and r.rule_id == "ILLNESS_01" and r.action == "rest"
    ok(76, "Fever → ILLNESS_01 → rest (not referral)")


def test_077_unable_to_bear_weight_referral(engine):
    r = engine.evaluate(_checkin(unable_to_bear_weight=True))
    assert r.rule_id == "INJURY_01" and r.action == "referral"
    ok(77, "Unable to bear weight → INJURY_01 → referral")


def test_078_pregnancy_referral(engine):
    r = engine.evaluate(_checkin(pregnancy_declared=True))
    assert r.rule_id == "MEDICAL_02" and r.action == "referral"
    ok(78, "Pregnancy declared → MEDICAL_02 → referral")


def test_079_acwr_160_rest(engine):
    r = engine.evaluate(_checkin(acwr_value=1.60))
    assert not r.cleared and r.rule_id == "OVERREACH_01" and r.action == "rest"
    ok(79, "ACWR=1.60 → OVERREACH_01 → rest")


def test_080_acwr_149_clears(engine):
    r = engine.evaluate(_checkin(**{**_HEALTHY, "acwr_value": 1.49}))
    assert r.cleared
    ok(80, "ACWR=1.49 clears (below 1.50 threshold)")


def test_081_poor_recovery_caution_rest(engine):
    r = engine.evaluate(_checkin(consecutive_poor_recovery=5))
    assert r.rule_id == "OVERREACH_02" and r.action == "caution_rest"
    ok(81, "5 consecutive poor recovery days → OVERREACH_02 → caution_rest")


def test_082_cardiac_priority_over_illness(engine):
    r = engine.evaluate(_checkin(chest_pain_reported=True, fever_reported=True))
    assert r.rule_id == "CARDIAC_01"
    ok(82, "Cardiac takes priority over illness when both present")


def test_083_audit_log_loadable(engine):
    # Reads the audit records written by Tests 73–82 through the shared engine.
    logs = engine.load_audit_log("20-F-PA-01")
    assert len(logs) > 0 and all(l.runner_id == "20-F-PA-01" for l in logs)
    ok(83, f"Audit log written and loadable: {len(logs)} records")


def test_084_simulation_checkin_clears(engine, pa_profile):
    checkin = build_simulation_checkin(pa_profile, week_number=5, day_number=3,
                                       wearable=_make_wearable(pa_profile))
    assert checkin.runner_id == pa_profile.runner_id
    r = engine.evaluate(checkin)
    assert r.cleared
    ok(84, "build_simulation_checkin produces cleared result for healthy runner")


# ===========================================================================
# Section L — PerformancePredictor
# ===========================================================================

def test_085_predict_returns_prediction(pred, pa_profile):
    assert isinstance(pred, PerformancePrediction) and pred.runner_id == pa_profile.runner_id
    ok(85, "predict() returns PerformancePrediction")


def test_086_race_time_range(pred):
    rt = pred.race_time
    assert rt.predicted_minutes is not None and 120.0 <= rt.predicted_minutes <= 480.0
    assert 0.0 <= rt.confidence <= 1.0
    ok(86, f"Race time={rt.predicted_minutes:.1f} min in [120, 480], confidence={rt.confidence:.2f}")


def test_087_predicted_hms_format(pred):
    rt = pred.race_time
    hms = rt.predicted_hms
    assert hms is not None and len(hms.split(":")) == 3
    ok(87, f"predicted_hms='{hms}' valid H:MM:SS format")


def test_088_riegel_formula():
    half = 105.0   # minutes: prior_half_marathon_time_min is optional on a profile
    riegel_expected = half * ((DIST_MARATHON_MI / DIST_HALF_MI) ** RIEGEL_EXPONENT)
    riegel_computed = _riegel_prediction(DIST_HALF_MI, half, DIST_MARATHON_MI)
    assert abs(riegel_computed - riegel_expected) < 0.01
    ok(88, f"Riegel formula correct: {riegel_computed:.1f} min")


def test_089_injury_trajectory(pred):
    inj = pred.injury_trajectory
    assert len(inj.weekly_risks) == INJURY_FORECAST_WEEKS
    assert all(0.0 <= r <= 1.0 for r in inj.weekly_risks)
    ok(89, f"Injury trajectory: {INJURY_FORECAST_WEEKS} weeks, all risks in [0, 1]")


def test_090_overtraining_severity(pred):
    otr = pred.overtraining
    assert otr.severity in ("low","moderate","high","critical")
    assert 0.0 <= otr.risk_score <= 1.0
    ok(90, f"Overtraining severity='{otr.severity}' score={otr.risk_score:.3f}")


def test_091_sd_overtraining_at_least_pa(predictor, bencoder, sd_profile, pred):
    sd_logs    = [_make_log(sd_profile, week=w, day=d, rpe_a=7, adherence=0.50)
                  for w in range(1,13) for d in range(1,8)]
    sd_banister= bencoder.compute_state(sd_logs)
    pred_sd    = predictor.predict(sd_profile, sd_logs, current_week=12, banister_state=sd_banister)
    assert pred_sd.overtraining.risk_score >= pred.overtraining.risk_score
    ok(91, f"SD OTR({pred_sd.overtraining.risk_score:.3f}) ≥ PA OTR({pred.overtraining.risk_score:.3f})")


def test_092_no_wearable_fallback(predictor, pa_profile, pa_logs, pa_banister):
    pred_no_w = predictor.predict(pa_profile, pa_logs, current_week=12, banister_state=pa_banister)
    assert isinstance(pred_no_w, PerformancePrediction)
    ok(92, "No wearable history — graceful fallback (no exception)")


def test_093_no_banister_fallback(predictor, pa_profile, pa_logs):
    pred_no_b = predictor.predict(pa_profile, pa_logs, current_week=12)
    assert isinstance(pred_no_b, PerformancePrediction) and pred_no_b.race_time.predicted_minutes is not None
    ok(93, "No Banister state — graceful fallback (no exception)")


# ===========================================================================
# Section M — TFNRecommender integration
# ===========================================================================

def test_094_recommender_instantiates():
    recommender = TFNRecommender(config=TFNConfig.tfn(), random_seed=42)
    assert recommender.label == "TFN" and recommender.is_trained is False
    ok(94, f"TFNRecommender instantiates: label=TFN, is_trained=False")


def test_095_select_plan_raises_before_training(pa_profile):
    recommender = TFNRecommender(config=TFNConfig.tfn(), random_seed=42)
    with pytest.raises(RuntimeError):
        recommender.select_plan(pa_profile, [easy_plan, interval_plan], [], 1.0)
    ok(95, "select_plan() raises RuntimeError before training")


def test_096_tfn_uses_multihead_scorer(recommender):
    assert type(recommender.scorer) is MultiheadCrossAttentionScorer
    assert not hasattr(recommender.scorer, "W_inj") and not hasattr(recommender.scorer, "W_otr")
    ok(96, "TFN uses MultiheadCrossAttentionScorer: no injury or overtraining head")


def test_097_scorer_class_per_multihead(bgc):
    assert type(bgc.scorer) is CrossAttentionScorer
    rng_state = np.random.get_state()   # keeps the global generator's state
    expected = {
        False: CrossAttentionScorer,
        True:  MultiheadCrossAttentionScorer,
    }
    for mh, cls in expected.items():
        config = TFNConfig(use_multihead=mh)
        scorer = TFNRecommender(config=config, random_seed=42).scorer
        assert type(scorer) is cls, f"Mh={mh}: {type(scorer).__name__}"
    for config in ALL_CONFIGS:
        scorer = TFNRecommender(config=config, random_seed=42).scorer
        assert not isinstance(scorer, (MultitaskCrossAttentionScorer, MultiheadMultitaskScorer)), config.label
    np.random.set_state(rng_state)
    ok(97, "use_multihead selects the scorer class; no configuration builds a multi-task scorer")


def test_098_tfn_trains_end_to_end(trained_recommender):
    recommender = trained_recommender
    assert recommender.is_trained
    ok(98, "TFN trains end-to-end")


def test_099_runner_context_shape(trained_recommender, pa_profile):
    recommender = trained_recommender
    ctx = recommender._build_runner_context(pa_profile, [], (1, 1))   # the read day
    assert ctx.shape == (RUNNER_CONTEXT_DIM,) and ctx.dtype == np.float32
    ok(99, f"_build_runner_context shape=({RUNNER_CONTEXT_DIM},)")


def test_100_runner_context_reads_no_device_record(trained_recommender, pa_profile, history_4w, w_high):
    # No device record reaches the context, in any configuration.
    recommender = trained_recommender
    with pytest.raises(TypeError):
        recommender._build_runner_context(pa_profile, history_4w, (5, 1), wearable=w_high)
    ctx = recommender._build_runner_context(pa_profile, history_4w, (5, 1))
    assert ctx.shape == (RUNNER_CONTEXT_DIM,)
    ok(100, "The runner context takes no device record")


def test_105_tfn_bg_c_runs_cleanly(bgc, profiles, pa_profile, xgb_training_log_dir):
    log_dir = xgb_training_log_dir
    bgc.train(profiles, log_dir=log_dir, graph_pool=build_training_split(profiles)[0])
    from src.simulation import run_stores   # the scored runners attached after training
    run_stores.attach_scored(bgc, profiles)
    # A selection pool is one week (parity_features.pool_read_day), so interval_plan takes easy_plan's
    pool = [easy_plan, {**interval_plan, "week_number": easy_plan["week_number"]}]
    pick = bgc.select_plan(pa_profile, pool, [], 1.0)
    assert bgc.uq_wrapper is None and bgc.contraindication_engine is None and bgc.anomaly_detector is None
    assert pick in pool
    ok(105, f"TFN-BG-C trains and selects {pick['prescribed_activity_type']}: no UQ wrapper, no safety gate")


# ===========================================================================
# Section N — Scorer inputs and training: standardization, the 54-dimensional
# context, one-hot categories, the runner split and training dropout
# ===========================================================================

def test_106_standardization_fitted_on_training_split():
    R = R_train.copy()
    R[:, 5] = 0.25                          # constant in training
    scorer = CrossAttentionScorer(random_seed=7)
    state = scorer._rng.get_state()         # train() draws from the scorer's own generator
    idx = scorer._rng.permutation(n)        # train()'s first draw: the 80/20 split
    scorer._rng.set_state(state)
    with contextlib.redirect_stdout(io.StringIO()):
        scorer.train(R, P_train, y_train)
    tr = idx[:n - int(n * 0.20)]
    sd = R[tr].astype(np.float64).std(axis=0)
    assert scorer.ctx_mean.shape == (RUNNER_CONTEXT_DIM,) and scorer.plan_mean.shape == (PLAN_DIM,)
    assert np.allclose(scorer.ctx_mean, R[tr].mean(axis=0), atol=1e-6)
    assert np.allclose(scorer.plan_scale, 1.0 / P_train[tr].astype(np.float64).std(axis=0), rtol=1e-5)
    assert scorer.ctx_scale[5] == 0.0 and np.allclose(np.delete(scorer.ctx_scale, 5), 1.0 / np.delete(sd, 5), rtol=1e-5)
    s = scorer.score(rc, pf)
    assert s == scorer._forward(*scorer._standardize(rc, pf))[0]
    moved = rc.copy(); moved[5] += 3.0      # a constant dimension has no effect at selection
    assert scorer.score(moved, pf) == s
    ok(106, "Standardization fitted on the training split; constant dimension set to 0; score() applies it")


def test_107_mc_dropout_standardizes(scorer):
    no_drop = MCDropoutWrapper(scorer, n_passes=3, dropout_rate=0.0, random_seed=0)
    assert abs(no_drop.predict_with_uncertainty(rc, pf).mean_score - scorer.score(rc, pf)) < 1e-5
    assert abs(no_drop._dropout_forward(rc, pf) - scorer.score(rc, pf)) < 1e-5
    ok(107, "MC Dropout with rate 0 reproduces score(): it standardizes the inputs as score() does")


def test_108_profile_features_are_the_graph_encoders(profiles):
    pool = profiles[:40]
    g = GraphEncoder(random_seed=42)
    with contextlib.redirect_stdout(io.StringIO()):
        g.fit(profiles, pool=pool)
    feats = profile_features_by_runner(profiles, pool)
    continuous = np.delete(np.arange(GRAPH_IN_DIM), PROFILE_CODE_COLUMNS)
    assert len(feats) == len(profiles)
    for p in profiles:
        f = feats[p.runner_id]
        assert f.shape == (PROFILE_FEATURE_DIM,) and f.dtype == np.float32
        # Against the encoder's normalization; its query features are these, clipped to [0, 1]
        assert np.array_equal(f[:len(continuous)],
                              g._normalize(_extract_node_features(p))[continuous])
        levels = f[len(continuous):]
        assert levels.sum() == 1.0 and levels[list(EXPERIENCE_VOCAB).index(p.preferences.experience_level)] == 1.0
        # profile_type is deliberately absent: it is the generative latent
        # and feeding it to the scorer is leakage.
        assert f.shape[0] == (GRAPH_IN_DIM - len(PROFILE_CODE_COLUMNS)) + len(EXPERIENCE_VOCAB)
    ok(108, f"profile_features_by_runner: the graph encoder's "
            f"{GRAPH_IN_DIM - len(PROFILE_CODE_COLUMNS)} continuous normalized node features, then "
            f"experience one-hot and no profile type, for {len(profiles)} runners")


def test_109_runner_context_blocks(trained_recommender, pa_profile, history_4w):
    recommender = trained_recommender
    ctx   = recommender._build_runner_context(pa_profile, history_4w, (5, 1))
    # The Banister block is read at the context's read day, (5, 1).
    state = recommender.banister_encoder.compute_state(history_4w, as_of_day=parity_mod.day_index(5, 1))
    g     = recommender.graph_encoder
    continuous = np.delete(np.arange(GRAPH_IN_DIM), PROFILE_CODE_COLUMNS)
    assert np.array_equal(ctx[:3], np.array([state.fitness, state.fatigue, state.readiness], dtype=np.float32))
    assert np.array_equal(ctx[3:3 + GRAPH_OUT_DIM], g.encode(pa_profile.runner_id))
    assert np.array_equal(ctx[3 + GRAPH_OUT_DIM:3 + GRAPH_OUT_DIM + PROFILE_FEATURE_DIM],
                          recommender._profile_features[pa_profile.runner_id])
    # The parity features close the context, at the read day
    assert np.array_equal(ctx[3 + GRAPH_OUT_DIM + PROFILE_FEATURE_DIM:],
                          parity_mod.parity_vector(history_4w, 5, 1).astype(np.float32))
    assert np.array_equal(
        ctx[3 + GRAPH_OUT_DIM:3 + GRAPH_OUT_DIM + len(continuous)],
        g._normalize(_extract_node_features(pa_profile))[continuous])   # as test 108
    # Derived, not hardcoded.
    assert RUNNER_CONTEXT_DIM == 3 + GRAPH_OUT_DIM + PROFILE_FEATURE_DIM + parity_mod.N_PARITY_FEATURES
    ok(109, f"Runner context = unclipped Banister (3) + graph embedding "
            f"({GRAPH_OUT_DIM}) + profile features ({PROFILE_FEATURE_DIM})")


def test_110_plan_features_one_hot():
    feat = _plan_features(interval_plan)
    assert feat.shape == (PLAN_DIM,) == (19,)
    numeric = ("prescribed_rpe_target", "prescribed_weekly_volume_mi", "week_number")
    assert np.array_equal(feat[:3], np.array([interval_plan[k] for k in numeric], dtype=np.float32))
    phase, activity = feat[3:7], feat[7:]
    assert phase.sum() == 1.0 and phase[PHASE_VOCAB.index("build")] == 1.0
    assert activity.sum() == 1.0 and activity[ACTIVITY_VOCAB.index("interval")] == 1.0
    assert len(ACTIVITY_VOCAB) == 12 and "rest" in ACTIVITY_VOCAB
    assert _plan_features({**interval_plan, "prescribed_activity_type": "unknown"})[7:].sum() == 0.0
    ok(110, "Plan features: 3 numeric, then phase (4) and activity (12) one-hot; an unknown category is all zeros")


def test_111_validation_split_by_runner():
    from src.data_gen.validation_runners import validation_runners
    groups = np.repeat([f"r{i:02d}" for i in range(10)], n // 10)   # 10 runners x 8 rows
    scorer = CrossAttentionScorer(random_seed=7)
    # The shared held-out runners, validation_runners of the runners, int(10 x 0.20) of them
    held_out = sorted(validation_runners(groups))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        scorer.train(R_train, P_train, y_train, groups=groups)
    tr = ~np.isin(groups, held_out)
    assert np.allclose(scorer.ctx_mean, R_train[tr].mean(axis=0), atol=1e-6)
    assert np.allclose(scorer.plan_mean, P_train[tr].mean(axis=0), atol=1e-6)
    assert "val=16 (2 of 10 runners)" in buf.getvalue()
    # an explicit held_out is taken as given (the recommenders pass the set their graph pool omits)
    scorer2, buf2 = CrossAttentionScorer(random_seed=7), io.StringIO()
    with contextlib.redirect_stdout(buf2):
        scorer2.train(R_train, P_train, y_train, groups=groups, held_out={"r03"})
    assert np.allclose(scorer2.ctx_mean, R_train[groups != "r03"].mean(axis=0), atol=1e-6)
    assert "val=8 (1 of 10 runners)" in buf2.getvalue()
    with pytest.raises(ValueError):
        CrossAttentionScorer(random_seed=7).train(R_train, P_train, y_train, held_out={"r03"})
    ok(111, "With groups, every row of the shared held-out runners is held out, and the standardization is fitted on the rest")


@pytest.mark.parametrize("cls", [CrossAttentionScorer, MultiheadCrossAttentionScorer])
def test_112_training_dropout(cls):
    scorer = cls(random_seed=3)
    with contextlib.redirect_stdout(io.StringIO()):
        scorer.train(R_train, P_train, y_train)
    R, P = scorer._standardize(R_train, P_train)
    plain, c0 = scorer._batch_forward(R, P)
    assert c0["H_grad_scale"] == 1.0 and np.isclose(plain[0], scorer._forward(R[0], P[0])[0], atol=1e-6)
    state = scorer._dropout_rng.bit_generator.state
    dropped, c1 = scorer._batch_forward(R, P, dropout=True)
    active = c0["H"] > 0
    kept   = c1["H"][active] > 0
    assert 0.8 < kept.mean() < 0.97                                   # about 1 - DROPOUT_RATE kept
    assert np.allclose(c1["H"][active][kept], c0["H"][active][kept] / (1.0 - DROPOUT_RATE), rtol=1e-5)
    assert c1["H_grad_scale"] == pytest.approx(1.0 / (1.0 - DROPOUT_RATE))
    # The gradient is the dropped forward's: a central difference under the same mask
    grads = scorer._backward(dropped, y_train, c1, R, P)
    i, j  = np.unravel_index(np.argmax(np.abs(grads["W_h"])), grads["W_h"].shape)
    eps   = 1e-3

    def loss_at(delta):
        scorer._dropout_rng.bit_generator.state = state
        scorer.W_h[i, j] += delta
        s, c = scorer._batch_forward(R, P, dropout=True)
        scorer.W_h[i, j] -= delta
        return scorer._objective(s, y_train, c)

    numeric = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
    assert np.isclose(grads["W_h"][i, j], numeric, rtol=2e-2, atol=1e-5), (grads["W_h"][i, j], numeric)
    ok(112, f"{cls.__name__}: training dropout drops about {DROPOUT_RATE:.0%} of H, rescales the rest, and "
            f"_backward differentiates the dropped forward")


# ===========================================================================
# Section O — The wearable in the training data, and the ContraindicationEngine
# in the safety gate
# ===========================================================================

def _wearable_key(w):
    # Used by test_114 (the training-log generators hand the device record to the SIMULATED RUNNER).
    return (w.cumulative_load.acwr, w.primary_readiness(), w.primary_hrv(),
            w.training_load.trimp_estimate if w.training_load else None)


def test_113_training_builds_no_device_record(profiles, tmp_path, monkeypatch):
    # The context reads no device record. Asserted: train() generates no device record at all, and
    # every training context is built from (profile, history) only.
    import inspect
    from src.data_gen import wearable_data
    from src.data_gen.log_store import LogStore
    runners = profiles[:10]
    store = LogStore(log_dir=str(tmp_path))
    with store.buffered():
        for p in runners:
            for w in (4, 5):
                for d in range(1, 8):
                    store.append(_make_log(p, week=w, day=d))
    assert "wearable_profiles" not in inspect.signature(TFNRecommender.train).parameters

    def no_device(*a, **k):
        raise AssertionError("TFNRecommender.train generated a device record")
    monkeypatch.setattr(wearable_data.WearableSimulator, "generate", no_device)
    rec = TFNRecommender(config=TFNConfig(use_uncertainty=False), random_seed=42)
    seen, build = [], rec._build_runner_context

    def spy(profile, log_history, *a, **k):
        seen.append((a, k))
        return build(profile, log_history, *a, **k)

    monkeypatch.setattr(rec, "_build_runner_context", spy)
    monkeypatch.setattr(rec.scorer, "train", lambda *a, **k: None)
    with contextlib.redirect_stdout(io.StringIO()):
        rec.train(profiles, log_dir=str(tmp_path), graph_pool=runners)
    # Each context is also given a read day, and nothing else. The
    # read day is the row's week's, (week, 1), as at selection.
    assert len(seen) == 10 * 2 * 7 and all(len(a) == 1 and k == {} for a, k in seen)
    assert sorted(a[0] for a, _ in seen) == sorted((w, 1) for _ in runners for w in (4, 5) for d in range(1, 8))
    assert isinstance(rec.contraindication_engine, ContraindicationEngine)
    ok(113, "Training builds no device record; every context is built from (profile, history) only")


def test_114_training_logs_pass_the_wearable(profiles, tmp_path, monkeypatch):
    from src.simulation import tfn_simulation as m
    # The generator calls run_day, not simulate_adherence: the spy
    # is on the call the generator makes.
    calls, simulate = [], m.run_day

    def spy(**kwargs):
        calls.append((kwargs["profile"], kwargs["week_number"], kwargs.get("wearable")))
        return simulate(**kwargs)

    monkeypatch.setattr(m, "run_day", spy)
    monkeypatch.setattr(m, "TRAINING_LOG_DIR", str(tmp_path))
    gen = object.__new__(m.TFNSimulation)
    with contextlib.redirect_stdout(io.StringIO()):
        gen._generate_training_logs(profiles[:2])
    assert len(calls) == 2 * 20 * 7
    assert all(w is not None and _wearable_key(w) ==
               _wearable_key(WearableSimulator.generate(p, week_number=wk, day_number=1))
               for p, wk, w in calls)
    ok(114, "The training-log generator passes each runner-week's wearable record to the simulator")


class _ClearDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, **kwargs):
        self.calls += 1
        return AnomalyResult(anomaly_detected=False)


def _safety_pool():
    return [dict(easy_plan, week_number=10), dict(interval_plan, week_number=10)]


def test_115_contraindication_engine_routes_the_week(pa_profile, monkeypatch):
    rec = TFNRecommender(config=TFNConfig.tfn(), random_seed=42)
    rec._trained, rec.contraindication_engine = True, ContraindicationEngine()
    rec.anomaly_detector, scored = _ClearDetector(), []
    rec._profile_features = {pa_profile.runner_id: np.zeros(PROFILE_FEATURE_DIM, np.float32)}   # the zero block, given explicitly; a missing one raises
    gf.zero_graph(rec.graph_encoder, [pa_profile.runner_id])   # as the unfitted encoder gives
    monkeypatch.setattr(rec.scorer, "score", lambda ctx, plan: scored.append(1) or float(plan[0]))  # by RPE
    high = rec.select_plan(pa_profile, _safety_pool(), [], 1.0, wearable=_make_wearable(pa_profile, acwr=1.60))
    assert high["prescribed_rpe_target"] == 5 and not scored and rec.anomaly_detector.calls == 0
    clear = rec.select_plan(pa_profile, _safety_pool(), [], 1.0, wearable=_make_wearable(pa_profile, acwr=1.20))
    assert clear["prescribed_rpe_target"] == 8 and scored and rec.anomaly_detector.calls == 1
    assert TFNRecommender(config=TFNConfig.tfn_no_safety()).contraindication_engine is None
    ok(115, "A contraindication routes the week to the lowest-RPE candidate before the AnomalyDetector and the scorer")


def test_116_no_physio_contraindication_engine(pa_profile, monkeypatch):
    from src.simulation.tfn_no_physio_simulation import TFNNoPhysioRecommender
    rec = TFNNoPhysioRecommender(random_seed=42)
    rec._trained, rec._contraindication_engine = True, ContraindicationEngine()
    rec._anomaly_detector, scored = _ClearDetector(), []
    rec._profile_features = {pa_profile.runner_id: np.zeros(PROFILE_FEATURE_DIM, np.float32)}   # the zero block, given explicitly; a missing one raises
    gf.zero_graph(rec._graph_encoder, [pa_profile.runner_id])   # as the unfitted encoder gives
    monkeypatch.setattr(rec._scorer, "score", lambda ctx, plan: scored.append(1) or float(plan[0]))  # by RPE
    high = rec.select_plan(pa_profile, _safety_pool(), [], 1.0, wearable=_make_wearable(pa_profile, acwr=1.60))
    assert high["prescribed_rpe_target"] == 5 and not scored and rec._anomaly_detector.calls == 0
    clear = rec.select_plan(pa_profile, _safety_pool(), [], 1.0, wearable=_make_wearable(pa_profile, acwr=1.20))
    assert clear["prescribed_rpe_target"] == 8 and scored and rec._anomaly_detector.calls == 1
    ok(116, "TFN-no-physio's safety gate runs the ContraindicationEngine first, as TFNRecommender's does")


# ===========================================================================
# Executed plan features, a three-week taper, the engine's fail-safe
# ===========================================================================

_UNEXECUTED = {"day_number": 7, "prescribed_distance_mi": 99.0,
               "prescribed_duration_min": 999.0, "weekly_volume_at_entry_mi": 77.0}


def test_117_plan_features_are_executed_ones():
    from src.models.xgb.xgb_recommender import _plan_features as xgb_plan_features
    from src.models.logreg.logreg_recommender import _plan_features as logreg_plan_features
    for features in (_plan_features, xgb_plan_features, logreg_plan_features):
        assert np.array_equal(features(interval_plan), features({**interval_plan, **_UNEXECUTED}))
        assert not np.array_equal(features(interval_plan), features({**interval_plan, "prescribed_rpe_target": 3}))
    # logreg one-hot encodes activity: its width is its imported
    # N_PLAN_FEATURES, asserted as its own test_01 does.
    from src.models.logreg.logreg_recommender import N_PLAN_FEATURES as LOGREG_N_PLAN_FEATURES
    assert PLAN_DIM == 19 and xgb_plan_features(interval_plan).shape == (5,)
    assert logreg_plan_features(interval_plan).shape == (LOGREG_N_PLAN_FEATURES,)
    ok(117, "Day number, distance, duration and entry volume do not enter the TFN's, XGBoost's or logreg's plan features")


def test_118_three_week_taper(pa_profile):
    from src.data_gen.plan_catalog import VOLUME_MULTIPLIERS, build_plan_catalog
    from src.constraints.constraint_layer import PHASE_PERMITTED_ACTIVITIES
    phases = [MARATHON_PHASE_SCHEDULE[w] for w in range(1, 21)]
    assert [phases.count(p) for p in ("base", "build", "peak", "taper")] == [6, 6, 5, 3]
    assert MARATHON_PHASE_SCHEDULE[17] == "peak" and MARATHON_PHASE_SCHEDULE[18] == "taper"
    first_taper = phases.index("taper") + 1
    assert first_taper == 18
    # Weeks 16 and 17 descend from the week-15 peak at the taper's last step (0.15 a week).
    assert VOLUME_MULTIPLIERS[14] - VOLUME_MULTIPLIERS[15] == pytest.approx(0.15)
    assert VOLUME_MULTIPLIERS[15] - VOLUME_MULTIPLIERS[16] == pytest.approx(0.15)
    assert all(VOLUME_MULTIPLIERS[w] < VOLUME_MULTIPLIERS[w - 1] for w in range(first_taper - 1, 20))
    peak_17 = {c["prescribed_activity_type"] for c in build_plan_catalog(17, MARATHON_PHASE_SCHEDULE[17], pa_profile)}
    taper_18 = {c["prescribed_activity_type"] for c in build_plan_catalog(18, MARATHON_PHASE_SCHEDULE[18], pa_profile)}
    assert peak_17 <= PHASE_PERMITTED_ACTIVITIES["peak"] and taper_18 <= PHASE_PERMITTED_ACTIVITIES["taper"]
    assert "speed_workout" in PHASE_PERMITTED_ACTIVITIES["peak"] - PHASE_PERMITTED_ACTIVITIES["taper"]
    ok(118, "Phases 6/6/5/3: weeks 16-17 descend from the week-15 peak by 0.15 a week, the taper's ceilings start at week 18")


def test_119_engine_fail_safe(engine):
    assert "banister_readiness" not in RULE_INPUT_FIELDS
    assert set(RULE_INPUT_FIELDS) <= set(DailyCheckin.__dataclass_fields__)
    r = engine.evaluate(_checkin())
    assert not r.cleared and r.rule_id == "UNKNOWN_INPUT" and r.action == "caution_rest"
    missing = engine.evaluate(_checkin(**{**_HEALTHY, "acwr_value": None}))
    assert not missing.cleared and missing.rule_id == "UNKNOWN_INPUT" and "acwr_value" in missing.message
    exempt = engine.evaluate(_checkin(**{**_HEALTHY, "acwr_value": None, "not_applicable": ("acwr_value",)}))
    assert exempt.cleared
    assert engine.evaluate(_checkin(**{**_HEALTHY, "banister_readiness": None})).cleared
    assert engine.evaluate(_checkin(**{**_HEALTHY, "chest_pain_reported": None, "acwr_value": 1.6})).rule_id == "OVERREACH_01"
    ok(119, "Fail-safe: a missing rule input is caution, not clearance, unless declared not applicable")


def test_120_simulation_checkin_inputs(engine, pa_profile):
    early = _make_wearable(pa_profile, acwr=None)
    for week in (1, 2, 3):
        checkin = build_simulation_checkin(pa_profile, week_number=week, day_number=1, wearable=early)
        assert checkin.not_applicable == ("consecutive_poor_recovery", "acwr_value") and engine.evaluate(checkin).cleared
    late = build_simulation_checkin(pa_profile, week_number=6, day_number=1, wearable=early)
    assert late.not_applicable == ("consecutive_poor_recovery",) and not engine.evaluate(late).cleared
    assert not engine.evaluate(build_simulation_checkin(pa_profile, week_number=6, day_number=1)).cleared
    # The input is not applicable at any device readiness.
    for r in (0.30, 0.29, 0.0):
        c = build_simulation_checkin(pa_profile, 6, 1, wearable=_make_wearable(pa_profile, readiness=r))
        assert c.consecutive_poor_recovery is None and "consecutive_poor_recovery" in c.not_applicable
        assert engine.evaluate(c).cleared
    ok(120, "Simulation check-in: ACWR not applicable in weeks 1-3; poor recovery never applicable; "
            "no wearable, or a late missing ACWR, is caution")


def test_121_no_attention_holds_the_gate_open():
    rng_state = np.random.get_state()   # keeps the global generator's state
    R = np.random.default_rng(0).normal(size=(6, RUNNER_CONTEXT_DIM)).astype(np.float32)
    P = np.random.default_rng(1).normal(size=(6, PLAN_DIM)).astype(np.float32)
    y = np.linspace(0.2, 0.9, 6).astype(np.float32)
    for cls in (CrossAttentionScorer, MultiheadCrossAttentionScorer):
        gated, open_ = cls(random_seed=42), cls(random_seed=42, use_attention=False)
        names = [k for k, v in vars(gated).items() if k.startswith(("W_", "b_")) and isinstance(v, np.ndarray)]
        assert names and all(np.array_equal(getattr(gated, k), getattr(open_, k)) for k in names)
        _, cache = open_._forward(R[0], P[0])
        alphas = [h["alpha_h"] for h in cache["heads"]] if "heads" in cache else [cache["alpha"]]
        assert all(a == 1.0 for a in alphas)
        scores, bcache = open_._batch_forward(R, P)
        heads = bcache.get("heads", [{"alpha_h": bcache.get("alpha")}])
        assert all(np.all(h["alpha_h"] == 1.0) for h in heads)
        grads = open_._backward(scores, y, bcache, R, P)
        keys = [k for k in grads if k.startswith(("W_K", "b_K"))]
        assert keys and all(not np.any(grads[k]) for k in keys)
        assert any(np.any(grads[k]) for k in grads if k.startswith("W_V"))
        _, gcache = gated._forward(R[0], P[0])
        gated_alphas = [h["alpha_h"] for h in gcache["heads"]] if "heads" in gcache else [gcache["alpha"]]
        assert all(0.0 < a < 1.0 for a in gated_alphas)
    for cfg, expect in ((TFNConfig.tfn(), True), (TFNConfig.tfn_no_attention(), False),
                        (TFNConfig(use_multihead=False, use_attention=False), False)):
        assert TFNRecommender(config=cfg, random_seed=42).scorer.use_attention is expect, cfg.label
    np.random.set_state(rng_state)
    ok(121, "TFN-noA: the gate is 1 in every head, the key projection gets no gradient, the weights start as TFN's")


def test_122_no_wearable_leaves_the_gate_its_input(pa_profile):
    from types import SimpleNamespace
    from src.data_gen.plan_catalog import build_plan_catalog
    rng_state = np.random.get_state()
    hist = [_make_log(pa_profile, week=w, day=d, dist=4.0 + d) for w in (1, 2, 3, 4, 5) for d in (1, 3, 5)]
    w = _make_wearable(pa_profile, readiness=0.20, acwr=1.1)
    # W is not in the label scheme. The flag stays,
    # inert: its off-state is built directly and asserted to change nothing, its label included.
    full, no_w = (TFNRecommender(config=c, random_seed=42) for c in (TFNConfig.tfn(), TFNConfig(use_wearable=False)))
    for r in (full, no_w):
        r._profile_features = {pa_profile.runner_id: np.zeros(PROFILE_FEATURE_DIM, np.float32)}   # the zero block, given explicitly; a missing one raises
        gf.zero_graph(r.graph_encoder, [pa_profile.runner_id])   # as the unfitted encoder gives
    assert no_w.config.label == "TFN" and no_w.config.use_wearable is False
    # No configuration reads the device record, so use_wearable switches nothing and the two are equal.
    assert np.array_equal(no_w._build_runner_context(pa_profile, hist, (6, 1)),
                          full._build_runner_context(pa_profile, hist, (6, 1)))
    from src.models.tfn.tfn_recommender import gate_device_record, GATE_DEVICE_BLOCKS
    assert GATE_DEVICE_BLOCKS == ("cumulative_load",)
    g = gate_device_record(w)
    assert g.recovery is None and g.sleep is None and g.training_load is None
    assert g.cumulative_load == w.cumulative_load and gate_device_record(None) is None
    seen = []
    for rec in (full, no_w):
        rec._trained, rec.anomaly_detector = True, AnomalyDetector()
        rec.contraindication_engine = SimpleNamespace(
            evaluate=lambda checkin: seen.append(checkin) or SimpleNamespace(cleared=False))
        pool = [c for c in build_plan_catalog(6, MARATHON_PHASE_SCHEDULE[6], pa_profile)
                if c["prescribed_activity_type"] != "rest"]
        pick = rec.select_plan(pa_profile, pool, log_history=hist, prev_adherence=1.0, wearable=w)
        assert pick is min(pool, key=lambda c: c.get("prescribed_rpe_target", 10))
    assert len(seen) == 2 and all(c.acwr_value == 1.1 and c.consecutive_poor_recovery is None
                                  and "consecutive_poor_recovery" in c.not_applicable for c in seen)
    np.random.set_state(rng_state)
    ok(122, "TFN and use_wearable=False (inert, unlabeled): identical contexts; the gate's check-in has the device ACWR and nothing "
            "from the device's recovery block")