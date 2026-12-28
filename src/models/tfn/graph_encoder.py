"""
graph_encoder.py
----------------
Digital Talaria – Talaria Fusion Network (TFN)
Component 2: the runner-similarity graph block, trained end to end

In the dissertation's words: learned attention-weighted pooling of the five
most similar training runners' per-activity adherence. It is "pooling", not
"graph learning": each runner is joined to K_NEIGHBORS pool runners (a star),
with no pool-to-pool message passing.

    Nodes       The pool: the training runners the configuration's scorer
                trains on, without the held-out runners
                (tfn_recommender.pool_without). It is required: fit() and
                load() refuse None.
    Features    _extract_node_features (GRAPH_IN_DIM), min-max normalized on the pool.
                col_min, col_max and the bandwidth sigma2 (the mean pool
                pairwise squared distance) are stored. A query runner's
                features are normalized with them, then clipped to [0, 1].
    Neighbors  The K_NEIGHBORS nearest pool runners by squared Euclidean
                distance, by stable argsort (ties to the lower pool index).
                The query runner is excluded by runner_id when it is in the
                pool, and there is no self-loop. The edge log-prior is
                -d2 / sigma2. There is no degree cap.
    Responses   R (pool x RESPONSE_DIM = 12), float64, built from exactly the
                rows the scorer trains on for each pool runner: non-rest by
                the logged prescribed activity (tfn_recommender's filter),
                y = adherence_score, a = proposed_plan(log)'s activity
                R_j = [ybar_j] ++ [dtilde_ja for the 11 non-rest
                activities], where dtilde is the empirical-Bayes
                (Efron-Morris) estimate of ybar_ja - ybar_j, with sigma2_w and
                tau2 estimated from the same rows. There is no share column,
                and no other log field is read.
    Leave-one-out  When the query is
                pool runner i, its neighbors' rows come from the table
                empirical_bayes_table(rows, the pool without i) builds, so
                d̄_a, sigma2_w and tau2 never read i's rows, as i is
                already never its own neighbor. Any other query (an
                evaluation or held-out runner) reads the full-pool R,
                unchanged. A leave-one-out table with no cell of two rows
                raises, as the full table does. The clip range is the pool
                runners' leave-one-out g.
    Layer       Computed in float64 and emitted as float32. For each head h
                of NUM_HEADS: A_h (12 x Hd), a_h (2 Hd), V_h (12 x Hd);
                s_ij = LeakyReLU_0.2(a_h[:Hd].(x_i A_h) + a_h[Hd:].(x_j A_h))
                - d2_ij / sigma2; alpha = softmax_j(s); o_h = sum_j alpha_ij
                (R_j V_h). The output is g = tanh(concat_h(o_h) P + b), with
                P (NUM_HEADS Hd x GRAPH_OUT_DIM). Hd is hidden_dim
                (GRAPH_HIDDEN, one of the tuned widths).
    Training    Only through the scorer: CrossAttentionScorer.train(...,
                graph=encoder) makes one Adam step over the scorer's arrays
                and these, early-stopping on the held-out runners.
                encode() refuses an encoder that is not
                trained or loaded, so no path gives g from untrained weights.
    Artifact    save() and load() use GRAPH_FILE, which carries the world and
                C, and each pool runner's leave-one-out neighbor
                rows. load() never refits from profiles.

References:
    Veličković et al. (2018)   — Graph Attention Networks (the attention form)
    Hamilton et al. (2017)     — GraphSAGE (inductive encoding)
    Efron & Morris (1975)      — empirical-Bayes shrinkage
"""

from __future__ import annotations

import math
import os
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.performance_log import PerformanceLog, proposed_plan
from src.data_gen.parity_features import observed   # the plan-makers' view of the logs
from src.models.tfn.cross_attention_scorer import ACTIVITY_VOCAB, GRAPH_CONTEXT_COLUMNS

# ---------------------------------------------------------------------------
# Graph hyperparameters
# ---------------------------------------------------------------------------

# K_NEIGHBORS is CHOSEN, no source: no reference gives k = 5.
K_NEIGHBORS  = 5      # k-NN graph connectivity per node
NUM_HEADS     = 4      # GAT attention heads
GRAPH_IN_DIM  = 24     # Input node feature dimension (physio + preference + prior injury + the baselines' twelve)
GRAPH_HIDDEN  = 32     # Hidden dimension per attention head
GRAPH_OUT_DIM = 32     # Output embedding dimension (post-projection)
LEAKY_RELU_ALPHA = 0.2 # LeakyReLU negative slope (standard GAT value)

# Profile type vocabulary — ordered by general fitness level (ascending)
PROFILE_TYPE_VOCAB = {"SD": 0, "HS": 1, "OW": 2, "UW": 3, "PA": 4, "NM": 5}

# Experience level vocabulary
EXPERIENCE_VOCAB = {"novice": 0, "intermediate": 1, "advanced": 2}

# gender's code, as every baseline encodes it (logreg_recommender.GENDER_VOCAB and _encode: the
# vocabulary index, 0 for a value outside it)
GENDER_VOCAB = ["F", "M"]

# Total activity vocabulary size for exclusion ratio normalization
TOTAL_ACTIVITY_COUNT = 12


# ---------------------------------------------------------------------------
# Node feature extraction
# ---------------------------------------------------------------------------

def _extract_node_features(profile: RunnerProfile) -> np.ndarray:
    """
    Extract the node feature vector (GRAPH_IN_DIM): 6 physiological
    features, 5 preference features from the runner's preference schema, the
    prior-injury flag, and the baselines' twelve.

    Physiological features (0–5):
        vo2_proxy, weekly_mileage_baseline_mi, stress (inverted),
        sleep_quality, bmi, training_age_years

    Preference features (6–10):
        preferred_max_rpe / 10         — intensity ceiling (normalized)
        available_days_per_week / 7    — schedule flexibility (normalized)
        prefers_low_impact (0/1)       — impact preference flag
        n_excluded / 12                — exclusion breadth (normalized)
        experience_level (encoded)     — training maturity

    Prior injury (11):
        prior_injury_12mo (0/1)        — a running injury in the last 12 months

    The baselines' twelve (12-23), encoded as
    every baseline encodes them (logreg_recommender._runner_features):
        age, resting_hr_bpm, sleep_hours_avg, biomech_strength_1to5,
        flexibility_1to5, joint_mobility_1to5, gender (code: F 0, M 1),
        prior 5k, 10k, half-marathon and marathon times (0.0 when None),
        goal_marathon_time_min. With them every learned arm reads a profile
        field if and only if TFN does (tests/test_field_reach.py).

    Args:
        profile: RunnerProfile object with full preference schema.

    Returns:
        float32 ndarray of shape (GRAPH_IN_DIM,) = (24,).
    """
    prefs = profile.preferences

    experience_encoded   = float(EXPERIENCE_VOCAB.get(prefs.experience_level, 0))

    # Preference feature: effective excluded count (including low-impact)
    excluded = set(prefs.excluded_activity_types)
    if prefs.prefers_low_impact:
        excluded |= {"interval", "speed_workout", "incline_repeat"}
    n_excluded = float(len(excluded))

    return np.array([
        # Physiological features (0–5)
        float(profile.vo2_proxy),
        float(profile.weekly_mileage_baseline_mi),
        float(6 - profile.stress_level_1to5),   # invert: lower stress = higher value
        float(profile.sleep_quality_1to5),
        float(profile.bmi),
        float(profile.training_age_years),
        # Preference features (6–10)
        float(prefs.preferred_max_rpe) / 10.0,
        float(prefs.available_days_per_week) / 7.0,
        float(prefs.prefers_low_impact),
        n_excluded / float(TOTAL_ACTIVITY_COUNT),
        experience_encoded,
        # Previous running injury, last 12 months (binary).
        #
        # Appended last so every existing index is unchanged. Added to all
        # five extractors together: these share a runner-representation
        # contract.
        float(profile.prior_injury_12mo),
        # The twelve profile fields every baseline reads, so that TFN reads them too.
        # Encoded as the baselines encode them (logreg_recommender._runner_features, idx 0, 2, 4, 7-9, 11,
        # 17-21); scaled as TFN scales its other columns. Appended last, so every existing index is unchanged.
        # The baselines' wearable override of resting_hr_bpm, sleep_hours_avg and sleep_quality applies only
        # when a wearable is passed, and no arm passes one (every call site reads the profile alone).
        float(profile.age),
        float(profile.resting_hr_bpm),
        float(profile.sleep_hours_avg),
        float(profile.biomech_strength_1to5),
        float(profile.flexibility_1to5),
        float(profile.joint_mobility_1to5),
        float(GENDER_VOCAB.index(profile.gender)) if profile.gender in GENDER_VOCAB else 0.0,
        float(profile.prior_5k_time_min)            if profile.prior_5k_time_min            is not None else 0.0,
        float(profile.prior_10k_time_min)           if profile.prior_10k_time_min           is not None else 0.0,
        float(profile.prior_half_marathon_time_min) if profile.prior_half_marathon_time_min is not None else 0.0,
        float(profile.prior_marathon_time_min)      if profile.prior_marathon_time_min      is not None else 0.0,
        float(profile.goal_marathon_time_min),
    ], dtype=np.float32)


def _build_feature_matrix(
    profiles:  List[RunnerProfile],
    reference: Optional[List[RunnerProfile]] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Build the node feature matrix and runner-to-index mapping.

    Args:
        profiles:  List of RunnerProfile objects.
        reference: The runners whose per-feature minimum and maximum
                   define the normalization. Defaults to profiles.

    Returns:
        X:           float32 ndarray of shape (n_runners, GRAPH_IN_DIM).
                     Min-max normalized with the reference runners'
                     statistics: within [0, 1] for the reference runners,
                     possibly outside it for any other runner.
                     Columns 0–5: physiological; 6–10: preference; 11:
                     prior injury; 12-23, the baselines' twelve.
        runner_index: Dict mapping runner_id → row index in X.
    """
    runner_index = {p.runner_id: i for i, p in enumerate(profiles)}
    raw = np.stack(
        [_extract_node_features(p) for p in profiles], axis=0
    ).astype(np.float32)   # (n, GRAPH_IN_DIM)
    ref = raw if reference is None else np.stack(
        [_extract_node_features(p) for p in reference], axis=0
    ).astype(np.float32)

    # Min-max normalize each feature column with the reference statistics
    col_min = ref.min(axis=0)
    col_max = ref.max(axis=0)
    span    = col_max - col_min
    span[span == 0.0] = 1.0   # avoid divide-by-zero for constant features
    X = (raw - col_min) / span

    return X, runner_index


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Squared Euclidean distances between every row of X and every row of Y.

    ||x_i - y_j||² = ||x_i||² + ||y_j||² - 2 x_i·y_j, clipped at 0.

    Returns:
        float32 ndarray of shape (len(X), len(Y)).
    """
    norms_x = (X ** 2).sum(axis=1, keepdims=True)   # (n, 1)
    norms_y = (Y ** 2).sum(axis=1, keepdims=True)   # (m, 1)
    dist2   = norms_x + norms_y.T - 2 * (X @ Y.T)   # (n, m)
    return np.maximum(dist2, 0.0)                   # clip numerical negatives


def _kernel_bandwidth(dist2: np.ndarray) -> float:
    """Self-tuning bandwidth: σ² = mean of all pairwise squared distances."""
    return float(dist2.mean()) + 1e-8


# ---------------------------------------------------------------------------
# The block's constants
# ---------------------------------------------------------------------------

# The 11 non-rest names of the scorer's ACTIVITY_VOCAB, in its order
RESPONSE_ACTIVITIES: Tuple[str, ...] = tuple(a for a in ACTIVITY_VOCAB if a != "rest")
# R's width: the runner's mean, then one deviation per activity. There are no share columns
RESPONSE_DIM = 1 + len(RESPONSE_ACTIVITIES)
# The runner-context columns g fills, defined beside the context in cross_attention_scorer
GRAPH_COLUMNS: Tuple[int, ...] = tuple(GRAPH_CONTEXT_COLUMNS)
assert len(GRAPH_COLUMNS) == GRAPH_OUT_DIM, "the context's graph columns must be GRAPH_OUT_DIM wide"
# The saved artifact, beside scorer.npz
GRAPH_FILE = "graph.npz"


# ---------------------------------------------------------------------------
# The response table
# ---------------------------------------------------------------------------

def response_rows(logs: Sequence[PerformanceLog]) -> List[Tuple[str, float]]:
    """
    (activity, y) for each row the scorer trains on, in log order.

    The rows are non-rest by the logged prescribed activity, which is
    TFNRecommender.train's filter. The activity is the one proposed
    (proposed_plan), and y is adherence_score. No other field is read.
    A missed session (MISSED_STATUSES) is not a row: the logs are read
    through the view, parity_features.observed.
    """
    rows = []
    for log in observed(logs):   # the plan-makers' view, rows and inputs alike
        if log.prescribed_activity_type == "rest":
            continue
        # The missed-session filter is the view on the entry list, so a missed session is neither a row
        # nor in any row's inputs.
        rows.append((proposed_plan(log)["prescribed_activity_type"], float(log.adherence_score)))
    return rows


def empirical_bayes_table(
    rows_by_runner: Mapping[str, Sequence[Tuple[str, float]]],
    runner_ids:     Sequence[str],
) -> Tuple[np.ndarray, float, float]:
    """
    The response table R (len(runner_ids) x RESPONSE_DIM), sigma2_w and tau2,
    all float64 (Efron-Morris).

    For each runner j:
      - ybar_j is the mean y over its rows;
      - for each activity a with n_ja >= 1, d_ja = ybar_ja - ybar_j.

    Across runners:
      - d̄_a is the mean of d_ja over the runners with n_ja >= 1, and 0 for
        an activity no runner has, which stays a zero column;
      - sigma2_w is the pooled within-(runner, activity) variance of y over
        the cells with n_ja >= 2;
      - tau2 = max(0, mean over cells of (d_ja - d̄_a)^2 - sigma2_w x
        mean(1/n_ja)), over the cells with n_ja >= 1.

    The entry is dtilde_ja = d̄_a + n_ja / (n_ja + sigma2_w / tau2) x
    (d_ja - d̄_a). It is d̄_a when tau2 = 0 or n_ja = 0.

    R_j = [ybar_j] ++ [dtilde_ja for a in RESPONSE_ACTIVITIES]. A row whose
    activity is not one of RESPONSE_ACTIVITIES counts in ybar_j only.

    Raises:
        ValueError: if a runner has no row, or if no cell has two rows (so
            sigma2_w cannot be estimated).

    Computed in two stages, each runner's own cells
    (_runner_cells) and then their pooling (_pooled_table), so that a
    leave-one-out table pools the same cells without one runner's.
    """
    return _pooled_table(*_runner_cells(rows_by_runner, runner_ids))


def _runner_cells(
    rows_by_runner: Mapping[str, Sequence[Tuple[str, float]]],
    runner_ids:     Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Each runner's own statistics, read from its own rows only:
    ybar (m,), and per (runner, activity) the row count n, the cell mean and
    the within-cell sum of squares, ss, which is 0 for a cell of fewer than
    two rows. All float64.

    Raises:
        ValueError: if a runner has no row.
    """
    n_act = len(RESPONSE_ACTIVITIES)
    col = {a: i for i, a in enumerate(RESPONSE_ACTIVITIES)}
    m = len(runner_ids)
    ybar = np.zeros(m, dtype=np.float64)
    n = np.zeros((m, n_act), dtype=np.float64)
    cell = np.zeros((m, n_act), dtype=np.float64)
    ss = np.zeros((m, n_act), dtype=np.float64)
    for j, rid in enumerate(runner_ids):
        rows = list(rows_by_runner.get(rid, ()))
        if not rows:
            raise ValueError(f"pool runner {rid!r} has no training row, so the response table has no row "
                             "for it")
        ybar[j] = np.mean(np.array([y for _, y in rows], dtype=np.float64))
        for a, i in col.items():
            ya = np.array([y for act, y in rows if act == a], dtype=np.float64)
            if ya.size:
                n[j, i] = ya.size
                cell[j, i] = ya.mean()
                if ya.size >= 2:
                    ss[j, i] = float(((ya - cell[j, i]) ** 2).sum())
    return ybar, n, cell, ss


def _pooled_table(
    ybar: np.ndarray,
    n:    np.ndarray,
    cell: np.ndarray,
    ss:   np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    R, sigma2_w and tau2 pooled over the runners whose cells are given, in
    their order (empirical_bayes_table's definitions). The within-cell sums
    are added in runner then activity order, as one pass over the rows adds
    them.

    Raises:
        ValueError: if no cell has two rows (so sigma2_w cannot be estimated).
    """
    m, n_act = n.shape
    ss_within, df_within = 0.0, 0
    for j in range(m):
        for i in range(n_act):
            if n[j, i] >= 2:
                ss_within += float(ss[j, i])
                df_within += int(n[j, i]) - 1
    if df_within == 0:
        raise ValueError("no (runner, activity) cell has two rows, so sigma2_w cannot be estimated")
    sigma2_w = ss_within / df_within
    seen = n >= 1
    d = np.where(seen, cell - ybar[:, None], 0.0)
    dbar = np.zeros(n_act, dtype=np.float64)
    for i in range(n_act):
        if seen[:, i].any():
            dbar[i] = d[seen[:, i], i].mean()
    tau2 = 0.0
    if seen.any():
        tau2 = max(0.0, float(((d - dbar[None, :]) ** 2)[seen].mean() - sigma2_w * (1.0 / n[seen]).mean()))
    dtilde = np.tile(dbar, (m, 1))
    if tau2 > 0.0:
        shrink = np.where(seen, n / (n + sigma2_w / tau2), 0.0)
        dtilde = dbar[None, :] + shrink * (d - dbar[None, :])
    return np.concatenate([ybar[:, None], dtilde], axis=1), float(sigma2_w), float(tau2)


# ---------------------------------------------------------------------------
# The encoder
# ---------------------------------------------------------------------------

@dataclass
class GraphState:
    """
    Runner graph embedding output from the graph encoder.

    Attributes:
        runner_id:  Runner identifier.
        embedding:  float32 ndarray of shape (GRAPH_OUT_DIM,) = (32,).
    """
    runner_id: str
    embedding: np.ndarray

    def to_array(self) -> np.ndarray:
        """Return the embedding as a float32 array of shape (32,)."""
        return self.embedding.astype(np.float32)


class GraphEncoder:
    """
    The trained graph block (see the module docstring).

    Lifecycle:
        encoder = GraphEncoder(random_seed=42)
        encoder.fit(profiles, pool=pool)        # the graph; every runner in profiles is registered
        encoder.fit_responses(rows_by_runner)   # R from the scorer's training rows
        scorer.train(..., graph=encoder)        # trains the block with the scorer; marks it trained
        g = encoder.encode(runner_id)           # (32,), cached

    Or encoder.load(path, profiles, pool=pool, world=...) from a saved model.
    Every einsum here runs without optimization, so one runner's g is the
    same whichever batch it is computed in.
    """

    def __init__(
        self,
        k_neighbors:  int = K_NEIGHBORS,
        n_heads:       int = NUM_HEADS,
        hidden_dim:    int = GRAPH_HIDDEN,
        out_dim:       int = GRAPH_OUT_DIM,
        random_seed:   int = 42,
    ) -> None:
        # the encoder's own generator draws its weights; the global one is never touched
        self._rng = np.random.RandomState(random_seed)
        self.k_neighbors = k_neighbors
        self.n_heads      = n_heads
        self.hidden_dim   = hidden_dim
        self.out_dim      = out_dim
        self._init_weights()

        self._fitted:  bool = False
        self._trained: bool = False
        self._pool_ids: List[str] = []
        self._pool_index: Dict[str, int] = {}
        self._X_pool: Optional[np.ndarray] = None     # float32 (pool, 12), the normalized pool features
        self.col_min: Optional[np.ndarray] = None
        self.col_max: Optional[np.ndarray] = None
        self.sigma2:  Optional[float] = None
        self.R:       Optional[np.ndarray] = None     # float64 (pool, RESPONSE_DIM)
        # pool runner i's neighbor rows from the table without i, float64 (pool, k, RESPONSE_DIM),
        # in the order of i's neighbor list
        self._R_loo:  Optional[np.ndarray] = None
        self.sigma2_w: Optional[float] = None
        self.tau2:     Optional[float] = None
        # The pool runners' g range, set when training ends; saved
        self.clip_lo: Optional[np.ndarray] = None
        self.clip_hi: Optional[np.ndarray] = None
        # The world and C the block was trained in, set by the recommender
        self.world: Optional[Dict[str, object]] = None
        # The registered runners: features (normalized, clipped) and neighbor edges, by runner_id
        self._runner_index: Dict[str, int] = {}
        self._features: List[np.ndarray] = []
        self._edges: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._cache: Dict[str, np.ndarray] = {}

    # -- Weights --------------------------------------------------------------

    def weight_names(self) -> List[str]:
        """Every trained array, in initialization order: A_0..A_3, a_0..a_3, V_0..V_3, P, b."""
        heads = range(self.n_heads)
        return ([f"A_{h}" for h in heads] + [f"a_{h}" for h in heads]
                + [f"V_{h}" for h in heads] + ["P", "b"])

    def _init_weights(self) -> None:
        """
        Xavier-normal, as the earlier GAT drew it: randn in float32 times
        sqrt(2 / (fan_in + fan_out)), from the encoder's own RandomState, in
        the order A_0..A_3, a_0..a_3, V_0..V_3, P; b is zeros.
        The arrays are held in float64. a_h takes A_h's scale, as the GAT's
        attention vectors took its weights' scale.
        """
        hd = self.hidden_dim

        def draw(shape, fan_in, fan_out):
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            return (self._rng.randn(*shape).astype(np.float32) * scale).astype(np.float64)

        for h in range(self.n_heads):
            setattr(self, f"A_{h}", draw((GRAPH_IN_DIM, hd), GRAPH_IN_DIM, hd))
        for h in range(self.n_heads):
            setattr(self, f"a_{h}", draw((2 * hd,), GRAPH_IN_DIM, hd))
        for h in range(self.n_heads):
            setattr(self, f"V_{h}", draw((RESPONSE_DIM, hd), RESPONSE_DIM, hd))
        self.P = draw((self.n_heads * hd, self.out_dim), self.n_heads * hd, self.out_dim)
        self.b = np.zeros(self.out_dim, dtype=np.float64)

    # -- State ----------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        """True once fit() or load() has built the graph."""
        return self._fitted

    @property
    def is_trained(self) -> bool:
        """True once the scorer has trained the block, or load() has read it. Only then does encode() run."""
        return self._trained

    @property
    def n_runners(self) -> int:
        """The number of registered runners: every runner in the profiles given to fit() or load()."""
        return len(self._runner_index)

    @property
    def pool_ids(self) -> List[str]:
        """The pool, in order."""
        return list(self._pool_ids)

    # -- The graph ------------------------------------------------------------

    def _normalize(self, raw: np.ndarray) -> np.ndarray:
        """Raw node features normalized with the pool's statistics, as _build_feature_matrix normalizes."""
        assert self.col_min is not None and self.col_max is not None
        span = self.col_max - self.col_min
        span[span == 0.0] = 1.0
        return (raw - self.col_min) / span

    def fit(
        self,
        profiles: List[RunnerProfile],
        pool:     Optional[List[RunnerProfile]],
    ) -> None:
        """
        Build the graph over the pool and register every runner in profiles.

        Nothing is learned here: the weights are trained by the scorer. The
        pool's min-max statistics and bandwidth are stored. Each registered
        runner's features are normalized with them and clipped to [0, 1], and
        its K_NEIGHBORS pool neighbors are found. A pool runner is never
        its own neighbor. A runner's neighbors depend only on its own
        features and the pool's, so no runner outside the pool affects
        another's.

        Raises:
            ValueError: if pool is None or empty, if it repeats
                a runner, if a pool runner is not in profiles, or if the pool
                has K_NEIGHBORS runners or fewer.
        """
        if pool is None:
            raise ValueError("the graph pool is required: the training runners without the "
                             "held-out ones (tfn_recommender.pool_without)")
        pool = list(pool)
        ids = [p.runner_id for p in pool]
        if len(set(ids)) != len(ids):
            raise ValueError("the graph pool repeats a runner")
        missing = set(ids) - {p.runner_id for p in profiles}
        if missing:
            raise ValueError(f"Pool runners missing from profiles: {sorted(missing)[:5]}")
        if len(pool) <= self.k_neighbors:
            raise ValueError(f"a pool of {len(pool)} runners cannot give a pool runner {self.k_neighbors} "
                             "neighbors other than itself")
        raw = np.stack([_extract_node_features(p) for p in pool], axis=0).astype(np.float32)
        self.col_min = raw.min(axis=0)
        self.col_max = raw.max(axis=0)
        self._X_pool, _ = _build_feature_matrix(pool)
        self.sigma2 = _kernel_bandwidth(_pairwise_sq_dists(self._X_pool, self._X_pool))
        self._pool_ids = ids
        self._pool_index = {r: i for i, r in enumerate(ids)}
        self.R = None
        self._R_loo = None
        self._fitted = True
        self._trained = False
        self._register(profiles)
        print(f"[GraphEncoder] Graph built  pool={len(pool)}  registered={self.n_runners}  "
              f"k={self.k_neighbors}  heads={self.n_heads}  Hd={self.hidden_dim}  out_dim={self.out_dim}")

    def _register(self, profiles: List[RunnerProfile]) -> None:
        """Each runner's clipped features and neighbor edges, by runner_id."""
        assert self._X_pool is not None
        X_pool = self._X_pool.astype(np.float64)
        self._runner_index, self._features, self._edges, self._cache = {}, [], {}, {}
        for p in profiles:
            self._add(p, X_pool)

    def attach(self, profiles: List[RunnerProfile]) -> None:
        """
        Register runners after the fit, against the stored pool
        statistics, as _register registers them: add-only. A runner's features and edges depend only on its own
        features and the pool's (fit), so they equal a registration at the fit's bitwise. Refuses before a fit,
        a repeat, and a runner already registered (a pool runner, or one attached before).
        """
        if self._X_pool is None:
            raise RuntimeError("attach before fit: the graph has no pool")
        ids = [p.runner_id for p in profiles]
        if len(set(ids)) != len(ids):
            raise ValueError("attach repeats a runner")
        already = sorted(r for r in ids if r in self._runner_index)
        if already:
            raise ValueError(f"refused: {len(already)} runner(s) are registered already, first {already[:3]}")
        X_pool = self._X_pool.astype(np.float64)
        for p in profiles:
            self._add(p, X_pool)

    def _add(self, p: RunnerProfile, X_pool: np.ndarray) -> None:
        """One runner's clipped features and neighbor edges: _register's loop body."""
        x = np.clip(self._normalize(_extract_node_features(p)), 0.0, 1.0).astype(np.float32)
        d2 = ((X_pool - x.astype(np.float64)[None, :]) ** 2).sum(axis=1)
        search = d2.copy()
        if p.runner_id in self._pool_index:
            search[self._pool_index[p.runner_id]] = np.inf   # no self-loop: never its own neighbor
        nbrs = np.argsort(search, kind="stable")[:self.k_neighbors]
        self._runner_index[p.runner_id] = len(self._features)
        self._features.append(x)
        self._edges[p.runner_id] = (nbrs, d2[nbrs])

    def fit_responses(self, rows_by_runner: Mapping[str, Sequence[Tuple[str, float]]]) -> None:
        """
        R, sigma2_w and tau2 from the pool runners' training rows
        (response_rows); others are ignored. Then, for each pool runner i,
        the rows of its neighbors in the table built from the pool without
        i: empirical_bayes_table(rows, the pool
        without i), whose d̄_a, sigma2_w and tau2 never read i's rows.

        Raises:
            ValueError: if a pool runner has no row, or if the full table or
                any leave-one-out table has no cell of two rows (the same
                refusal, extended to each leave-one-out table).
        """
        if not self._fitted:
            raise RuntimeError("GraphEncoder.fit_responses needs the graph: call fit() first")
        ybar, n, cell, ss = _runner_cells(rows_by_runner, self._pool_ids)
        self.R, self.sigma2_w, self.tau2 = _pooled_table(ybar, n, cell, ss)
        m = len(self._pool_ids)
        loo = np.zeros((m, self.k_neighbors, RESPONSE_DIM), dtype=np.float64)
        for i, rid in enumerate(self._pool_ids):
            nbrs = self._edges[rid][0]
            assert i not in set(int(j) for j in nbrs), "a pool runner is never its own neighbor"
            keep = np.arange(m) != i
            try:
                table, _, _ = _pooled_table(ybar[keep], n[keep], cell[keep], ss[keep])
            except ValueError as err:
                raise ValueError(f"leaving pool runner {rid!r} out, its leave-one-out table cannot be built: "
                                 f"{err}") from err
            loo[i] = table[nbrs - (nbrs > i)]   # the table without row i, read at i's neighbors
        self._R_loo = loo
        self._cache = {}

    def _neighbor_rows(self, runner_id: str) -> np.ndarray:
        """
        The response rows the query's neighbors contribute (k, RESPONSE_DIM):
        a pool runner's from its leave-one-out table, any other runner's from
        the full-pool R.
        """
        i = self._pool_index.get(runner_id)
        if i is not None:
            return self._R_loo[i]
        return self.R[self._edges[runner_id][0]]

    # -- The layer ------------------------------------------------------------

    def _forward(self, runner_ids: Sequence[str]) -> Tuple[np.ndarray, dict]:
        """
        g (float64, len(runner_ids) x out_dim) for registered runners, and the
        cache _backward reads. Each query's neighbor rows come from its own
        table (_neighbor_rows).
        """
        if self.R is None or self._R_loo is None or self._X_pool is None or self.sigma2 is None:
            raise RuntimeError("GraphEncoder has no response table: call fit() and fit_responses() first")
        hd = self.hidden_dim
        Xq = np.stack([self._features[self._runner_index[r]] for r in runner_ids]).astype(np.float64)
        nbr = np.stack([self._edges[r][0] for r in runner_ids])
        d2 = np.stack([self._edges[r][1] for r in runner_ids])
        XJ = self._X_pool.astype(np.float64)[nbr]           # (m, k, 12)
        RJ = np.stack([self._neighbor_rows(r) for r in runner_ids])   # (m, k, RESPONSE_DIM)
        prior = -d2 / self.sigma2                           # (m, k)
        heads, outs = [], []
        for h in range(self.n_heads):
            A, a, V = getattr(self, f"A_{h}"), getattr(self, f"a_{h}"), getattr(self, f"V_{h}")
            xa = np.einsum("mi,id->md", Xq, A)
            xja = np.einsum("mki,id->mkd", XJ, A)
            pre = np.einsum("md,d->m", xa, a[:hd])[:, None] + np.einsum("mkd,d->mk", xja, a[hd:])
            s = np.where(pre >= 0.0, pre, LEAKY_RELU_ALPHA * pre) + prior
            s = s - s.max(axis=1, keepdims=True)
            e = np.exp(s)
            alpha = e / e.sum(axis=1, keepdims=True)
            rv = np.einsum("mki,id->mkd", RJ, V)
            outs.append(np.einsum("mk,mkd->md", alpha, rv))
            heads.append({"xa": xa, "xja": xja, "pre": pre, "alpha": alpha, "rv": rv})
        O = np.concatenate(outs, axis=1)
        g = np.tanh(np.einsum("mi,io->mo", O, self.P) + self.b)
        return g, {"Xq": Xq, "XJ": XJ, "RJ": RJ, "heads": heads, "O": O, "g": g}

    def _backward(self, cache: dict, dG: np.ndarray) -> Dict[str, np.ndarray]:
        """The gradient of every weight_names() array, given dL/dg (float64, as _forward's g)."""
        hd = self.hidden_dim
        g = cache["g"]
        dz = np.asarray(dG, dtype=np.float64) * (1.0 - g * g)
        grads = {"P": np.einsum("mi,mo->io", cache["O"], dz), "b": dz.sum(axis=0)}
        dO = np.einsum("mo,io->mi", dz, self.P)
        for h, hc in enumerate(cache["heads"]):
            do = dO[:, h * hd:(h + 1) * hd]
            alpha = hc["alpha"]
            dalpha = np.einsum("mkd,md->mk", hc["rv"], do)
            grads[f"V_{h}"] = np.einsum("mki,mk,md->id", cache["RJ"], alpha, do)
            ds = alpha * (dalpha - (alpha * dalpha).sum(axis=1, keepdims=True))
            dpre = ds * np.where(hc["pre"] >= 0.0, 1.0, LEAKY_RELU_ALPHA)
            a = getattr(self, f"a_{h}")
            du = dpre.sum(axis=1)
            grads[f"a_{h}"] = np.concatenate([np.einsum("md,m->d", hc["xa"], du),
                                              np.einsum("mkd,mk->d", hc["xja"], dpre)])
            grads[f"A_{h}"] = (np.einsum("mi,m,d->id", cache["Xq"], du, a[:hd])
                               + np.einsum("mki,mk,d->id", cache["XJ"], dpre, a[hd:]))
        return grads

    def pool_range(self) -> Tuple[np.ndarray, np.ndarray]:
        """The per-column min and max of the pool runners' current g, as float32 values in float64.
        It is their leave-one-out g, consistent with their training rows."""
        g, _ = self._forward(self._pool_ids)
        g = g.astype(np.float32).astype(np.float64)
        return g.min(axis=0), g.max(axis=0)

    def mark_trained(self) -> None:
        """Called by the scorer when training ends, with the kept epoch's arrays restored: the saved clip range."""
        self.clip_lo, self.clip_hi = self.pool_range()
        self._trained = True
        self._cache = {}

    # -- Encoding -------------------------------------------------------------

    def encode(self, runner_id: str) -> np.ndarray:
        """
        The runner's g, float32 (GRAPH_OUT_DIM,): computed once from its own
        features and the trained arrays, then cached.

        Raises:
            RuntimeError: if the block is not trained or loaded. No path gives
                g from untrained weights.
            KeyError:     if runner_id was not registered.
        """
        if not self._trained:
            raise RuntimeError("GraphEncoder is not trained: it is trained through the scorer "
                               "(CrossAttentionScorer.train(..., graph=encoder)) or read by load()")
        if runner_id not in self._runner_index:
            raise KeyError(f"runner_id '{runner_id}' not found in graph. "
                           f"Available: {list(self._runner_index.keys())[:5]}...")
        if runner_id not in self._cache:
            g, _ = self._forward([runner_id])
            self._cache[runner_id] = g[0].astype(np.float32)
        return self._cache[runner_id].copy()

    def encode_all(self) -> Dict[str, np.ndarray]:
        """Every registered runner's g, by runner_id."""
        return {runner_id: self.encode(runner_id) for runner_id in self._runner_index}

    def graph_state(self, runner_id: str) -> GraphState:
        """A GraphState with the runner's g."""
        return GraphState(runner_id=runner_id, embedding=self.encode(runner_id))

    def neighborhood(self, runner_id: str, top_k: int = K_NEIGHBORS) -> List[Tuple[str, float]]:
        """
        The runner's pool neighbors with their kernel share, exp(-d2/sigma2)
        normalized over the K_NEIGHBORS, sorted by share in descending order.
        The share is the edge prior, before attention. It is for diagnostics
        and for listing the pool runners' in-degree and kernel share.
        """
        if not self._fitted:
            raise RuntimeError("GraphEncoder must be fitted first.")
        if runner_id not in self._edges:
            raise KeyError(f"runner_id '{runner_id}' not in graph.")
        nbrs, d2 = self._edges[runner_id]
        w = np.exp(-d2 / self.sigma2)
        w = w / w.sum()
        out = [(self._pool_ids[j], float(s)) for j, s in zip(nbrs, w)]
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:top_k]

    def attachment(self, runner_ids: Optional[Sequence[str]] = None) -> Dict[str, Tuple[int, float]]:
        """
        Each pool runner's in-degree over runner_ids, and its mean kernel
        share where it is a neighbor (disclosed, not
        a gate). runner_ids defaults to every registered runner outside the
        pool. Reads no outcome.
        """
        if runner_ids is None:
            runner_ids = [r for r in self._runner_index if r not in self._pool_index]
        shares: Dict[str, List[float]] = {r: [] for r in self._pool_ids}
        for r in runner_ids:
            for pid, s in self.neighborhood(r):
                shares[pid].append(s)
        return {pid: (len(v), float(np.mean(v)) if v else 0.0) for pid, v in shares.items()}

    def describe_graph(self) -> str:
        """A one-line summary of the graph, for logs."""
        if not self._fitted:
            return "GraphEncoder not fitted."
        return (f"Graph: pool={len(self._pool_ids)}  registered={self.n_runners}  k={self.k_neighbors}  "
                f"heads={self.n_heads}  Hd={self.hidden_dim}  trained={self._trained}")

    # -- The artifact ---------------------------------------------------------

    def save(self, path: str) -> None:
        """Write GRAPH_FILE: the pool, its statistics, R, each pool runner's leave-one-out neighbor rows
        (R_loo), every weight, the clip range, the sizes and the world."""
        if not self._trained:
            raise RuntimeError("Cannot save an untrained GraphEncoder.")
        if self.world is None:
            raise RuntimeError("the graph block records the world and C it was trained in: none is set")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(
            path,
            pool_ids=np.array(self._pool_ids), features=self._X_pool,
            col_min=self.col_min, col_max=self.col_max, sigma2=np.float64(self.sigma2),
            R=self.R, sigma2_w=np.float64(self.sigma2_w), tau2=np.float64(self.tau2),
            R_loo=self._R_loo,
            clip_lo=self.clip_lo, clip_hi=self.clip_hi,
            k=np.int64(self.k_neighbors), heads=np.int64(self.n_heads),
            hidden_dim=np.int64(self.hidden_dim), out_dim=np.int64(self.out_dim),
            world=np.array(str(self.world["world"])),
            central_optimum_au_per_day=np.float64(self.world["central_optimum_au_per_day"]),
            **{name: getattr(self, name) for name in self.weight_names()},
        )
        print(f"[GraphEncoder] Saved -> {path}")

    def load(
        self,
        path:     str,
        profiles: List[RunnerProfile],
        pool:     Optional[List[RunnerProfile]],
        world:    Mapping[str, object],
    ) -> None:
        """
        Read GRAPH_FILE and register every runner in profiles. Nothing is
        refitted from the profiles: the pool's features and statistics, R and
        the weights are the saved ones.

        Raises:
            ValueError:        if pool is None; if the saved
                world or C is not world's; if the pool's ids are not
                the saved pool_ids in order; or if the sizes
                differ from this encoder's; or if the file has no
                leave-one-out rows.
            FileNotFoundError: if there is no saved graph.
        """
        if pool is None:
            raise ValueError("the graph pool is required to load the graph block")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved graph at '{path}': a model with the graph block saves "
                                    f"{GRAPH_FILE}; retrain.")
        data = np.load(path, allow_pickle=False)
        saved = {"world": str(data["world"]),
                 "central_optimum_au_per_day": float(data["central_optimum_au_per_day"])}
        wanted = {"world": str(world["world"]), "central_optimum_au_per_day": float(world["central_optimum_au_per_day"])}
        if saved != wanted:
            raise ValueError(f"the saved graph was trained in {saved}, not {wanted}")
        ids = [p.runner_id for p in pool]
        if ids != [str(r) for r in data["pool_ids"]]:
            raise ValueError("the graph pool given is not the saved pool_ids: the training "
                             "runners without the held-out ones, in the order the block was trained on")
        sizes = {"k": self.k_neighbors, "heads": self.n_heads, "hidden_dim": self.hidden_dim, "out_dim": self.out_dim}
        for name, value in sizes.items():
            if int(data[name]) != value:
                raise ValueError(f"the saved graph's {name} is {int(data[name])}, this encoder's {value}")
        missing = {p.runner_id for p in pool} - {p.runner_id for p in profiles}
        if missing:
            raise ValueError(f"Pool runners missing from profiles: {sorted(missing)[:5]}")
        if "R_loo" not in data.files:
            raise ValueError("the saved graph has no leave-one-out rows: "
                             "retrain")
        self._pool_ids = ids
        self._pool_index = {r: i for i, r in enumerate(ids)}
        self._X_pool = data["features"]
        self.col_min, self.col_max = data["col_min"], data["col_max"]
        self.sigma2 = float(data["sigma2"])
        self.R = data["R"]
        self._R_loo = data["R_loo"]
        self.sigma2_w, self.tau2 = float(data["sigma2_w"]), float(data["tau2"])
        self.clip_lo, self.clip_hi = data["clip_lo"], data["clip_hi"]
        for name in self.weight_names():
            setattr(self, name, data[name])
        self.world = dict(saved)
        self._fitted = True
        self._register(profiles)
        self._trained = True
        print(f"[GraphEncoder] Loaded <- {path}")
