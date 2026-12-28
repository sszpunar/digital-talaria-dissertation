"""
attention_harness.py
--------------------
Shared harness for the attention property tests (tests/test_attention_properties.py)
and the measurements in tools/probe_1d_b1b2.py. Not a test module.

Every quantity is read off the arm's PRODUCTION input path, so a test means
the same thing whatever the arm's normalization or mask code currently is:

    * the history is perturbed by wrapping the arm module's own
      `encode_history` (and, where named, `encode_candidate`); the arm's
      normalization and candidate placement then run unchanged downstream;
    * the model input and score are captured by replacing `rec._forward`
      with an eager call of `rec.model` inside the arm's own `select_plan`,
      given a one-candidate pool;
    * attention weights are captured by wrapping each MultiHeadAttention
      instance's `_masked_softmax` (the path Keras takes whenever attention
      dropout > 0, which it is in both arms).

Perturbations are scaled by the tensor's own SD, never by a fixed epsilon.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

ARMS = ("sasrec", "transformer")

# |delta| on the sigmoid output above which an output "moves". float32 eps is
# 1.19e-7 and outputs lie in (0, 1); reassociating an attention row's sums
# moves an output by a few ulp, well below this. Raw deltas are always
# reported beside the verdict.
MOVE_TOL = 1e-6

# Attention mass on padding at the scored row must be below this.
PAD_MASS_BOUND = 0.05

# History-entry indices for states: week 4, 10 and 16, day 1.
STATE_INDICES = (21, 63, 105)

CANDIDATE_KEYS = (
    "week_number", "day_number", "prescribed_distance_mi",
    "prescribed_duration_min", "prescribed_rpe_target",
    "prescribed_weekly_volume_mi", "weekly_volume_at_entry_mi",
    "training_phase", "prescribed_activity_type",
)

PLAN_NAMES = ["week_number", "day_number", "distance", "duration", "rpe_target",
              "weekly_volume", "entry_volume", "phase_code", "activity_code"]
ADH_NAMES = ["adherence_score", "actual_distance", "week/20"]


def arm_module(arm: str):
    """The arm's recommender module."""
    if arm == "sasrec":
        from src.models.sasrec import sasrec_recommender as m
    elif arm == "transformer":
        from src.models.transformer import transformer_recommender as m
    else:
        raise ValueError(arm)
    return m


def recommender_class(arm: str):
    m = arm_module(arm)
    return m.SASRecRecommender if arm == "sasrec" else m.TransformerRecommender


def model_class(arm: str):
    m = arm_module(arm)
    return m.SASRecModel if arm == "sasrec" else m.TransformerRecommenderModel


def generate_logs(profiles, log_dir: str) -> None:
    """Training logs for `profiles` by the production generator, into log_dir.

    sasrec_simulation's and transformer_simulation's _generate_training_logs
    are identical but for their print labels; sasrec's is used for both arms.
    """
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import sasrec_simulation as sim

    gen = object.__new__(sim.SASRecSimulation)
    gen.constraint = ConstraintLayer()
    saved = sim.TRAINING_DIR
    sim.TRAINING_DIR = log_dir
    try:
        gen._generate_training_logs(list(profiles))
    finally:
        sim.TRAINING_DIR = saved


def build_states(profiles, log_dir: str,
                 indices: Sequence[int] = STATE_INDICES) -> List[dict]:
    """(profile, history, next entry as candidate) at the given entry indices."""
    from src.data_gen.log_store import LogStore
    logs = LogStore(log_dir=log_dir).load_all_runners()
    states = []
    for p in profiles:
        entries = sorted(logs[p.runner_id], key=lambda e: (e.week_number, e.day_number))
        for i in indices:
            if i >= len(entries):
                continue
            prev = entries[i - 1] if i else None
            states.append(dict(
                profile=p,
                history=entries[:i],
                cand={k: getattr(entries[i], k) for k in CANDIDATE_KEYS},
                last_adh=prev.adherence_score if prev else 1.0,
                last_dist=prev.actual_distance_mi if prev else 0.0,
            ))
    return states


def raw_history_sd(profiles, log_dir: str) -> np.ndarray:
    """Per-feature SD of the raw history tokens over the given runners' logs.

    The parity columns get SD 0 here, because the tokens are encoded
    with a zero parity vector, and no history edit perturbs them: they are not a
    history group (history_groups). They are not zero in the model input: there
    each state carries its own parity vector, as select_plan builds it, z-scored
    with the arm's statistics (test_parity_columns_reach_the_model_input).
    """
    from src.data_gen.log_store import LogStore
    from src.models.transformer import sequence_encoder as se
    logs = LogStore(log_dir=log_dir).load_all_runners()
    toks = []
    for p in profiles:
        entries = sorted(logs[p.runner_id], key=lambda e: (e.week_number, e.day_number))
        seq, mask = se.encode_history(p, entries, np.zeros(se.N_PARITY_FEATURES))   # parity SD 0
        toks.append(seq.numpy()[mask.numpy()])
    return np.concatenate(toks).std(0)


def state_parity(state: dict) -> np.ndarray:
    """The parity vector select_plan builds for a state: its history at (candidate week, 1)."""
    from src.data_gen import parity_features as pf
    return pf.parity_vector(state["history"], *pf.pool_read_day([state["cand"]]))


def eager(rec) -> None:
    """Replace the recommender's graph forward with an eager model call."""
    rec._forward = lambda s, m: rec.model((s, m), training=False)


def new_untrained(arm: str):
    """A recommender with a built, untrained model, scoring eagerly."""
    from src.models.transformer.sequence_encoder import MAX_SEQ_LEN, TOKEN_DIM
    rec = recommender_class(arm)()
    rec.model = model_class(arm)()
    rec.model((tf.zeros((1, MAX_SEQ_LEN, TOKEN_DIM)), tf.ones((1, MAX_SEQ_LEN), tf.bool)),
              training=False)
    rec._trained = True
    eager(rec)
    return rec


def train(arm: str, profiles, log_dir: str, max_epochs: int):
    """Production train() at an epoch cap; returns (rec, weights before fit)."""
    mod = arm_module(arm)
    Model = model_class(arm)
    snap: Dict[str, np.ndarray] = {}
    import keras
    orig_fit = keras.Model.fit

    def fit_wrapper(self, *a, **k):
        snap.update({v.path: np.array(v.numpy()) for v in self.trainable_variables})
        return orig_fit(self, *a, **k)

    saved_epochs = mod.MAX_EPOCHS
    mod.MAX_EPOCHS = max_epochs
    Model.fit = fit_wrapper
    try:
        rec = recommender_class(arm)()
        rec.train(list(profiles), log_dir)
    finally:
        del Model.fit
        mod.MAX_EPOCHS = saved_epochs
    eager(rec)
    return rec, snap


@contextlib.contextmanager
def patched(mod, history_fn: Optional[Callable] = None,
            candidate_fn: Optional[Callable] = None,
            cache: Optional[dict] = None):
    """Wrap the arm module's encode_history / encode_candidate with raw-space edits.

    `cache`, if given, memoizes the unedited encode_history output per
    (runner_id, history length): a speed-up for repeated perturbations of one
    state, which leaves the encoder's output unchanged.
    """
    orig_h, orig_c = mod.encode_history, mod.encode_candidate

    def h(profile, log_history, parity):   # the parity vector, passed through
        key = (profile.runner_id, len(log_history), np.asarray(parity).tobytes())
        if cache is not None and key in cache:
            seq, mask = cache[key]
        else:
            seq, mask = orig_h(profile, log_history, parity)
            if cache is not None:
                cache[key] = (seq, mask)
        if history_fn is None:
            return seq, mask
        s, m = seq.numpy().copy(), mask.numpy().copy()
        return tf.constant(history_fn(s, m), tf.float32), tf.constant(m, tf.bool)

    def c(profile, candidate, last_a, last_d, parity):
        tok = orig_c(profile, candidate, last_a, last_d, parity)
        if candidate_fn is None:
            return tok
        return tf.constant(candidate_fn(tok.numpy().copy()), tf.float32)

    mod.encode_history, mod.encode_candidate = h, c
    try:
        yield
    finally:
        mod.encode_history, mod.encode_candidate = orig_h, orig_c


def production_input(rec, arm: str, state: dict, history_fn=None,
                     candidate_fn=None, cache=None) -> Tuple[float, np.ndarray, np.ndarray]:
    """(score, model input sequence, model input mask) exactly as select_plan builds them."""
    mod = arm_module(arm)
    captured = []

    def fwd(s, m):
        out = rec.model((s, m), training=False)
        captured.append((float(out.numpy()[0, 0]), s.numpy()[0], m.numpy()[0]))
        return out

    saved = rec._forward
    rec._forward = fwd
    try:
        with patched(mod, history_fn, candidate_fn, cache):
            rec.select_plan(state["profile"], [state["cand"]], state["history"],
                            state["last_adh"], state["last_dist"])
    finally:
        rec._forward = saved
    assert len(captured) == 1, "select_plan did not score exactly one candidate"
    return captured[0]


def batch_inputs(rec, arm: str, states: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    xs, ms = zip(*[production_input(rec, arm, s)[1:] for s in states])
    return np.stack(xs).astype(np.float32), np.stack(ms)


def forward(rec, X: np.ndarray, M: np.ndarray) -> np.ndarray:
    return rec.model((tf.constant(X), tf.constant(M)), training=False).numpy()[:, 0]


def n_real(state: dict) -> int:
    from src.models.transformer.sequence_encoder import MAX_SEQ_LEN
    return min(len(state["history"]), MAX_SEQ_LEN)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

def mha_layers(rec) -> list:
    return [layer.attention for layer in rec.model.encoder_layers]


@contextlib.contextmanager
def capture_attention(rec):
    """Yield a list that receives (layer index, softmax output (B, N, T, S))."""
    records: List[Tuple[int, np.ndarray]] = []
    mhas = mha_layers(rec)
    for i, mha in enumerate(mhas):
        orig = mha._masked_softmax

        def spy(scores, mask=None, orig=orig, i=i):
            out = orig(scores, mask)
            records.append((i, np.array(out)))
            return out
        object.__setattr__(mha, "_masked_softmax", spy)
    try:
        yield records
    finally:
        for mha in mhas:
            object.__delattr__(mha, "_masked_softmax")


def scored_row_attention(rec, X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Attention weights of the scored query (position -1): (layers, B, heads, S)."""
    with capture_attention(rec) as rec_list:
        forward(rec, X, M)
    by_layer = sorted(rec_list, key=lambda r: r[0])
    assert [r[0] for r in by_layer] == list(range(len(mha_layers(rec)))), "attention not captured"
    return np.stack([w[:, :, -1, :] for _, w in by_layer])


def padding_positions(states: List[dict]) -> np.ndarray:
    """(B, S) bool: True on left-padding positions (never the candidate slot).

    The candidate is placed AFTER the history (sequence_encoder.place_candidate), so a
    history of n entries occupies [S-1-n, S-2] and padding is [0, S-1-n). Computed from the states,
    independently of the production mask, so a mask defect still shows."""
    from src.models.transformer.sequence_encoder import MAX_SEQ_LEN
    pad = np.zeros((len(states), MAX_SEQ_LEN), dtype=bool)
    for b, s in enumerate(states):
        pad[b, :MAX_SEQ_LEN - 1 - n_real(s)] = True
    pad[:, -1] = False
    return pad


# ---------------------------------------------------------------------------
# Weights and gradients
# ---------------------------------------------------------------------------

def attention_variables(rec) -> List[tf.Variable]:
    return [v for mha in mha_layers(rec) for v in mha.trainable_variables]


def var_role(path: str) -> str:
    """'query/kernel', 'key/bias', ... from a variable path."""
    parts = path.split("/")
    return f"{parts[-2]}/{parts[-1]}"


# Every attention variable except the output bias (14 of them).
def in_prereg_14(path: str) -> bool:
    return var_role(path) != "attention_output/bias"


# The key bias adds q.b_k to every logit of a query row,
# a constant the softmax ignores, so its gradient is identically zero.
def is_key_bias(path: str) -> bool:
    return var_role(path) == "key/bias"


def randomize_and_measure(rec, X, M, select: Callable[[str], bool], seed: int) -> float:
    """max |d output| when the selected kernels are redrawn N(0, own SD); restored after."""
    rng = np.random.default_rng(seed)
    y0 = forward(rec, X, M)
    saved = [(v, v.numpy().copy()) for v in rec.model.trainable_variables if select(v.path)]
    assert saved, "no variable selected"
    for v, val in saved:
        sd = float(val.std())
        assert sd > 0.0, f"{v.path} has SD 0; its own SD cannot scale a redraw"
        v.assign(rng.normal(0.0, sd, size=val.shape).astype(np.float32))
    y = forward(rec, X, M)
    for v, val in saved:
        v.assign(val)
    assert np.array_equal(forward(rec, X, M), y0), "weights not restored"
    return float(np.max(np.abs(y - y0)))


def kernel_selector(layer_name: str, part: str) -> Callable[[str], bool]:
    return lambda p: f"/{layer_name}/" in p and p.endswith(f"/{part}/kernel")


def attention_gradients(rec, X, M) -> Dict[str, float]:
    """max |dL/dv| per attention variable, L = mean(output^2), eval mode."""
    vs = attention_variables(rec)
    with tf.GradientTape() as tape:
        out = rec.model((tf.constant(X), tf.constant(M)), training=False)
        loss = tf.reduce_mean(tf.square(out))
    g = tape.gradient(loss, vs)
    return {v.path: (0.0 if gg is None else float(tf.reduce_max(tf.abs(gg))))
            for v, gg in zip(vs, g)}


# ---------------------------------------------------------------------------
# History edits (raw token space, before the arm's normalization)
# ---------------------------------------------------------------------------

def permute_history(seed: int) -> Callable:
    """Permute the real history positions [first_real:-1]; position -1 kept."""
    def fn(s, m):
        lo = int(np.argmax(m)) if m.any() else len(m)
        idx = np.arange(len(m))
        k = len(m) - 1 - lo
        if k >= 2:
            idx[lo:-1] = idx[lo:-1][np.random.default_rng(seed).permutation(k)]
        return s[idx]
    return fn


def shift_history(j: int, delta: float, last7: bool) -> Callable:
    """Add delta to column j over positions [-span:-1]."""
    def fn(s, m):
        nr = int(m.sum())
        span = min(8, nr) if last7 else nr
        if span >= 2:
            s[-span:-1, j] += delta
        return s
    return fn


# The widened twins of the two edits above. The candidate is placed AFTER the
# history, so position -1 of encode_history's output is the newest REAL entry (it enters the model at slot -2).
# permute_history keeps it and shift_history stops before it. These include it.

def permute_history_all(seed: int) -> Callable:
    """Permute every real history position [first_real:], position -1 (the newest entry) included."""
    def fn(s, m):
        lo = int(np.argmax(m)) if m.any() else len(m)
        idx = np.arange(len(m))
        k = len(m) - lo
        if k >= 2:
            idx[lo:] = idx[lo:][np.random.default_rng(seed).permutation(k)]
        return s[idx]
    return fn


def shift_history_all(j, delta: float, last7: bool) -> Callable:
    """Add delta to column j over the last 7 real entries (last7) or every real entry, position -1 included."""
    def fn(s, m):
        nr = int(m.sum())
        span = min(7, nr) if last7 else nr
        if span >= 1:
            s[-span:, j] += delta
        return s
    return fn


def history_groups() -> List[Tuple[str, object, bool]]:
    """
    The 24 history-feature groups: (name, token column(s), last7) --
    12 features x {whole history, last 7 days}.

    A feature is one group whatever its width. Activity is one
    group over its one-hot block (a column list; shift_history shifts each
    column by its own SD); in the ordinal layout it is the single column
    nR + 8 and the groups are exactly the same.
    """
    from src.models.transformer.sequence_encoder import (
        N_RUNNER_FEATURES as nR, N_PLAN_FEATURES as nP, N_PARITY_FEATURES as nPar, TOKEN_DIM)
    n_fixed = len(PLAN_NAMES) - 1                     # the plan fields before activity
    act = list(range(nR + n_fixed, nR + nP))
    feats = ([(PLAN_NAMES[k], nR + k) for k in range(n_fixed)]
             + [(PLAN_NAMES[-1], act[0]) if len(act) == 1 else ("activity_onehot", act)]
             + [(ADH_NAMES[k], nR + nP + k) for k in range(len(ADH_NAMES))])
    # The parity columns close the token. They are not a history group: every token of a sequence
    # carries the same vector, as the runner context is the same in every token.
    assert len(feats) == len(PLAN_NAMES) + len(ADH_NAMES) and nR + nP + len(ADH_NAMES) + nPar == TOKEN_DIM
    return ([(f"hist.{n}", j, False) for n, j in feats]
            + [(f"hist7.{n}", j, True) for n, j in feats])
