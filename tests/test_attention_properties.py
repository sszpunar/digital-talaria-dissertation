"""
test_attention_properties.py
----------------------------
Property tests for the attention of the two sequence arms, sasrec and
transformer.

Each test perturbs one input or weight of the arm's PRODUCTION scoring path
(tests/attention_harness.py) and asks whether the output can move. Weights
are redrawn at their own SD; history features are shifted by their own SD
over the raw training-history tokens. "Moves" is |delta| > MOVE_TOL = 1e-6.

Inputs: 3 runners of the declared test cohort's training split, their logs
written by the production generator, states at weeks 4, 10 and 16 (day 1);
each arm trained by its production train() for one epoch. These are
correctness tests: no figure from them is a result.

Two variables are excluded from the gradient and movement assertions, by
derivation, not by measurement: the key biases. b_k adds q.b_k to every logit
of a query row, a constant the softmax is invariant to, so dL/db_k is
identically zero in any softmax attention, masked or not.

What is asserted:
    * permutation: order-SENSITIVITY is asserted for sasrec only (causal). The
      transformer has no positional encoding, so its scored output is a
      function of the multiset of real tokens (architectural); it
      is tested for order-INVARIANCE and content-SENSITIVITY instead;
    * gradients: a magnitude, not a count -- the trainable variables exceed
      MIN_TRAINABLE_GRAD, and the key biases are asserted structurally
      gradient-free.

Both arms normalize every
token -- history and candidate -- on per-feature statistics over the real
tokens of the TRAINING corpus, computed once in train(), saved beside the
weights and loaded with them. The tests below assert where the statistics
come from, that scoring never recomputes them, that every runner feature
reaches the score through the history and through the candidate, that a
zero-variance feature normalizes to exactly 0, and that save/load restores
them. (The fixture corpus has 3 runners, so zero-variance runner features are
a property of the fixture there, not a finding.)

Widened twins, after test_normalization_frozen_not_recomputed, repeat the
history-perturbation tests with history row -1, the newest real entry, included
(attention_harness.permute_history_all, shift_history_all), and check that the
row reaches the model.
"""

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pytest

from tests import attention_harness as H

N_RUNNERS = 3
TRAIN_EPOCHS = 1
MIN_HISTORY_SHIFTS = 20          # the history-shift bound, applied to both arms
N_GROUPS = 24
MIN_TRAINABLE_GRAD = 1e-6        # ~4 orders above rounding
KEY_BIAS_REL_BOUND = 1e-4        # key-bias grad / same layer's key-kernel grad
SCALE_BOUND_7_5 = 4.0            # falsification bound on the candidate scale


@pytest.fixture(scope="module")
def log_setup(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(test_cohort)
    runners = training[:N_RUNNERS]
    log_dir = str(tmp_path_factory.mktemp("attention_logs"))
    H.generate_logs(runners, log_dir)
    return runners, log_dir


@pytest.fixture(scope="module")
def trained(log_setup):
    """{arm: (rec, weights before fit, states, X, M)} for both arms."""
    import keras
    from src.simulation.sasrec_simulation import GLOBAL_RANDOM_SEED
    runners, log_dir = log_setup
    states = H.build_states(runners, log_dir)
    assert len(states) == N_RUNNERS * len(H.STATE_INDICES)
    out = {}
    for arm in H.ARMS:
        keras.utils.set_random_seed(GLOBAL_RANDOM_SEED)
        rec, snap = H.train(arm, runners, log_dir, max_epochs=TRAIN_EPOCHS)
        X, M = H.batch_inputs(rec, arm, states)
        out[arm] = (rec, snap, states, X, M)
    return out


@pytest.fixture(scope="module")
def hist_sd(log_setup):
    runners, log_dir = log_setup
    return H.raw_history_sd(runners, log_dir)


arms = pytest.mark.parametrize("arm", H.ARMS)


@pytest.mark.parametrize("arm", ["sasrec"])
def test_history_permutation_moves_score(arm, trained):
    """Causal attention makes sasrec order-sensitive."""
    rec, _, states, _, _ = trained[arm]
    d = 0.0
    for k, s in enumerate(states):
        a = H.production_input(rec, arm, s)[0]
        b = H.production_input(rec, arm, s, history_fn=H.permute_history(seed=k))[0]
        d = max(d, abs(a - b))
    print(f"[{arm}] history permutation: max |d score| {d:.3g}")
    assert d > H.MOVE_TOL, f"{arm}: permuting history moves the score by {d:.3g}"


def test_history_order_invariant_content_sensitive(trained):
    """
    transformer: no positional encoding, so the scored output depends on the
    multiset of real history tokens. Permuting them must NOT move the score
    beyond rounding; changing what they contain MUST move it. The content
    change swaps the plan and adherence block of every real history token
    with another runner's history of the same length; the runner block is kept.
    """
    from src.models.transformer import sequence_encoder as se
    arm = "transformer"
    rec, _, states, _, _ = trained[arm]
    nR = se.N_RUNNER_FEATURES
    d_order = d_content = 0.0
    for k, s in enumerate(states):
        a = H.production_input(rec, arm, s)[0]
        b = H.production_input(rec, arm, s, history_fn=H.permute_history(seed=k))[0]
        d_order = max(d_order, abs(a - b))
        other = next(o for o in states[k + 1:] + states[:k]
                     if len(o["history"]) == len(s["history"]) and o["profile"] is not s["profile"])
        o_seq, o_mask = se.encode_history(other["profile"], other["history"], H.state_parity(other))
        o_raw, o_m = o_seq.numpy(), o_mask.numpy()

        def swap(seq, m, o_raw=o_raw, o_m=o_m):
            assert np.array_equal(m, o_m)
            seq[m, nR:] = o_raw[o_m, nR:]
            return seq
        c = H.production_input(rec, arm, s, history_fn=swap)[0]
        d_content = max(d_content, abs(a - c))
    print(f"[{arm}] history ORDER permuted: max |d score| {d_order:.3g}; "
          f"history CONTENT swapped: max |d score| {d_content:.3g}")
    assert d_order <= H.MOVE_TOL, f"{arm}: order moved the score by {d_order:.3g}"
    assert d_content > H.MOVE_TOL, f"{arm}: content moved the score by only {d_content:.3g}"


def _qkv(arm, trained, part):
    rec, _, _, X, M = trained[arm]
    ds = {}
    for i, layer in enumerate(rec.model.encoder_layers):
        ds[layer.name] = H.randomize_and_measure(
            rec, X, M, H.kernel_selector(layer.name, part), seed=100 + i)
    print(f"[{arm}] W_{part[0].upper()} redrawn at own SD: max |d output| "
          + ", ".join(f"{n} {d:.3g}" for n, d in ds.items()))
    dead = {n: d for n, d in ds.items() if not d > H.MOVE_TOL}
    assert not dead, f"{arm}: {part} kernel does not move the output in {dead}"


@arms
def test_wq_randomization_moves_output(arm, trained):
    _qkv(arm, trained, "query")


@arms
def test_wk_randomization_moves_output(arm, trained):
    _qkv(arm, trained, "key")


@arms
def test_wv_randomization_moves_output(arm, trained):
    _qkv(arm, trained, "value")


@arms
def test_scored_row_sums_to_one(arm, trained):
    rec, _, _, X, M = trained[arm]
    w = H.scored_row_attention(rec, X, M)            # (layers, B, heads, S)
    sums = w.sum(-1)
    print(f"[{arm}] scored-row attention sum: min {sums.min():.7g} max {sums.max():.7g}")
    assert np.all(np.abs(sums - 1.0) < 1e-5), \
        f"{arm}: scored-row attention sums to {sums.min():.7g}..{sums.max():.7g}"


@arms
def test_history_feature_shifts_move_score(arm, trained, hist_sd):
    rec, _, states, _, _ = trained[arm]
    usable = [s for s in states if H.n_real(s) >= 2]
    base = [H.production_input(rec, arm, s)[0] for s in usable]
    moved, rows = 0, []
    for name, j, last7 in H.history_groups():
        sd = hist_sd[j]                   # a column, or the activity block's columns
        d = 0.0
        if np.any(sd > 0.0):
            for s, y0 in zip(usable, base):
                for sign in (1.0, -1.0):
                    y = H.production_input(rec, arm, s,
                                           history_fn=H.shift_history(j, sign * sd, last7))[0]
                    d = max(d, abs(y - y0))
        moved += d > H.MOVE_TOL
        rows.append(f"{name} {d:.3g}")
    print(f"[{arm}] history-feature shifts moving the score: {moved} of {N_GROUPS}: "
          + "; ".join(rows))
    assert len(rows) == N_GROUPS
    assert moved >= MIN_HISTORY_SHIFTS, f"{arm}: {moved} of {N_GROUPS} history shifts move the score"


@arms
def test_padding_attention_mass_below_bound(arm, trained):
    rec, _, states, X, M = trained[arm]
    w = H.scored_row_attention(rec, X, M)            # (layers, B, heads, S)
    pad = H.padding_positions(states)                # (B, S)
    mass = (w * pad[None, :, None, :]).sum(-1)       # (layers, B, heads)
    print(f"[{arm}] scored-row attention mass on padding: max {mass.max():.6g} "
          f"(pads per state {sorted(set(pad.sum(1).tolist()))}); "
          f"max single pad weight {(w * pad[None, :, None, :]).max():.6g}")
    assert mass.max() < H.PAD_MASS_BOUND, f"{arm}: {mass.max():.4g} of attention on padding"


@arms
def test_attention_variables_receive_gradient(arm, trained):
    """
    A magnitude, not a count. The twelve of the fourteen attention variables
    that can train, and the two output biases, carry max |grad| above
    MIN_TRAINABLE_GRAD. The two key biases are structurally gradient-free:
    max |grad| at most KEY_BIAS_REL_BOUND of their layer's key kernel.
    """
    rec, _, _, X, M = trained[arm]
    g = H.attention_gradients(rec, X, M)
    assert len(g) == 16
    trainable = [p for p in g if not H.is_key_bias(p)]
    key_bias = [p for p in g if H.is_key_bias(p)]
    assert len(trainable) == 14 and len(key_bias) == 2
    assert sum(H.in_prereg_14(p) for p in trainable) == 12
    for p, v in g.items():
        print(f"    {p}: {v:.3g}")
    weak = {p: g[p] for p in trainable if not g[p] > MIN_TRAINABLE_GRAD}
    ratios = {p: g[p] / g[p.replace("/key/bias", "/key/kernel")] for p in key_bias}
    print(f"[{arm}] trainable (12 of 7.4's 14 + 2 output biases): min max|grad| "
          f"{min(g[p] for p in trainable):.3g}; key biases structurally gradient-free: "
          + ", ".join(f"{g[p]:.3g} ({r:.2g} of key kernel)" for p, r in ratios.items()))
    assert not weak, f"{arm}: gradient below {MIN_TRAINABLE_GRAD:g} at {weak}"
    loud = {p: r for p, r in ratios.items() if not r <= KEY_BIAS_REL_BOUND}
    assert not loud, f"{arm}: key bias gradient not structurally zero: {loud}"


@arms
def test_attention_variables_move_in_training(arm, trained):
    rec, snap, _, _, _ = trained[arm]
    vs = H.attention_variables(rec)
    d = {v.path: float(np.max(np.abs(v.numpy() - snap[v.path]))) for v in vs}
    moved = sum(d[p] > 0.0 for p in d if not H.is_key_bias(p))
    print(f"[{arm}] trainable attention variables moved in training: {moved} of 14 "
          f"(12 of 7.4's 14 + 2 output biases); key biases (structurally gradient-free, "
          f"not asserted) moved "
          + ", ".join(f"{d[p]:.3g}" for p in d if H.is_key_bias(p)))
    unmoved = [p for p, v in d.items() if not H.is_key_bias(p) and not v > 0.0]
    assert not unmoved, f"{arm}: never moved in training: {unmoved}"


@arms
def test_candidate_scale_matches_history(arm, trained):
    """
    The falsification bound on the candidate token's raw scale.
    """
    rec, _, states, X, M = trained[arm]
    cand = float(np.abs(X[:, -1, :]).max())
    hist = float(max(np.abs(X[b, :-1][M[b, :-1]]).max() for b in range(len(states))))
    print(f"[{arm}] candidate max |value| {cand:.4g} vs real history {hist:.4g}: "
          f"factor {cand / hist:.3g} (7.5 bound {SCALE_BOUND_7_5:g})")
    assert cand <= SCALE_BOUND_7_5 * hist, f"{arm}: candidate at {cand / hist:.3g}x the history scale"


# ---------------------------------------------------------------------------
# Normalization on training-corpus statistics
# ---------------------------------------------------------------------------

def _scores(rec, arm, states, **kw):
    return [H.production_input(rec, arm, s, **kw)[0] for s in states]


@arms
def test_normalization_from_training_split_only(arm, trained, log_setup, test_cohort):
    """
    The statistics come from the runners in the training log directory, less
    the held-out runners (validation_runners of them, one of
    these three), and nothing else: those runners are in build_training_split's training half and
    none is in its simulation half; passing the WHOLE cohort (as the
    simulations' train(profiles, TRAINING_DIR) does) gives bit-identical
    statistics, so profiles without training logs contribute nothing; and each
    training log entry is counted once.
    """
    from src.data_gen.log_store import LogStore
    from src.data_gen.validation_runners import validation_runners
    from src.models.transformer import sequence_encoder as se
    from src.simulation.training_split import build_training_split
    rec = trained[arm][0]
    runners, log_dir = log_setup
    training, simulation = build_training_split(test_cohort)
    norm = rec.normalization
    ids = set(norm["runner_ids"])
    logs = LogStore(log_dir=log_dir).load_all_runners()
    print(f"[{arm}] statistics from {norm['n_tokens']} tokens of runners {sorted(ids)}")
    held_out = validation_runners(logs)
    assert len(held_out) == 1 and ids.isdisjoint(held_out)
    assert ids == {p.runner_id for p in runners} - held_out == set(logs) - held_out
    assert ids <= {p.runner_id for p in training}
    assert ids.isdisjoint({p.runner_id for p in simulation})
    # The corpus is the plan-makers' view, so each
    # OBSERVED training log entry is counted once and a missed session is no token.
    from src.data_gen import parity_features as pf
    assert norm["n_tokens"] == sum(len(pf.observed(v)) for r, v in logs.items() if r not in held_out)
    whole = se.corpus_statistics(list(test_cohort), log_dir)
    assert whole["runner_ids"] == norm["runner_ids"]
    assert np.array_equal(whole["mean"], norm["mean"]) and np.array_equal(whole["sd"], norm["sd"])


@arms
def test_normalization_frozen_not_recomputed(arm, trained, monkeypatch):
    """
    With corpus_statistics replaced by a function that raises, at its
    definition and at the arm's binding, select_plan scores every state
    unchanged and the stored statistics are untouched. And a history token's
    normalized row does not depend on the rest of the sequence: editing one
    other real token leaves it bit-identical, which no statistic computed
    from the sequence satisfies.
    """
    from src.models.transformer import sequence_encoder as se
    rec, _, states, _, _ = trained[arm]
    before = {k: np.array(rec.normalization[k], copy=True) for k in ("mean", "sd")}
    base = _scores(rec, arm, states)

    def refuse(*a, **k):
        raise AssertionError("corpus_statistics called at selection")
    monkeypatch.setattr(se, "corpus_statistics", refuse)
    monkeypatch.setattr(H.arm_module(arm), "corpus_statistics", refuse)
    again = _scores(rec, arm, states)
    assert again == base, f"{arm}: scores moved when the statistics could not be recomputed"
    for k, v in before.items():
        assert np.array_equal(rec.normalization[k], v), f"{arm}: stored {k} changed in scoring"

    usable = [s for s in states if H.n_real(s) >= 3]
    assert usable

    def edit_row_minus3(s, m):
        s[-3] += 1.0
        return s
    for st in usable:
        _, x0, _ = H.production_input(rec, arm, st)
        _, x1, _ = H.production_input(rec, arm, st, history_fn=edit_row_minus3)
        # history row j enters the model at slot j-1 (the candidate is placed after it)
        assert not np.array_equal(x0[-4], x1[-4])           # the edit reached the model
        assert np.array_equal(x0[-3], x1[-3]), f"{arm}: history row -2 depends on history row -3"


# ---------------------------------------------------------------------------
# The widened twins: each repeats one of the tests above with history row -1 included.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["sasrec"])
def test_history_permutation_moves_score_incl_newest(arm, trained):
    """test_history_permutation_moves_score, on permute_history_all."""
    rec, _, states, _, _ = trained[arm]
    d = 0.0
    for k, s in enumerate(states):
        a = H.production_input(rec, arm, s)[0]
        b = H.production_input(rec, arm, s, history_fn=H.permute_history_all(seed=k))[0]
        d = max(d, abs(a - b))
    print(f"[{arm}] history permutation, newest included: max |d score| {d:.3g}")
    assert d > H.MOVE_TOL, f"{arm}: permuting history moves the score by {d:.3g}"


def test_history_order_invariant_incl_newest(trained):
    """
    test_history_order_invariant_content_sensitive's order half, on
    permute_history_all, at its tolerance: the transformer has no positional
    encoding, so permuting every real history token, the newest included, must
    not move the score. Its content half already swaps every real token.
    """
    arm = "transformer"
    rec, _, states, _, _ = trained[arm]
    d_order = 0.0
    for k, s in enumerate(states):
        a = H.production_input(rec, arm, s)[0]
        b = H.production_input(rec, arm, s, history_fn=H.permute_history_all(seed=k))[0]
        d_order = max(d_order, abs(a - b))
    print(f"[{arm}] history ORDER permuted, newest included: max |d score| {d_order:.3g}")
    assert d_order <= H.MOVE_TOL, f"{arm}: order moved the score by {d_order:.3g}"


@arms
def test_history_feature_shifts_move_score_incl_newest(arm, trained, hist_sd):
    """test_history_feature_shifts_move_score, on shift_history_all: the same 24 groups and bound."""
    rec, _, states, _, _ = trained[arm]
    usable = [s for s in states if H.n_real(s) >= 1]
    base = [H.production_input(rec, arm, s)[0] for s in usable]
    moved, rows = 0, []
    for name, j, last7 in H.history_groups():
        sd = hist_sd[j]
        d = 0.0
        if np.any(sd > 0.0):
            for s, y0 in zip(usable, base):
                for sign in (1.0, -1.0):
                    y = H.production_input(rec, arm, s,
                                           history_fn=H.shift_history_all(j, sign * sd, last7))[0]
                    d = max(d, abs(y - y0))
        moved += d > H.MOVE_TOL
        rows.append(f"{name} {d:.3g}")
    print(f"[{arm}] history-feature shifts, newest included, moving the score: {moved} of {N_GROUPS}: "
          + "; ".join(rows))
    assert len(rows) == N_GROUPS
    assert moved >= MIN_HISTORY_SHIFTS, f"{arm}: {moved} of {N_GROUPS} history shifts move the score"


@arms
def test_newest_history_row_reaches_the_model(arm, trained):
    """The analog of edit_row_minus3: editing history row -1 changes model slot -2 and leaves slot -3."""
    rec, _, states, _, _ = trained[arm]
    usable = [s for s in states if H.n_real(s) >= 2]
    assert usable

    def edit_row_minus1(s, m):
        s[-1] += 1.0
        return s
    for st in usable:
        _, x0, _ = H.production_input(rec, arm, st)
        _, x1, _ = H.production_input(rec, arm, st, history_fn=edit_row_minus1)
        # history row j enters the model at slot j-1, so history row -1 is model slot -2
        assert not np.array_equal(x0[-2], x1[-2]), f"{arm}: history row -1 did not reach model slot -2"
        assert np.array_equal(x0[-3], x1[-3]), f"{arm}: model slot -3 depends on history row -1"


@arms
def test_runner_channel_live(arm, trained):
    """
    In the fixture corpus, by channel. Each of the 23 runner features is
    shifted by its corpus SD in the history only, in the candidate only, and in
    both. Every feature with nonzero corpus SD moves the score in all three;
    every zero-variance feature moves it by exactly 0 (it normalizes to 0).
    """
    from src.models.transformer import sequence_encoder as se
    rec, _, states, _, _ = trained[arm]
    sd = np.asarray(rec.normalization["sd"])
    zero = set(rec.normalization["zero_variance"])
    nR = se.N_RUNNER_FEATURES
    cache: dict = {}
    base = _scores(rec, arm, states, cache=cache)

    def h_fn(j, d):
        def fn(s, m):
            s[m, j] += d
            return s
        return fn

    def c_fn(j, d):
        def fn(t):
            t[j] += d
            return t
        return fn

    for chan in ("history", "candidate", "both"):
        moved, dead, rows = [], [], []
        for j in range(nR):
            d = float(sd[j]) if sd[j] > 0 else 1.0
            hf = h_fn(j, d) if chan in ("history", "both") else None
            cf = c_fn(j, d) if chan in ("candidate", "both") else None
            dy = max(abs(y - y0) for y, y0 in
                     zip(_scores(rec, arm, states, history_fn=hf, candidate_fn=cf, cache=cache), base))
            rows.append(f"{j}={dy:.3g}")
            if j in zero:
                assert dy == 0.0, f"{arm} {chan}: zero-variance runner feature {j} moved by {dy:.3g}"
            elif dy > H.MOVE_TOL:
                moved.append(j)
            else:
                dead.append(j)
        print(f"[{arm}] runner channel, {chan}: {len(moved)} of {nR - len(zero & set(range(nR)))} "
              f"with nonzero corpus SD move; zero-variance {sorted(zero & set(range(nR)))}: "
              + " ".join(rows))
        assert not dead, f"{arm} {chan}: runner features with nonzero corpus SD that do not move: {dead}"


@arms
def test_zero_variance_features_normalize_to_zero(arm, trained):
    """
    The zero-variance list is exactly the features with corpus SD 0, and
    each of them is exactly 0 at every position of the model input, padding,
    history and candidate. Non-vacuous whatever the fixture holds: the same is
    asserted on the arm's statistics with one live feature's SD set to 0.
    """
    from src.models.transformer import sequence_encoder as se
    rec, _, states, X, M = trained[arm]
    norm = rec.normalization
    sd = np.asarray(norm["sd"])
    assert sorted(norm["zero_variance"]) == [int(j) for j in np.where(sd == 0.0)[0]]
    print(f"[{arm}] zero-variance features in the fixture corpus: {norm['zero_variance']}")
    for j in norm["zero_variance"]:
        assert np.all(X[:, :, j] == 0.0), f"{arm}: zero-variance feature {j} nonzero in the input"

    j = int(np.where(sd > 0.0)[0][0])
    forced = dict(norm, sd=sd.copy(), zero_variance=sorted(set(norm["zero_variance"]) | {j}))
    forced["sd"][j] = 0.0
    st = states[-1]
    seq, mask = H.arm_module(arm).encode_history(st["profile"], st["history"], H.state_parity(st))
    z = se.normalize_sequence(seq, mask, forced).numpy()
    t = se.normalize_token(seq[-1], forced).numpy()
    assert np.all(z[:, j] == 0.0) and t[j] == 0.0
    assert np.all(z[~mask.numpy()] == 0.0), "padding rows not exactly 0"


@arms
def test_parity_columns_reach_the_model_input(arm, trained):
    """
    The parity columns close every token. No
    history edit here perturbs them: they are not a history group, and
    raw_history_sd gives them SD 0 because it encodes with a zero parity
    vector. But they are in the model input with real values: at every real
    position of a state, the state's own parity vector as select_plan builds
    it, z-scored with the arm's statistics; and not one vector for every state.
    """
    from src.models.transformer import sequence_encoder as se
    rec, _, states, X, M = trained[arm]
    cols, seen = se.PARITY_COLUMNS, set()
    for x, m, st in zip(X, M, states):
        tok = np.zeros(se.TOKEN_DIM, dtype=np.float32)
        tok[cols] = H.state_parity(st)
        want = se.normalize_token(tok, rec.normalization).numpy()[cols]
        real = x[np.asarray(m, dtype=bool)][:, cols]
        assert len(real) and np.array_equal(real, np.broadcast_to(want, real.shape)), f"{arm}: parity block"
        seen.add(want.tobytes())
    assert len(seen) > 1, f"{arm}: every state carries the same parity vector"
    print(f"[{arm}] parity columns: {len(seen)} distinct vectors over {len(states)} states")


@arms
def test_normalization_round_trip(arm, trained, tmp_path):
    """
    save() writes the statistics beside the weights; a fresh recommender's
    load() restores them bit-identically and scores every state as the trained
    one does. Weights without their statistics refuse to load.
    """
    import shutil
    from src.models.transformer import sequence_encoder as se
    rec, _, states, _, _ = trained[arm]
    path = str(tmp_path / f"{arm}.weights.h5")
    rec.save(path=path)
    assert os.path.exists(se.normalization_path(path))
    rec2 = H.recommender_class(arm)()
    rec2.load(path=path)
    H.eager(rec2)
    for k in ("mean", "sd"):
        assert np.array_equal(rec2.normalization[k], rec.normalization[k])
        assert rec2.normalization[k].dtype == np.float64
    for k in ("zero_variance", "n_tokens", "runner_ids"):
        assert rec2.normalization[k] == rec.normalization[k]
    a, b = _scores(rec, arm, states), _scores(rec2, arm, states)
    gap = max(abs(x - y) for x, y in zip(a, b))
    print(f"[{arm}] reloaded vs trained: max |score difference| {gap:.3g}")
    assert gap <= H.MOVE_TOL

    lone = str(tmp_path / "lone" / f"{arm}.weights.h5")
    os.makedirs(os.path.dirname(lone))
    shutil.copy(path, lone)
    with pytest.raises(FileNotFoundError, match="normalization"):
        H.recommender_class(arm)().load(path=lone)
