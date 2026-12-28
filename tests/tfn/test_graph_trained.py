"""
test_graph_trained.py
---------------------
The graph block, trained end to end.

The fixture is
tests/tfn/graph_fixture.py: hand-built logs on the declared test cohort's
profiles. No figure here is a result.

    T1   test_graph_backward_matches_finite_differences (and the scorers' dL/dR)
    T2   test_graph_arrays_move_and_best_epoch_kept
    T3   test_embedding_invariant_to_other_evaluation_runners (with a planted
         transductive defect it catches) and its property form,
         test_property_cohorts_differing_only_in_other_runners
    T4   test_load_reproduces_train_embeddings, test_load_refusals
    T5   test_own_rows_never_reach_own_embedding (scoped) and
         test_own_rows_never_reach_own_embedding_unconditional, with the trained
         arrays held fixed; the leave-one-out statistics make the unconditional
         form hold. With them:
         test_leave_one_out_rows_are_the_table_without_the_runner,
         test_leave_one_out_refusal, test_evaluation_runners_read_the_full_table
    T6   test_graph_reads_no_other_field (every profile field outside the
         extractor's is changed)
    T7   test_graph_pool_required
    T8   test_graph_columns_unscaled_bounded_clipped
    T9   test_no_graph_configurations_reach_no_graph_code and
         test_scorer_backward_and_multihead_buffer_dtypes
         also test_log_runners_must_be_the_graph_pool
    T10  test_mc_passes_do_not_move_graph
    T11  test_query_features_clipped_to_pool_range
    T12  test_no_forward_only_path
         also test_empirical_bayes_recovers_known_variances,
         test_no_physio_trains_the_same_block,
         test_product_and_study_configurations_both_train_the_block
"""

from __future__ import annotations

import copy
import dataclasses
import os

import numpy as np
import pytest

from tests.tfn import graph_fixture as gf
from src.data_gen.log_store import LogStore
from src.data_gen import parity_features as pf
from src.models.tfn import cross_attention_scorer as cas
from src.models.tfn import graph_encoder as ge_mod
from src.models.tfn.cross_attention_scorer import (
    CrossAttentionScorer, GRAPH_CONTEXT_COLUMNS, RUNNER_CONTEXT_DIM, PLAN_DIM, _plan_features,
)
from src.models.tfn.graph_encoder import (
    GraphEncoder, GRAPH_FILE, RESPONSE_ACTIVITIES, RESPONSE_DIM, empirical_bayes_table, response_rows,
)
from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer
from src.models.tfn.tfn_recommender import TFNConfig, TFNRecommender, STUDY_LOAD_RATIO_RULES_ACT
from src.simulation import run_world
from src.simulation import run_stores   # the drivers' attach after training

COLS = list(GRAPH_CONTEXT_COLUMNS)


def _train(cfg, profiles, pool, log_dir, seed=42, **kw):
    rec = TFNRecommender(config=cfg, random_seed=seed, **kw)
    gf.quiet(rec.train, profiles, log_dir, graph_pool=pool)
    # train registers the pool only; the other runners are attached after
    # training, as every TFN driver attaches its scored runners (run_stores.attach_scored)
    run_stores.attach_scored(rec, profiles)
    return rec


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    """The fixture with a runner-by-activity effect (tau2 > 0), and TFN trained on it."""
    s = gf.split(test_cohort)
    d = str(tmp_path_factory.mktemp("graph_trained"))
    gf.write_logs(d, s["pool"], effects=True)
    rec = _train(TFNConfig.tfn(), s["all"], s["pool"], d, load_ratio_rules_act=STUDY_LOAD_RATIO_RULES_ACT)
    return {**s, "d": d, "rec": rec, "logs": LogStore(log_dir=d).load_all_runners()}


def _close(num, ana):
    """|num - a| <= 1e-6 (|num| + |a|) + 1e-8, entrywise."""
    return np.abs(num - ana) <= 1e-6 * (np.abs(num) + np.abs(ana)) + 1e-8


def _fitted_encoder(world, **kw):
    enc = GraphEncoder(random_seed=7, **kw)
    gf.quiet(enc.fit, world["all"], _pool_profiles(world))
    enc.fit_responses({r: response_rows(l) for r, l in world["logs"].items()})
    return enc


def _pool_profiles(world):
    ids = set(world["rec"].graph_encoder.pool_ids)
    return [p for p in world["pool"] if p.runner_id in ids]


# ---------------------------------------------------------------------------
# T1
# ---------------------------------------------------------------------------

def _graph_fd(enc, queries, entries=None, seed=0):
    """Central differences (h = 1e-5, float64) of L = sum(g * W) against _backward, per array entry."""
    W = np.random.RandomState(seed).randn(len(queries), enc.out_dim)
    g, cache = enc._forward(queries)
    grads = enc._backward(cache, W)
    h, bad, checked = 1e-5, [], 0
    rng = np.random.RandomState(seed + 1)
    for name in enc.weight_names():
        arr = getattr(enc, name)
        flat = list(range(arr.size)) if entries is None else rng.choice(arr.size, min(entries, arr.size), replace=False)
        for k in flat:
            idx = np.unravel_index(k, arr.shape)
            old = arr[idx]
            arr[idx] = old + h
            lp = float((enc._forward(queries)[0] * W).sum())
            arr[idx] = old - h
            lm = float((enc._forward(queries)[0] * W).sum())
            arr[idx] = old
            num, ana = (lp - lm) / (2 * h), grads[name][idx]
            checked += 1
            if not _close(num, ana):
                bad.append((name, idx, num, ana))
    return checked, bad


def _scorer_fd(cls):
    s = cls(random_seed=5)
    names = s._all_weight_names() if hasattr(s, "_all_weight_names") else \
        ["W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_h", "b_h", "W_o", "b_o"]
    for n in names:
        setattr(s, n, getattr(s, n).astype(np.float64))
    rng = np.random.RandomState(9)
    R = rng.randn(6, RUNNER_CONTEXT_DIM)
    P = rng.randn(6, PLAN_DIM)
    y = rng.uniform(0, 1, 6)
    scores, cache = s._batch_forward(R, P)
    grads, dR = s._backward(scores, y, cache, R, P, return_dR=True)
    assert dR.dtype == np.float64 and dR.shape == R.shape
    h, bad = 1e-5, []
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            Rp, Rm = R.copy(), R.copy()
            Rp[i, j] += h
            Rm[i, j] -= h
            sp, cp = s._batch_forward(Rp, P)
            sm, cm = s._batch_forward(Rm, P)
            num = (s._objective(sp, y, cp) - s._objective(sm, y, cm)) / (2 * h)
            if not _close(num, dR[i, j]):
                bad.append((i, j, num, dR[i, j]))
    return R.size, bad


def test_graph_backward_matches_finite_differences(world):
    # Every entry of every array, at reduced widths (the same code path); then 200 sampled entries per array at
    # the production widths
    small = _fitted_encoder(world, hidden_dim=4, out_dim=5)
    queries = [world["pool"][0].runner_id, world["pool"][3].runner_id] + [p.runner_id for p in world["eval"]]
    n, bad = _graph_fd(small, queries)
    assert n == sum(getattr(small, k).size for k in small.weight_names()) and not bad, bad[:5]
    full = _fitted_encoder(world)
    n2, bad2 = _graph_fd(full, queries, entries=200)
    assert n2 > 0 and not bad2, bad2[:5]
    # The scorers' dL/dR, single-head and multi-head, in float64 (the multi-head buffers follow R's dtype)
    for cls in (CrossAttentionScorer, MultiheadCrossAttentionScorer):
        m, bad3 = _scorer_fd(cls)
        assert m == 6 * RUNNER_CONTEXT_DIM and not bad3, (cls.__name__, bad3[:5])


# ---------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------

def test_graph_arrays_move_and_best_epoch_kept(world, monkeypatch):
    monkeypatch.setattr(cas, "MAX_EPOCHS", 2)
    rec = TFNRecommender(config=TFNConfig.tfn(), random_seed=42)
    enc = rec.graph_encoder
    init = {n: getattr(enc, n).copy() for n in enc.weight_names()}
    snaps, grads_seen = [], []
    snap = rec.scorer._snapshot_weights
    monkeypatch.setattr(rec.scorer, "_snapshot_weights", lambda: (snaps.append(snap()), snaps[-1])[1])
    back = enc._backward
    monkeypatch.setattr(enc, "_backward", lambda c, d: (grads_seen.append(back(c, d)), grads_seen[-1])[1])
    gf.quiet(rec.train, world["all"], world["d"], graph_pool=world["pool"])
    assert rec.scorer.stop_record["epochs_run"] == 2 and rec.scorer.stop_record["kept_epoch"] >= 1
    # Gradient flow: every array gets a non-zero gradient at the first step
    assert set(grads_seen[0]) == set(init)
    assert all(np.any(grads_seen[0][n] != 0) for n in init), [n for n in init if not np.any(grads_seen[0][n])]
    # Every array moved, and the kept arrays are the last snapshot taken, the best epoch's
    assert all(not np.array_equal(init[n], getattr(enc, n)) for n in init)
    best = snaps[-1]
    assert all(np.array_equal(best[f"G_{n}"], getattr(enc, n)) for n in init)
    assert all(np.array_equal(best[n], getattr(rec.scorer, n)) for n in rec.scorer._all_weight_names())
    assert enc.is_trained and rec.scorer._graph is None


# ---------------------------------------------------------------------------
# T3 and the property test
# ---------------------------------------------------------------------------

def _transductive_fit(orig):
    """A planted defect: the query normalization fitted on every registered runner, not the pool."""
    def fit(self, profiles, pool):
        orig(self, profiles, pool)
        raw = np.stack([ge_mod._extract_node_features(p) for p in profiles]).astype(np.float32)
        self.col_min, self.col_max = raw.min(axis=0), raw.max(axis=0)
        self._register(profiles)
        self._planted_registered = list(profiles)   # for the attach below
    return fit


def _transductive_attach(self, profiles):
    """The same plant on the attach, so it reaches the runners registered after
    training: the normalization refitted on every runner registered so far, and all of them re-registered."""
    everyone = list(getattr(self, "_planted_registered", [])) + list(profiles)
    raw = np.stack([ge_mod._extract_node_features(p) for p in everyone]).astype(np.float32)
    self.col_min, self.col_max = raw.min(axis=0), raw.max(axis=0)
    self._register(everyone)
    self._planted_registered = everyone


def _two_cohorts(world, others_a, others_b, monkeypatch=None):
    target = world["eval"][0]
    a = _train(TFNConfig.tfn(), world["pool"] + [target] + others_a, world["pool"], world["d"])
    b = _train(TFNConfig.tfn(), world["pool"] + others_b + [target], world["pool"], world["d"])
    return target, a, b


def test_embedding_invariant_to_other_evaluation_runners(world, test_cohort, monkeypatch):
    others_a = [world["eval"][1]]
    others_b = list(world["eval"][2:]) + list(test_cohort[100:140])
    target, a, b = _two_cohorts(world, others_a, others_b)
    assert np.array_equal(a.graph_encoder.encode(target.runner_id), b.graph_encoder.encode(target.runner_id))
    # The check can fail: a transductive normalization (fitted on all registered runners) is caught
    monkeypatch.setattr(GraphEncoder, "fit", _transductive_fit(GraphEncoder.fit))
    monkeypatch.setattr(GraphEncoder, "attach", _transductive_attach)
    target, a2, b2 = _two_cohorts(world, others_a, others_b)
    assert not np.array_equal(a2.graph_encoder.encode(target.runner_id), b2.graph_encoder.encode(target.runner_id))


def test_property_cohorts_differing_only_in_other_runners(world, test_cohort):
    """Two selection cohorts that differ only in runners other than R give every common R a bit-identical g."""
    rec = world["rec"]
    enc = rec.graph_encoder
    common = list(world["eval"])
    rng = np.random.RandomState(3)
    rest = list(test_cohort[200:400])
    base = {p.runner_id: enc.encode(p.runner_id) for p in common}
    for trial in range(5):
        extra = [rest[i] for i in rng.choice(len(rest), 25, replace=False)]
        other = copy.copy(enc)   # the same trained arrays and pool; a new registration
        order = world["pool"] + extra + common if trial % 2 else common + extra + world["pool"]
        other._register(order)
        for p in common:
            assert np.array_equal(other.encode(p.runner_id), base[p.runner_id]), (trial, p.runner_id)
    # A runner's g is the same alone or inside any batch (the encoder's einsums are batch-independent)
    ids = [p.runner_id for p in common] + enc.pool_ids[:4]
    batch = enc._forward(ids)[0].astype(np.float32)
    assert all(np.array_equal(batch[i], enc.encode(r)) for i, r in enumerate(ids))


# ---------------------------------------------------------------------------
# T4 and the refusals
# ---------------------------------------------------------------------------

def test_load_reproduces_train_embeddings(world, tmp_path):
    # A fresh model, so its MC Dropout stream and the loaded one's start alike
    rec = _train(TFNConfig.tfn(), world["all"], world["pool"], world["d"],
                 load_ratio_rules_act=STUDY_LOAD_RATIO_RULES_ACT)
    rec.save(str(tmp_path))
    assert os.path.exists(tmp_path / GRAPH_FILE)
    back = TFNRecommender(config=TFNConfig.tfn(), random_seed=42, load_ratio_rules_act=STUDY_LOAD_RATIO_RULES_ACT)
    gf.quiet(back.load, world["all"], str(tmp_path), graph_pool=world["pool"])
    for p in world["all"]:
        assert np.array_equal(back.graph_encoder.encode(p.runner_id), rec.graph_encoder.encode(p.runner_id))
    idx = range(gf.POOL_SIZE, gf.POOL_SIZE + gf.EVAL_SIZE)
    assert gf.selection_digest(back, world["eval"], idx) == gf.selection_digest(rec, world["eval"], idx)


def test_load_refusals(world, tmp_path, monkeypatch):
    rec = world["rec"]
    rec.save(str(tmp_path))

    def load(pool=world["pool"], w=run_world.DEFAULT, c=run_world.DEFAULT_C):
        r = TFNRecommender(config=TFNConfig.tfn(), random_seed=42, world=w, central_optimum_au_per_day=c)
        return gf.quiet(r.load, world["all"], str(tmp_path), graph_pool=pool)

    with pytest.raises(ValueError, match="graph_pool is required"):          # no pool
        load(pool=None)
    first = rec.graph_encoder.pool_ids[0]
    with pytest.raises(ValueError, match="not the saved pool_ids"):          # another pool
        load(pool=[p for p in world["pool"] if p.runner_id != first])
    with pytest.raises(ValueError, match="not the saved pool_ids"):          # the pool reordered
        load(pool=list(reversed(world["pool"])))
    with pytest.raises(ValueError, match="the saved graph was trained in"):                           # another world
        load(w=run_world.World.MONOTONE)
    with pytest.raises(ValueError, match="the saved graph was trained in"):                           # another C
        load(c=run_world.DEFAULT_C + 1.0)
    saved = dict(np.load(tmp_path / GRAPH_FILE))                             # a graph saved
    del saved["R_loo"]                                                       # without the
    np.savez(tmp_path / GRAPH_FILE, **saved)                                 # leave-one-out rows
    with pytest.raises(ValueError, match="no leave-one-out rows"):           # refused at load
        load()
    os.remove(tmp_path / GRAPH_FILE)
    with pytest.raises(FileNotFoundError, match="No saved graph"):                       # no saved graph
        load()


# ---------------------------------------------------------------------------
# T5
# ---------------------------------------------------------------------------

def _rows(world):
    return {r: response_rows(l) for r, l in world["logs"].items()}


def test_own_rows_never_reach_own_embedding(world):
    """
    Runner i's own response row R_i never reaches g_i: replacing R_i (with i's
    rows perturbed) leaves g_i bit-identical for every pool runner. A
    neighbor's row does reach it. The trained arrays are held fixed.

    A pool runner's g reads its neighbors' rows in its
    leave-one-out table, so the control replaces neighbor j's row there,
    where it was R_j before; and an evaluation runner's g still reads R_j.
    """
    enc = world["rec"].graph_encoder
    rows = _rows(world)
    pool = enc.pool_ids
    for i in pool:
        pert = dict(rows)
        pert[i] = [(a, y * 0.5) for a, y in rows[i]]
        e2 = copy.deepcopy(enc)
        e2.fit_responses(pert)
        e3 = copy.deepcopy(enc)
        R3 = e3.R.copy()
        R3[pool.index(i)] = e2.R[pool.index(i)]
        e3.R = R3
        assert not np.array_equal(R3[pool.index(i)], enc.R[pool.index(i)])
        assert np.array_equal(e3._forward([i])[0], enc._forward([i])[0]), i
    # A neighbor's own row does reach g_i: replacing j's row alone, in the table g_i reads, changes it
    i = pool[0]
    j = enc.neighborhood(i)[0][0]
    slot = [pool[k] for k in enc._edges[i][0]].index(j)
    pert = dict(rows)
    pert[j] = [(a, y * 0.5) for a, y in rows[j]]
    e4 = copy.deepcopy(enc)
    e4.fit_responses(pert)
    e5 = copy.deepcopy(enc)
    L5 = e5._R_loo.copy()
    L5[pool.index(i), slot] = e4._R_loo[pool.index(i), slot]
    e5._R_loo = L5
    assert not np.array_equal(L5[pool.index(i), slot], enc._R_loo[pool.index(i), slot])
    assert not np.array_equal(e5._forward([i])[0], enc._forward([i])[0])
    # and an evaluation runner's g reads the full table: replacing its neighbor's row R_k there changes it
    e_id = world["eval"][0].runner_id
    k = int(enc._edges[e_id][0][0])
    pert = dict(rows)
    pert[pool[k]] = [(a, y * 0.5) for a, y in rows[pool[k]]]
    e7 = copy.deepcopy(enc)
    e7.fit_responses(pert)
    e6 = copy.deepcopy(enc)
    R6 = e6.R.copy()
    R6[k] = e7.R[k]
    e6.R = R6
    assert not np.array_equal(e6._forward([e_id])[0], enc._forward([e_id])[0])


def test_own_rows_never_reach_own_embedding_unconditional(world):
    """
    Unconditional, with the trained arrays held fixed: perturbing pool runner i's rows leaves g_i bit-identical,
    since d̄_a, sigma2_w and tau2 behind i's neighbors' rows are computed
    without i's rows. Perturbing a neighbor's
    rows changes it.
    """
    enc = world["rec"].graph_encoder
    rows = _rows(world)
    pool = enc.pool_ids
    for i in pool:
        pert = dict(rows)
        pert[i] = [(a, y * 0.5) for a, y in rows[i]]
        e2 = copy.deepcopy(enc)
        e2.fit_responses(pert)
        assert not np.array_equal(e2.R, enc.R)                      # the perturbation reaches the full table
        assert np.array_equal(e2._forward([i])[0], enc._forward([i])[0]), i
    # A neighbor's rows reach g_i
    for i in pool:
        j = enc.neighborhood(i)[0][0]
        pert = dict(rows)
        pert[j] = [(a, y * 0.5) for a, y in rows[j]]
        e3 = copy.deepcopy(enc)
        e3.fit_responses(pert)
        assert not np.array_equal(e3._forward([i])[0], enc._forward([i])[0]), (i, j)


def test_leave_one_out_rows_are_the_table_without_the_runner(world):
    """
    Pool runner i's neighbor rows are
    the rows of empirical_bayes_table(rows, the pool without i) at i's
    neighbors, bit for bit; the full table R is empirical_bayes_table(rows,
    the pool); and _forward reads them.
    """
    enc = world["rec"].graph_encoder
    rows = _rows(world)
    pool = enc.pool_ids
    R, s2w, t2 = empirical_bayes_table(rows, pool)
    assert np.array_equal(enc.R, R) and (enc.sigma2_w, enc.tau2) == (s2w, t2)
    differs = 0
    for i, rid in enumerate(pool):
        without = pool[:i] + pool[i + 1:]
        table, _, _ = empirical_bayes_table(rows, without)
        want = np.stack([table[without.index(pool[j])] for j in enc._edges[rid][0]])
        assert enc._R_loo[i].tobytes() == want.tobytes(), rid
        assert np.array_equal(enc._neighbor_rows(rid), want)
        differs += not np.array_equal(want, enc.R[enc._edges[rid][0]])
    assert differs > 0   # the leave-one-out rows are not the full table's
    # The clip range is the pool runners' leave-one-out g
    g = enc._forward(pool)[0].astype(np.float32).astype(np.float64)
    assert np.array_equal(g.min(axis=0), enc.clip_lo) and np.array_equal(g.max(axis=0), enc.clip_hi)


def test_leave_one_out_refusal(world):
    """
    A leave-one-out table with no cell of two rows raises, as the full table
    does: here only one
    pool runner has a two-row cell, so the full table is defined and the
    table without that runner is not.
    """
    enc = GraphEncoder(random_seed=7)
    gf.quiet(enc.fit, world["all"], _pool_profiles(world))
    pool = enc.pool_ids
    a1, a2 = RESPONSE_ACTIVITIES[0], RESPONSE_ACTIVITIES[1]
    rows = {r: [(a1, 0.5 + 0.01 * k), (a2, 0.6)] for k, r in enumerate(pool)}
    rows[pool[0]] = [(a1, 0.4), (a1, 0.8), (a2, 0.6)]
    empirical_bayes_table(rows, pool)                                # the full table is defined
    with pytest.raises(ValueError, match=f"leaving pool runner '{pool[0]}' out"):
        enc.fit_responses(rows)
    with pytest.raises(ValueError, match="two rows"):
        empirical_bayes_table(rows, pool[1:])


def test_evaluation_runners_read_the_full_table(world):
    """
    Leave-one-out changes no evaluation or held-out runner's graph columns: with the
    trained arrays held fixed, their g is bit-identical to the g the block
    gives when every query reads the full-pool table.
    Pool runners' g is not (the control).
    """
    enc = world["rec"].graph_encoder
    pre = copy.deepcopy(enc)   # every query reads R, by an override on the instance
    pre._neighbor_rows = lambda r: pre.R[pre._edges[r][0]]
    pre._cache = {}
    others = [r for r in enc._runner_index if r not in set(enc.pool_ids)]
    assert set(world["rec"].held_out_runners) <= set(others) and {p.runner_id for p in world["eval"]} <= set(others)
    assert np.array_equal(enc._forward(others)[0], pre._forward(others)[0])
    for r in others:
        assert np.array_equal(enc.encode(r), pre.encode(r)), r
    assert not np.array_equal(enc._forward(enc.pool_ids)[0], pre._forward(enc.pool_ids)[0])


# ---------------------------------------------------------------------------
# T6
# ---------------------------------------------------------------------------

def _mutated_log(l, k):
    """Every field of l but the proposed activity, the executed activity type and adherence_score, changed."""
    changes = {}
    for f in dataclasses.fields(l):
        if f.name in ("runner_id", "week_number", "day_number", "proposed_activity_type",
                      "prescribed_activity_type", "adherence_score", "training_phase"):
            continue
        v = getattr(l, f.name)
        if isinstance(v, bool):
            changes[f.name] = not v
        elif isinstance(v, int):
            changes[f.name] = v + 1
        elif isinstance(v, float):
            changes[f.name] = v * 1.1 + 0.1 + 0.01 * (k % 3)
        elif f.name == "adherence_status":
            changes[f.name] = "partial" if v == "full" else "full"
    return dataclasses.replace(l, **changes)


# The extractor's inputs (graph_encoder._extract_node_features); runner_id is the runner's identity
EXTRACTOR_FIELDS = {"vo2_proxy", "weekly_mileage_baseline_mi", "stress_level_1to5", "sleep_quality_1to5", "bmi",
                    "training_age_years", "prior_injury_12mo", "runner_id", "preferences",
                    "age", "resting_hr_bpm", "sleep_hours_avg", "biomech_strength_1to5", "flexibility_1to5",
                    "joint_mobility_1to5", "gender", "prior_5k_time_min", "prior_10k_time_min",
                    "prior_half_marathon_time_min", "prior_marathon_time_min", "goal_marathon_time_min"}
EXTRACTOR_PREFERENCES = {"preferred_max_rpe", "available_days_per_week", "prefers_low_impact",
                         "excluded_activity_types", "experience_level"}


def _changed(v, k):
    """A value of v's kind that differs from v (set directly: a changed profile need not pass validation)."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1 + k % 2
    if isinstance(v, float):
        return v * 1.1 + 0.3
    if v is None:
        return 99.0 + k
    if isinstance(v, str):
        return v + "-changed"
    if isinstance(v, list):
        return list(v) + [7]
    if dataclasses.is_dataclass(v):
        w = copy.copy(v)
        for f in dataclasses.fields(v):
            setattr(w, f.name, _changed(getattr(v, f.name), k))
        return w
    raise TypeError(type(v))


def _every_other_field_changed(p, k):
    """p with every RunnerProfile field outside the extractor's changed,
    profile_type, device_use and wearable_source among them, and every preference the extractor does not read."""
    q = copy.copy(p)
    q.preferences = copy.copy(p.preferences)
    names = []
    for f in dataclasses.fields(p):
        if f.name not in EXTRACTOR_FIELDS:
            setattr(q, f.name, _changed(getattr(p, f.name), k))
            names.append(f.name)
    for f in dataclasses.fields(p.preferences):
        if f.name not in EXTRACTOR_PREFERENCES:
            setattr(q.preferences, f.name, _changed(getattr(p.preferences, f.name), k))
            names.append(f"preferences.{f.name}")
    return q, names


def test_graph_reads_no_other_field(world):
    profiles, pool = world["all"], _pool_profiles(world)
    changed = [_every_other_field_changed(p, k) for k, p in enumerate(profiles)]
    rotated = [q for q, _ in changed]
    names = set(changed[0][1])
    assert {"profile_type", "device_use", "wearable_source"} <= names and len(names) >= 18, sorted(names)
    assert all(getattr(q, n) != getattr(p, n) for (q, _), p in zip(changed, profiles)
               for n in names if "." not in n)
    rot_pool = [r for r in rotated if r.runner_id in {p.runner_id for p in pool}]
    mutated = {r: [_mutated_log(l, k) for k, l in enumerate(ls)] for r, ls in world["logs"].items()}
    assert any(m.actual_rpe_reported != l.actual_rpe_reported for m, l in zip(mutated[pool[0].runner_id],
                                                                                world["logs"][pool[0].runner_id]))

    def g_all(profs, pl, logs):
        e = GraphEncoder(random_seed=11)
        gf.quiet(e.fit, profs, pl)
        e.fit_responses({r: response_rows(l) for r, l in logs.items()})
        e.mark_trained()
        return {p.runner_id: e.encode(p.runner_id) for p in profs}

    base = g_all(profiles, pool, world["logs"])
    same = g_all(rotated, rot_pool, mutated)
    assert all(np.array_equal(base[r], same[r]) for r in base)
    # Control: a field the extractor reads is read
    fitter = []
    for p in profiles:
        q = copy.copy(p)
        q.vo2_proxy = float(p.vo2_proxy) * 1.3
        fitter.append(q)
    fit_pool = [q for q in fitter if q.runner_id in {p.runner_id for p in pool}]
    assert any(not np.array_equal(base[r], v) for r, v in g_all(fitter, fit_pool, world["logs"]).items())
    # Controls: adherence and the proposed activity are read
    scaled = {r: [dataclasses.replace(l, adherence_score=l.adherence_score * 0.9) for l in ls]
              for r, ls in world["logs"].items()}
    assert any(not np.array_equal(base[r], v) for r, v in g_all(profiles, pool, scaled).items())
    swap = {"easy_run": "tempo_run", "tempo_run": "easy_run"}
    moved = {r: [dataclasses.replace(l, proposed_activity_type=swap.get(l.proposed_activity_type,
                                                                        l.proposed_activity_type)) for l in ls]
             for r, ls in world["logs"].items()}
    assert any(not np.array_equal(base[r], v) for r, v in g_all(profiles, pool, moved).items())


# ---------------------------------------------------------------------------
# T7
# ---------------------------------------------------------------------------

def test_graph_pool_required(world, tmp_path):
    with pytest.raises(ValueError, match="required"):
        GraphEncoder().fit(world["all"], None)
    with pytest.raises(ValueError, match="graph_pool is required"):
        TFNRecommender(config=TFNConfig.tfn()).train(world["all"], world["d"])
    world["rec"].save(str(tmp_path))
    with pytest.raises(ValueError, match="graph_pool is required"):
        TFNRecommender(config=TFNConfig.tfn()).load(world["all"], str(tmp_path))
    with pytest.raises(ValueError, match="use_graph needs use_scorer"):
        TFNRecommender(config=TFNConfig(use_scorer=False)).train(world["all"], world["d"], graph_pool=world["pool"])
    rec = world["rec"]
    ids = set(rec.graph_encoder.pool_ids)
    assert rec.held_out_runners and not ids & set(rec.held_out_runners)
    assert not ids & {p.runner_id for p in world["eval"]}
    assert ids == {p.runner_id for p in world["pool"]} - set(rec.held_out_runners)


# ---------------------------------------------------------------------------
# T8
# ---------------------------------------------------------------------------

def test_graph_columns_unscaled_bounded_clipped(world):
    rec = world["rec"]
    s, enc = rec.scorer, rec.graph_encoder
    assert np.all(s.ctx_scale[COLS] == 1.0) and np.all(s.ctx_mean[COLS] == 0.0)
    g = np.stack(list(enc.encode_all().values()))
    assert np.all(np.abs(g) <= 1.0)
    # The saved range is the pool's g range, merged ahead of the static range of 35-48
    assert list(s.ctx_bound_columns) == COLS + list(cas.BOUNDED_CONTEXT_COLUMNS_WITH_GRAPH)
    assert np.array_equal(s.ctx_lo[:len(COLS)], enc.clip_lo) and np.array_equal(s.ctx_hi[:len(COLS)], enc.clip_hi)
    pool_g = np.stack([enc.encode(r) for r in enc.pool_ids]).astype(np.float64)
    assert np.array_equal(pool_g.min(axis=0), enc.clip_lo) and np.array_equal(pool_g.max(axis=0), enc.clip_hi)
    # Selection is clipped to it: a context beyond the range is bounded in _standardize
    p = world["eval"][0]
    ctx = rec._build_runner_context(p, gf.history_for(gf.POOL_SIZE, p.runner_id), (gf.SELECT_WEEK, 1))
    ctx[COLS] = 5.0
    z, _ = s._standardize(ctx, _plan_features(gf.candidates()[0]))
    assert np.array_equal(z[COLS], enc.clip_hi.astype(np.float32))


# ---------------------------------------------------------------------------
# T9
# ---------------------------------------------------------------------------

# T9's property below needs no pinned digest and so runs on every interpreter.
GRAPH_ONLY = [(GraphEncoder, "fit"), (GraphEncoder, "fit_responses"), (GraphEncoder, "_forward"),
              (GraphEncoder, "_backward"), (GraphEncoder, "encode"), (GraphEncoder, "mark_trained"),
              (GraphEncoder, "pool_range"), (CrossAttentionScorer, "_graph_step"),
              (CrossAttentionScorer, "_fill_graph_columns")]


def test_no_graph_configurations_reach_no_graph_code(test_cohort, tmp_path, monkeypatch):
    """
    TFN-noG and TFN-B train and select with every graph-only entry point
    patched to raise: GraphEncoder.fit, fit_responses, _forward, encode, and _backward, mark_trained and pool_range;
    CrossAttentionScorer._graph_step and _fill_graph_columns, which the
    multi-head scorer inherits. TFNRecommender still constructs an unused
    GraphEncoder for every configuration; its constructor draws from the
    encoder's own RandomState only, so it is not trapped.
    """
    reached = []

    def trap(owner, name):
        def raiser(*a, **k):
            reached.append(f"{owner.__name__}.{name}")
            raise AssertionError(f"graph code reached: {owner.__name__}.{name}")
        return raiser

    s = gf.split(test_cohort)
    gf.write_logs(str(tmp_path), s["pool"])
    for owner, name in GRAPH_ONLY:
        monkeypatch.setattr(owner, name, trap(owner, name))
    for cfg in (TFNConfig.tfn_no_graph(), TFNConfig.tfn_b()):
        assert not cfg.use_graph
        rec = TFNRecommender(config=cfg, random_seed=42)
        gf.quiet(rec.train, s["all"], str(tmp_path))
        idx = list(range(gf.POOL_SIZE, gf.POOL_SIZE + gf.EVAL_SIZE)) + [0]
        gf.selection_digest(rec, s["eval"] + [s["pool"][0]], idx)
    assert reached == []


def test_scorer_backward_and_multihead_buffer_dtypes():
    """
    _backward(..., return_dR=False) returns the
    same dict type for both scorers; with return_dR it
    returns (grads, dL/dR). On float32 inputs the multi-head scorer's Q_all
    and C_all buffers are float32, batched and single.
    """
    rng = np.random.RandomState(11)
    R = rng.randn(8, RUNNER_CONTEXT_DIM).astype(np.float32)
    P = rng.randn(8, PLAN_DIM).astype(np.float32)
    y = rng.uniform(0, 1, 8).astype(np.float32)
    for cls in (CrossAttentionScorer, MultiheadCrossAttentionScorer):
        s = cls(random_seed=3)
        names = s._all_weight_names() if hasattr(s, "_all_weight_names") else \
            ["W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_h", "b_h", "W_o", "b_o"]
        scores, cache = s._batch_forward(R, P)
        grads = s._backward(scores, y, cache, R, P)
        assert type(grads) is dict and set(grads) == set(names), cls.__name__
        out = s._backward(scores, y, cache, R, P, return_dR=True)
        assert isinstance(out, tuple) and type(out[0]) is dict and out[1].shape == R.shape, cls.__name__
    m = MultiheadCrossAttentionScorer(random_seed=3)
    _, cache = m._batch_forward(R, P)
    assert cache["Q_all"].dtype == np.float32 and cache["C_all"].dtype == np.float32
    _, c1 = m._forward(R[0], P[0])
    assert c1["Q_all"].dtype == np.float32 and c1["C_all"].dtype == np.float32


def test_log_runners_must_be_the_graph_pool(world):
    """
    With the graph block, train() refuses log
    runners that are not graph_pool's runners, for TFN and TFN-no-physio.
    """
    from src.simulation import tfn_no_physio_simulation as nps
    short = world["pool"][1:]                     # a log runner outside the pool
    extra = world["pool"] + [world["eval"][0]]    # a pool runner with no log
    for pool in (short, extra):
        with pytest.raises(ValueError, match="the log runners must be graph_pool"):
            gf.quiet(TFNRecommender(config=TFNConfig.tfn(), random_seed=42).train, world["all"], world["d"],
                     graph_pool=pool)
        with pytest.raises(ValueError, match="the log runners must be graph_pool"):
            gf.quiet(nps.TFNNoPhysioRecommender(random_seed=42).train, world["all"], world["d"], graph_pool=pool)
    # Without the graph block nothing is required of graph_pool
    gf.quiet(TFNRecommender(config=TFNConfig.tfn_no_graph(), random_seed=42).train, world["all"], world["d"],
             graph_pool=short)


# ---------------------------------------------------------------------------
# T10
# ---------------------------------------------------------------------------

def test_mc_passes_do_not_move_graph(world):
    rec = world["rec"]
    enc = rec.graph_encoder
    assert rec.config.use_uncertainty and rec.uq_wrapper is not None
    p = world["eval"][1]
    g0 = enc.encode(p.runner_id)
    arrays = {n: getattr(enc, n).copy() for n in enc.weight_names()}
    calls = []
    fwd = enc._forward
    enc._forward = lambda ids: (calls.append(list(ids)), fwd(ids))[1]
    try:
        for _ in range(3):
            gf.quiet(rec.select_plan, p, gf.candidates(), gf.history_for(gf.POOL_SIZE + 1, p.runner_id), 1.0)
    finally:
        del enc._forward
    assert calls == []   # g is cached: the 50 MC passes per candidate reuse it
    assert np.array_equal(enc.encode(p.runner_id), g0)
    assert all(np.array_equal(arrays[n], getattr(enc, n)) for n in arrays)


# ---------------------------------------------------------------------------
# T11
# ---------------------------------------------------------------------------

def test_query_features_clipped_to_pool_range(world):
    enc = world["rec"].graph_encoder
    p = world["eval"][2]
    far = copy.copy(p)   # attributes set directly: a runner outside the pool's range need not be a valid profile
    far.runner_id = p.runner_id + "-far"
    far.vo2_proxy = float(p.vo2_proxy) * 10.0
    far.weekly_mileage_baseline_mi = -50.0
    other = copy.copy(enc)
    other._register(list(world["all"]) + [far])
    raw = enc._normalize(ge_mod._extract_node_features(far))
    assert raw.max() > 1.0 and raw.min() < 0.0                        # it lies outside the pool's range
    x = other._features[other._runner_index[far.runner_id]]
    assert np.array_equal(x, np.clip(raw, 0.0, 1.0).astype(np.float32))
    # The neighbor search ran on the clipped features
    d2 = ((enc._X_pool.astype(np.float64) - x.astype(np.float64)) ** 2).sum(axis=1)
    assert np.array_equal(other._edges[far.runner_id][0], np.argsort(d2, kind="stable")[:enc.k_neighbors])
    # A pool runner is never its own neighbor
    for r in enc.pool_ids:
        assert enc.pool_ids.index(r) not in set(enc._edges[r][0])


# ---------------------------------------------------------------------------
# T12
# ---------------------------------------------------------------------------

def test_no_forward_only_path(world):
    assert not hasattr(ge_mod, "GATLayer") and not hasattr(ge_mod, "OutputProjection")
    enc = GraphEncoder(random_seed=1)
    calls = []
    fwd = enc._forward
    enc._forward = lambda ids: (calls.append(1), fwd(ids))[1]
    gf.quiet(enc.fit, world["all"], _pool_profiles(world))
    enc.fit_responses(_rows(world))
    assert calls == []                                                # fit computes no embedding
    with pytest.raises(RuntimeError, match="not trained"):
        enc.encode(world["eval"][0].runner_id)
    rec = TFNRecommender(config=TFNConfig.tfn())
    gf.quiet(rec.graph_encoder.fit, world["all"], _pool_profiles(world))
    rec.graph_encoder.fit_responses(_rows(world))
    with pytest.raises(RuntimeError, match="not trained"):
        rec._build_runner_context(world["eval"][0], [], (1, 1))
    with pytest.raises(RuntimeError, match="must be trained"):
        rec.select_plan(world["eval"][0], gf.candidates(), [], 1.0)


# ---------------------------------------------------------------------------
# The empirical-Bayes estimator
# ---------------------------------------------------------------------------

def test_empirical_bayes_recovers_known_variances():
    rng = np.random.RandomState(0)
    a1, a2 = RESPONSE_ACTIVITIES[0], RESPONSE_ACTIVITIES[1]
    sigma2, tau2, n, runners = 0.01, 0.005, 40, 400
    rows = {}
    for j in range(runners):
        mu, delta = rng.uniform(0.4, 0.8), rng.normal(0.0, np.sqrt(tau2))
        # Equal cells with opposite deviations, so ybar_j's own noise is the only distortion of d
        rows[f"r{j}"] = ([(a1, mu + delta + e) for e in rng.normal(0, np.sqrt(sigma2), n)]
                         + [(a2, mu - delta + e) for e in rng.normal(0, np.sqrt(sigma2), n)])
    R, s2w, t2 = empirical_bayes_table(rows, list(rows))
    assert R.shape == (runners, RESPONSE_DIM)
    assert abs(s2w - sigma2) / sigma2 < 0.05
    assert abs(t2 - tau2) / tau2 < 0.15
    # Columns of activities no runner has stay zero
    assert np.all(R[:, 3:] == 0.0)
    # tau2 = 0: every deviation is its activity's mean; a cell with no rows is its activity's mean too
    flat = {"x": [(a1, 0.7), (a1, 0.9), (a2, 0.5), (a2, 0.3)],
            "y": [(a1, 0.9), (a1, 0.7), (a2, 0.3), (a2, 0.5)],
            "z": [(a2, 0.4), (a2, 0.4)]}
    R0, s2w0, t20 = empirical_bayes_table(flat, ["x", "y", "z"])
    assert t20 == 0.0 and s2w0 > 0.0
    assert R0[0, 1] == R0[1, 1] == R0[2, 1]                            # z has no a1 row: d̄_a1
    assert R0[0, 2] == R0[1, 2] == R0[2, 2]
    with pytest.raises(ValueError, match="no training row"):
        empirical_bayes_table(flat, ["x", "absent"])
    with pytest.raises(ValueError, match="two rows"):
        empirical_bayes_table({"x": [(a1, 0.5)], "y": [(a2, 0.6)]}, ["x", "y"])


# ---------------------------------------------------------------------------
# TFN-no-physio, and the product's configuration
# ---------------------------------------------------------------------------

def test_no_physio_trains_the_same_block(world):
    from src.simulation import tfn_no_physio_simulation as nps
    rec = nps.TFNNoPhysioRecommender(random_seed=42)
    enc = rec._graph_encoder
    init = {n: getattr(enc, n).copy() for n in enc.weight_names()}
    with pytest.raises(ValueError, match="graph_pool is required"):
        rec.train(world["all"], world["d"])
    gf.quiet(rec.train, world["all"], world["d"], graph_pool=world["pool"])
    assert enc.is_trained and all(not np.array_equal(init[n], getattr(enc, n)) for n in init)
    assert not set(enc.pool_ids) & set(rec.held_out_runners)
    assert np.all(rec._scorer.ctx_scale[COLS] == 1.0)


def test_product_and_study_configurations_both_train_the_block(world):
    for act in (True, False):   # the product's gate, and the study's
        rec = _train(TFNConfig.tfn(), world["all"], world["pool"], world["d"], load_ratio_rules_act=act)
        init = GraphEncoder(random_seed=42)
        assert rec.graph_encoder.is_trained
        assert all(not np.array_equal(getattr(init, n), getattr(rec.graph_encoder, n))
                   for n in init.weight_names())
        assert rec.graph_encoder.world == run_world.manifest_fields(run_world.DEFAULT)
