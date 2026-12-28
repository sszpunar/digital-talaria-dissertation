"""
The parity set reaches every bound arm's training rows and scoring input.

Bound arms: logreg, xgb, two_tower, sasrec, transformer, and the TFN configurations
with a scorer (here TFNRecommender, which TFN-no-fitness and TFN-no-constraint also use, and
TFN-no-physio's own recommender). The heuristic, the oracle and TFN-B are not bound. On a small log
written by the production training-log generator (three test-cohort runners), for each arm:

- SAME COMPUTATION. The arm's parity columns, the last N_PARITY_FEATURES of its runner-side input,
  equal parity_features.parity_vector(log, week, day) as float32: a training row at its week's read
  day (week, 1), a selection at
  (pool week, 1). Exact everywhere but two_tower's training rows, which are read
  back through the stored normalization and compared to float32 tolerance.
- ONE CALL. pf.parity_vector is called once per training row and once per selection.
- BITE. Perturbing the last entry with load dated before the row's day moves the row's parity
  columns, and so its input.
- TIMING. Perturbing the row's own entry and every later one moves no training row dated on or
  before it, nor any other runner's row. At selection, entries dated on or after the read day,
  appended to the history, move no parity column; logreg, xgb and two_tower read nothing else from
  the history, so their whole input is invariant. (TFN's Banister state and the sequence arms' tokens
  read the history list by design; the simulations pass only entries before the week.)

Models are stubbed or never fitted. Nothing here trains an arm, scores an outcome or reads a limb.
"""
from __future__ import annotations

import dataclasses
import importlib
import types

import numpy as np
import pytest
import tensorflow as tf

from src.data_gen import parity_features as pf
from src.data_gen.parity_features import MISSED_STATUSES
from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.training_load import executed_load
from tests import leak_harness as LH
from tests.tfn import graph_fixture as gf

N = pf.N_PARITY_FEATURES
WEEK = LH.READ_WEEK
ARMS = ["logreg", "xgb", "two_tower", "sasrec", "transformer", "TFN", "TFN-no-physio"]
SEQ = {"sasrec": ("src.models.sasrec.sasrec_recommender", "SASRecRecommender"),
       "transformer": ("src.models.transformer.transformer_recommender", "TransformerRecommender")}


# ------------------------------------------------------------------ the log and its perturbations
@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = list(test_cohort[:3])
    H = LH.gen_logs(P, str(tmp_path_factory.mktemp("parity_wiring_H")))
    return types.SimpleNamespace(P=P, H=H, tmp=tmp_path_factory)


def _day(e) -> int:
    return pf.day_index(e.week_number, e.day_number)


def _load(e) -> float:
    return float(executed_load(e.prescribed_activity_type, e.actual_distance_mi, e.actual_rpe_reported,
                               e.actual_duration_min))


def _bump_earlier(entries, week, day):
    """The last entry with load dated before (week, day), its executed duration doubled."""
    d = pf.day_index(week, day)
    loaded = [i for i, e in enumerate(entries) if _day(e) < d and _load(e) > 0.0]
    assert loaded and d - _day(entries[loaded[-1]]) <= 7, "no entry with load in the 7 days before the row"
    i = loaded[-1]
    out = list(entries)
    out[i] = dataclasses.replace(out[i], actual_duration_min=out[i].actual_duration_min * 2.0)
    return out


def _perturb(e):
    # A "skipped" entry is no training row, so the status flips between the executed statuses instead; every
    # executed field still changes.
    return dataclasses.replace(
        e, actual_duration_min=e.actual_duration_min * 2.0 + 10.0, actual_distance_mi=e.actual_distance_mi + 1.0,
        actual_rpe_reported=min(10, e.actual_rpe_reported + 2),
        adherence_status="partial" if e.adherence_status == "full" else "full", adherence_score=0.0)


def _bump_later(entries, week, day):
    """The entry dated (week, day) and every later one, every executed field changed."""
    d = pf.day_index(week, day)
    return [_perturb(e) if _day(e) >= d else e for e in entries]


def _expected(entries, week, day):
    # Every plan-maker, trainer and selector alike, reads the view of the log.
    return pf.parity_vector(pf.observed(entries), week, day).astype(np.float32)


def _write(world, H) -> str:
    d = str(world.tmp.mktemp("parity_wiring_rows"))
    store = LogStore(log_dir=d)
    for rid in H:
        store.append_many(list(H[rid]))
    return d


# ------------------------------------------------------------------ training rows, per arm
def _keys(d, chronological):
    out = []
    for rid, es in LogStore(log_dir=d).load_all_runners().items():
        es = sorted(es, key=lambda e: (e.week_number, e.day_number)) if chronological else es
        # Missed entries are no training row.
        out += [(rid, e.week_number, e.day_number) for e in es
                if e.prescribed_activity_type != "rest" and e.adherence_status not in MISSED_STATUSES]
    assert len(set(out)) == len(out), "two entries on one runner-day"
    return out


def _flat(X, d, chronological=False):
    keys = _keys(d, chronological)
    assert len(keys) == len(X)
    return {k: (np.asarray(x), np.asarray(x)[-N:]) for k, x in zip(keys, X)}


def _identity_stats():
    from src.models.transformer import sequence_encoder as se
    return {"mean": np.zeros(se.TOKEN_DIM), "sd": np.ones(se.TOKEN_DIM), "zero_variance": [],
            "history_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)},   # no bound, stated
            "candidate_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}}


def _train(arm, P, d, mp):
    if arm == "logreg":
        from src.models.logreg import logreg_recommender as lr
        return _flat(lr.build_training_data(P, d)[0], d)
    if arm == "xgb":
        from src.models.xgb import xgb_recommender as xr
        return _flat(xr.build_training_data(P, d)[0], d)
    if arm == "two_tower":
        from src.training import two_tower_pretrain as ttp
        st = {}
        with LH.patched(ttp, "TRAINING_DIR", d), LH.quiet(), LH.without_constant_column_check():   # a small fixture; the constant-column check is pinned elsewhere
            r_cont = ttp._build_numpy_dataset(P, stats=st)[0]
        # The round trip's float32 rounding
        # at each column's own scale, for _equal (the decayed sums reach 1e7, where one float32 step is 1.0).
        _TT_ATOL[:] = [1e-3 + 4 * np.finfo(np.float32).eps * (np.abs(st["runner_mean"].astype(np.float64))
                                                               + st["runner_std"].astype(np.float64))]
        return _flat(r_cont * (st["runner_std"] + 1e-8) + st["runner_mean"], d)   # the rows before normalization
    if arm in SEQ:
        m = importlib.import_module(SEQ[arm][0])
        seqs, masks, _, _ = m.build_training_data(P, d, _identity_stats())   # + runner ids
        keys = _keys(d, chronological=True)
        assert len(keys) == len(seqs)
        rows = {}
        for k, s, msk in zip(keys, seqs, masks):
            real = s[msk][:, -N:]
            assert (real == real[-1]).all(), f"{arm}: a token of the row carries other parity features"
            rows[k] = (np.concatenate([s.ravel(), msk.astype(np.float32)]), s[-1, -N:])
        return rows
    cap = {}
    stub = lambda R, P_, y, groups=None, held_out=None, graph=None: cap.setdefault("R", np.array(R))   # noqa: E731
    if arm == "TFN":
        from src.models.tfn import tfn_recommender as tfr
        t = tfr.TFNRecommender(config=tfr.TFNConfig(use_graph=False, use_uncertainty=False), random_seed=42)
        t.scorer.train = stub
        with LH.quiet():
            t.train(P, d)
    else:
        from src.simulation import tfn_no_physio_simulation as npm
        r = npm.TFNNoPhysioRecommender()
        r._graph_encoder.fit = lambda *a, **k: None
        r._graph_encoder.fit_responses = lambda *a, **k: None   # the graph is not this test's
        r._scorer.train = stub
        mp.setattr(npm, "MCDropoutWrapper", lambda *a, **k: None)
        with LH.quiet():
            r.train(P, d, graph_pool=list(P))   # required with the graph block
    return _flat(cap["R"], d)


# The last two_tower training's per-column tolerance (set by _train)
_TT_ATOL: list = []


def _equal(arm, a, b):
    if arm == "two_tower":
        # Per column, 1e-3 plus four float32
        # steps of the column's mean and SD (a row or its parity block: the last len(a) columns).
        return bool(np.allclose(a, b, rtol=1e-5, atol=_TT_ATOL[-1][-len(a):]))
    return bool(np.array_equal(a, b))


def _row_key(world):
    rid = world.P[0].runner_id
    # The row is the week's first non-rest day that executed (a missed day is no training row).
    e = next(e for e in world.H[rid] if e.week_number == WEEK and e.prescribed_activity_type != "rest"
             and e.adherence_status not in MISSED_STATUSES)
    return rid, e.week_number, e.day_number


@pytest.mark.parametrize("arm", ARMS)
def test_training_rows_carry_the_parity_set_at_their_weeks_read_day(world, arm, monkeypatch):
    calls = []
    real = pf.parity_vector
    monkeypatch.setattr(pf, "parity_vector", lambda *a, **k: calls.append(1) or real(*a, **k))
    rows = _train(arm, world.P, _write(world, world.H), monkeypatch)
    assert len(calls) == len(rows), f"{arm}: {len(calls)} parity calls for {len(rows)} training rows"
    for (rid, w, d), (_, block) in rows.items():
        assert _equal(arm, block, _expected(world.H[rid], w, 1)), f"{arm}: row {(rid, w, d)}"


@pytest.mark.parametrize("arm", ARMS)
def test_training_rows_bite_on_earlier_entries_and_never_read_later_ones(world, arm, monkeypatch):
    rid, w, d = k = _row_key(world)
    base = _train(arm, world.P, _write(world, world.H), monkeypatch)

    early = _train(arm, world.P, _write(world, {**world.H, rid: _bump_earlier(world.H[rid], w, d)}), monkeypatch)
    assert not _equal(arm, early[k][1], base[k][1]), f"{arm}: an earlier entry does not move the row's parity"
    assert not _equal(arm, early[k][0], base[k][0]), f"{arm}: an earlier entry does not move the row"

    late = _train(arm, world.P, _write(world, {**world.H, rid: _bump_later(world.H[rid], w, d)}), monkeypatch)
    cut = pf.day_index(w, d)
    checked = [j for j in base if j[0] != rid or pf.day_index(j[1], j[2]) <= cut]
    assert k in checked and len(checked) > len(base) // 2
    moved = [j for j in checked if not _equal(arm, late[j][0], base[j][0])]
    assert not moved, f"{arm}: entries dated on or after {(w, d)} move {len(moved)} rows dated before them"


# ------------------------------------------------------------------ scoring input, per arm
def _pool(p):
    return [c for c in build_plan_catalog(WEEK, MARATHON_PHASE_SCHEDULE[WEEK], p)
            if c["prescribed_activity_type"] != "rest"]


def _score(arm, p, hist, pool, mp):
    """(the arm's runner-side input, every parity block it carries) at one selection."""
    cap = []
    if arm in ("logreg", "xgb"):
        if arm == "logreg":
            from src.models.logreg import logreg_recommender as lr
            r = lr.LogRegRecommender()
            r.pipeline = types.SimpleNamespace(classes_=[0, 1], predict_proba=lambda X: (
                cap.append(np.array(X)), np.full((len(X), 2), 0.5))[1])
        else:
            from src.models.xgb import xgb_recommender as xr
            r = xr.XGBRecommender()
            r.model = types.SimpleNamespace(predict=lambda X, *a, **k: (cap.append(np.array(X)), np.zeros(len(X)))[1])
        r._trained = True
        r.input_range = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}   # no bound, stated, for the stand-in model
        r.select_plan(p, pool, hist)
        return cap[-1], cap[-1][:, -N:]
    if arm == "two_tower":
        from src.models.two_tower.runner_tower import N_RUNNER_CONTINUOUS
        from src.simulation import two_tower_simulation as tts
        sim = object.__new__(tts.TwoTowerSimulation)
        sim.normalization = {"runner_mean": np.zeros(N_RUNNER_CONTINUOUS, np.float32),
                             "runner_std": np.ones(N_RUNNER_CONTINUOUS, np.float32),
                             "plan_mean": np.zeros(3, np.float32), "plan_std": np.ones(3, np.float32),
                             # no bound, stated
                             "runner_lo": np.full(N_RUNNER_CONTINUOUS - N, -np.inf),
                             "runner_hi": np.full(N_RUNNER_CONTINUOUS - N, np.inf),
                             "plan_lo": np.full(3, -np.inf), "plan_hi": np.full(3, np.inf),
                             # no column flagged, stated
                             "runner_nzv": np.zeros(N_RUNNER_CONTINUOUS, np.float32),
                             "plan_nzv": np.zeros(3, np.float32)}
        sim._runner_forward, sim._plan_forward, sim._runner_embs, sim._plan_embs = "R", "P", {}, {}

        def emb(forward, cache, tensors):
            if forward == "R":
                cap.append(tensors[0].numpy())
            return tf.ones((1, 4))
        mp.setattr(tts, "_embedding", emb)
        sim._select_plan(p, pool, hist)
        return cap[-1], cap[-1][:, -N:]
    if arm in SEQ:
        m = importlib.import_module(SEQ[arm][0])
        r = getattr(m, SEQ[arm][1])()
        r._trained, r.model, r.normalization = True, object(), _identity_stats()
        r._forward = lambda seq, mask: (cap.append((seq.numpy()[0], mask.numpy()[0])), tf.constant([[0.0]]))[1]
        r.select_plan(p, pool, hist, 1.0, 0.0)
        return np.stack([s for s, _ in cap]), np.concatenate([s[msk][:, -N:] for s, msk in cap])

    def stub(rc, pf_, *a, **k):
        cap.append(np.array(rc))
        return types.SimpleNamespace(mean_score=0.0)
    if arm == "TFN":
        from src.models.tfn import tfn_recommender as tfr
        t = tfr.TFNRecommender(config=tfr.TFNConfig.tfn_no_safety(), random_seed=42)
        t._trained = True
        t.uq_wrapper = types.SimpleNamespace(predict_with_uncertainty=stub)
        t._profile_features = {p.runner_id: np.zeros(tfr.PROFILE_FEATURE_DIM, np.float32)}   # the zero block; a missing one raises
        gf.zero_graph(t.graph_encoder, [p.runner_id])   # as the unfitted encoder gives
        t.select_plan(p, pool, log_history=hist, prev_adherence=1.0)
    else:
        from src.simulation import tfn_no_physio_simulation as npm
        r = npm.TFNNoPhysioRecommender()
        r._trained = True
        r._uq_wrapper = types.SimpleNamespace(predict_with_uncertainty=stub)
        r._profile_features = {p.runner_id: np.zeros(npm.PROFILE_FEATURE_DIM, np.float32)}   # the zero block; a missing one raises
        gf.zero_graph(r._graph_encoder, [p.runner_id])   # as the unfitted encoder gives
        r.select_plan(p, pool, hist, 1.0)
    x = np.stack(cap)
    return x, x[:, -N:]


def _scoring_case(world, i=0):
    p = world.P[i]
    # The selector is handed the view, as every driver hands it.
    hist = pf.observed(LH.history(world.H, p.runner_id, WEEK))
    return p, hist, _pool(p)


@pytest.mark.parametrize("arm", ARMS)
def test_scoring_input_carries_the_parity_set_at_the_pools_read_day(world, arm, monkeypatch):
    for i in range(len(world.P)):
        p, hist, pool = _scoring_case(world, i)
        calls = []
        real = pf.parity_vector
        monkeypatch.setattr(pf, "parity_vector", lambda *a, **k: calls.append(a[1:]) or real(*a, **k))
        _, blocks = _score(arm, p, hist, pool, monkeypatch)
        monkeypatch.setattr(pf, "parity_vector", real)
        assert calls == [(WEEK, 1)], f"{arm}: parity calls {calls} at one selection"
        assert len(blocks) and (blocks == _expected(hist, WEEK, 1)).all(), f"{arm}: runner {p.runner_id}"


@pytest.mark.parametrize("arm", ARMS)
def test_scoring_input_bites_on_earlier_entries_and_never_reads_later_ones(world, arm, monkeypatch):
    p, hist, pool = _scoring_case(world)
    x0, b0 = _score(arm, p, hist, pool, monkeypatch)
    x1, b1 = _score(arm, p, _bump_earlier(hist, WEEK, 1), pool, monkeypatch)
    assert not np.array_equal(b1, b0) and not np.array_equal(x1, x0), f"{arm}: an earlier entry does not bite"

    # weeks WEEK and WEEK + 1 only: a longer history leaves the sequence arms no slot for the candidate
    future = [_perturb(e) for e in world.H[p.runner_id] if e.week_number in (WEEK, WEEK + 1)]
    assert future
    x2, b2 = _score(arm, p, hist + future, pool, monkeypatch)
    assert (b2 == _expected(hist, WEEK, 1)).all(), f"{arm}: an entry dated on or after the read day moves parity"
    if arm in ("logreg", "xgb", "two_tower"):
        assert np.array_equal(x2, x0), f"{arm}: a later entry moves the scoring input"


def test_one_computation_across_every_arm(world, monkeypatch):
    p, hist, pool = _scoring_case(world, 1)
    want = _expected(hist, WEEK, 1)
    got = {arm: _score(arm, p, hist, pool, monkeypatch)[1] for arm in ARMS}
    assert all((b == want).all() for b in got.values()), {a: b[0].tolist() for a, b in got.items()}


def test_every_tfn_configuration_builds_the_parity_set_into_its_context(world):
    from src.models.tfn import tfn_recommender as tfr
    from src.models.tfn.cross_attention_scorer import RUNNER_CONTEXT_DIM
    p, hist, _ = _scoring_case(world)
    want = _expected(hist, WEEK, 1)
    for config in tfr.ALL_CONFIGS:
        rec = tfr.TFNRecommender(config=config, random_seed=42)
        rec._profile_features = {p.runner_id: np.zeros(tfr.PROFILE_FEATURE_DIM, np.float32)}   # the zero block; a missing one raises
        gf.zero_graph(rec.graph_encoder, [p.runner_id])   # as the unfitted encoder gives
        ctx = rec._build_runner_context(p, hist, (WEEK, 1))
        assert ctx.shape == (RUNNER_CONTEXT_DIM,) and np.array_equal(ctx[-N:], want), config.label


# ------------------------------------------------------------------ the entry point
def test_parity_vector_is_parity_features_and_the_pool_read_day_is_one_week(world):
    hist = LH.history(world.H, world.P[0].runner_id, WEEK)
    assert np.array_equal(pf.parity_vector(hist, WEEK, 3), pf.parity_features(hist, WEEK, 3).as_array())
    assert pf.N_PARITY_FEATURES == len(pf.FEATURE_NAMES) == 488
    pool = _pool(world.P[0])
    assert pf.pool_read_day(pool) == (WEEK, 1)
    with pytest.raises(ValueError, match="exactly one week_number"):
        pf.pool_read_day(pool + [{**pool[0], "week_number": WEEK + 1}])
    with pytest.raises(ValueError, match="exactly one week_number"):
        pf.pool_read_day([])
