"""
test_input_range.py
------------------------
Every learned arm reads its pre-plan inputs (the runner's description and the candidate plan) only within the range of the
rows it fits its statistics on; the inputs it builds from its own running history are not bounded; two_tower passes
through unscaled a column it standardizes that is constant over its fit rows (the acceptance is pinned in
tests/test_constant_columns.py).

Per arm, where the arm's code changed (the TFN scorer, single- and multi-head; sasrec and transformer through the
shared sequence encoder; two_tower):
- an out-of-range pre-plan input reaches the model exactly as its boundary value does;
- history-built columns are not bounded;
- validation rows are bounded as selection rows are;
- the range is saved and loaded with the model, and a model saved without one is refused.
For sasrec and transformer, the candidate token's range is the training candidate tokens', and its day field
stays 0. For logreg and xgb, where the clip is implemented so that the rule is one rule though it is expected to
change no pick: xgb's predictions, and logreg's picks except at ties of predict_proba, are unchanged on a toy. The
in-range path is pinned to the unclipped formula.
"""

import copy
import json

import numpy as np
import pytest

from src.data_gen.validation_runners import validation_runners
from src.models import input_range as ir
from tests import leak_harness as LH

N_RUNNERS = 13     # 11 fit runners and 2 held out: no two_tower column is constant over them


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    training, evaluation = build_training_split(test_cohort)
    P = copy.deepcopy(list(training[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("input_range_logs"))
    with LH.quiet():
        LH.gen_logs(P, d)
    held = validation_runners(p.runner_id for p in P)
    return {"P": P, "d": d, "held": held, "E": copy.deepcopy(list(evaluation[:6]))}


# ---------------------------------------------------------------------------- the shared helper

def test_clip_bounds_only_the_named_columns_and_keeps_the_dtype():
    rows = np.array([[0.0, 10.0, 5.0], [1.0, 20.0, 6.0]], dtype=np.float32)
    rng = ir.fit_range(rows, [0, 1])
    x = np.array([[-3.0, 99.0, 1e6]], dtype=np.float32)
    out = ir.clip(x, rng)
    assert out.dtype == np.float32 and out.tolist() == [[0.0, 20.0, 1e6]]
    assert x.tolist() == [[-3.0, 99.0, 1e6]], "clip changed its input"


def test_the_rows_a_range_is_fitted_on_are_unchanged_by_it():
    rows = np.random.default_rng(0).normal(size=(500, 7)).astype(np.float32)
    assert ir.clip(rows, ir.fit_range(rows, range(7))).tobytes() == rows.tobytes()


def test_the_constant_column_check_tests_constancy_not_the_sd():
    rows = np.random.default_rng(1).normal(size=(40, 3)).astype(np.float32)
    rows[:, 1] = np.float32(0.3)
    assert rows.std(axis=0)[1] != 0.0, (
        "the float32 SD along axis 0 of a nonzero constant is not 0 (the trap)")
    assert ir.constant_columns(rows, "toy").tolist() == [1]
    rows[0, 1] = 0.31
    assert ir.constant_columns(rows, "toy").tolist() == []


def test_a_saved_range_round_trips_and_a_missing_one_is_refused():
    rng = ir.fit_range(np.array([[0.1, 2.0], [0.7, 3.0]], dtype=np.float32), [0, 1])
    back = ir.from_json(json.loads(json.dumps(ir.to_json(rng))), "toy")
    assert all(np.array_equal(back[k], rng[k]) for k in ("columns", "lo", "hi"))
    with pytest.raises(ValueError, match="training range"):
        ir.from_json(None, "toy")


# ---------------------------------------------------------------------------- the TFN scorer

def _scorer_rows(n=120, seed=1):
    from src.models.tfn import cross_attention_scorer as cas
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(n, cas.RUNNER_CONTEXT_DIM)).astype(np.float32)
    P = rng.normal(size=(n, cas.PLAN_DIM)).astype(np.float32)
    y = rng.uniform(size=n).astype(np.float32)
    g = np.array([f"r{i % 6}" for i in range(n)])
    return R, P, y, g


def _scorer(cls_name):
    from src.models.tfn import cross_attention_scorer as cas
    from src.models.tfn import multihead_scorer as mh
    return {"single_head": cas.CrossAttentionScorer, "multi_head": mh.MultiheadCrossAttentionScorer}[cls_name]


SCORERS = pytest.mark.parametrize("cls_name", ["single_head", "multi_head"])


def _trained(cls_name, monkeypatch, R=None, P=None):
    from src.models.tfn import cross_attention_scorer as cas
    monkeypatch.setattr(cas, "MAX_EPOCHS", 3)
    R0, P0, y, g = _scorer_rows()
    s = _scorer(cls_name)(random_seed=3)
    with LH.quiet():
        s.train(R0 if R is None else R, P0 if P is None else P, y, groups=g, held_out={"r5"})
    return s


def test_the_tfn_layout_bounds_the_graph_and_profile_columns_only():
    from src.models.tfn import cross_attention_scorer as cas
    from src.models.tfn import tfn_recommender as tfr
    from src.data_gen import parity_features as pf
    first_parity = cas.RUNNER_CONTEXT_DIM - pf.N_PARITY_FEATURES
    assert cas.BOUNDED_CONTEXT_COLUMNS == tuple(range(3, first_parity))
    assert 3 + tfr.GRAPH_OUT_DIM + tfr.PROFILE_FEATURE_DIM == first_parity, "Banister 3, graph, profile, parity"


@SCORERS
def test_an_out_of_range_tfn_input_scores_as_its_boundary(cls_name, monkeypatch):
    s = _trained(cls_name, monkeypatch)
    R, P, _, _ = _scorer_rows()
    j = list(s.ctx_bound_columns).index(25)
    x, xb = R[0].copy(), R[0].copy()
    x[25], xb[25] = s.ctx_hi[j] + 50.0, s.ctx_hi[j]
    assert s.score(x, P[0]) == s.score(xb, P[0])
    p, pb = P[0].copy(), P[0].copy()
    p[0], pb[0] = s.plan_lo[0] - 50.0, s.plan_lo[0]
    assert s.score(R[0], p) == s.score(R[0], pb)


@SCORERS
def test_the_tfn_history_built_columns_are_not_bounded(cls_name, monkeypatch):
    s = _trained(cls_name, monkeypatch)
    # The profile block is 26 wide, so parity starts at 61.
    assert not {0, 1, 2, 61, 62, 63, 64, 65, 66, 67} & set(int(c) for c in s.ctx_bound_columns)
    R, P, _, _ = _scorer_rows()
    for col in (0, 62):                                        # Banister fitness, a parity feature
        x = R[0].copy(); x[col] = 1e3
        assert s._standardize(x, P[0])[0][col] != s._standardize(R[0], P[0])[0][col]


@SCORERS
def test_the_tfn_in_range_path_is_the_earlier_formula(cls_name, monkeypatch):
    s = _trained(cls_name, monkeypatch)
    R, P, _, g = _scorer_rows()
    tr = g != "r5"
    z_r, z_p = s._standardize(R[tr], P[tr])
    assert z_r.tobytes() == ((R[tr] - s.ctx_mean) * s.ctx_scale).astype(np.float32).tobytes()
    assert z_p.tobytes() == ((P[tr] - s.plan_mean) * s.plan_scale).astype(np.float32).tobytes()


@SCORERS
def test_the_tfn_validation_rows_are_bounded_as_selection_rows_are(cls_name, monkeypatch):
    R, P, _, g = _scorer_rows()
    val = g == "r5"
    far, edge = R.copy(), R.copy()
    far[val, 25] = 1e3
    edge[val, 25] = R[~val, 25].max()
    a, b = _trained(cls_name, monkeypatch, R=far), _trained(cls_name, monkeypatch, R=edge)
    assert a._history["val_loss"] == b._history["val_loss"]
    assert all(np.array_equal(a._snapshot_weights()[k], b._snapshot_weights()[k]) for k in a._snapshot_weights())


@SCORERS
def test_the_tfn_range_persists_and_a_scorer_saved_without_one_is_refused(cls_name, monkeypatch, tmp_path):
    from src.models.tfn import cross_attention_scorer as cas
    s = _trained(cls_name, monkeypatch)
    path = str(tmp_path / "s.npz")
    with LH.quiet():
        s.save(path)
        t = _scorer(cls_name)(random_seed=9)
        t.load(path)
    for name in cas.RANGE_NAMES:
        assert np.array_equal(getattr(t, name), getattr(s, name)), name
    R, P, _, _ = _scorer_rows()
    x = R[1].copy(); x[30] = 1e4
    assert t.score(x, P[1]) == s.score(x, P[1])
    with np.load(path) as data:
        old = {k: data[k] for k in data.files if k not in cas.RANGE_NAMES}
    np.savez(str(tmp_path / "old.npz"), **old)
    with pytest.raises(ValueError, match="training range"), LH.quiet():
        _scorer(cls_name)(random_seed=9).load(str(tmp_path / "old.npz"))


# ---------------------------------------------------------------------------- sasrec and transformer (the shared encoder)

@pytest.fixture(scope="module")
def seq_world(world):
    """corpus_statistics, and the raw candidate tokens sasrec's build_training_data passes to normalize_token."""
    from src.models.sasrec import sasrec_recommender as sas
    from src.models.transformer import sequence_encoder as se
    with LH.quiet():
        stats = se.corpus_statistics(world["P"], world["d"])
    raw = []
    real = sas.normalize_token

    def spy(token, st):
        raw.append(np.asarray(token, dtype=np.float64).copy())
        return real(token, st)
    with LH.patched(sas, "normalize_token", spy), LH.quiet():
        seqs, masks, targets, rids = sas.build_training_data(world["P"], world["d"], stats)
    return {"stats": stats, "raw": np.stack(raw), "rids": np.asarray(rids), "seqs": seqs}


def test_the_candidate_range_is_the_training_candidate_tokens(world, seq_world):
    from src.models.transformer import sequence_encoder as se
    st, raw, rids = seq_world["stats"], seq_world["raw"], seq_world["rids"]
    fit = ~np.isin(rids, sorted(world["held"]))
    cols = list(se.CANDIDATE_BOUNDED_COLUMNS)
    assert st["candidate_range"]["columns"].tolist() == cols
    assert np.array_equal(st["candidate_range"]["lo"], raw[fit][:, cols].min(axis=0))
    assert np.array_equal(st["candidate_range"]["hi"], raw[fit][:, cols].max(axis=0))
    fit_runners = [p for p in world["P"] if p.runner_id not in world["held"]]
    rv = np.stack([se._runner_feature_vector(p) for p in fit_runners]).astype(np.float64)
    assert st["history_range"]["columns"].tolist() == list(se.HISTORY_BOUNDED_COLUMNS)
    assert np.array_equal(st["history_range"]["lo"], rv.min(axis=0))
    assert np.array_equal(st["history_range"]["hi"], rv.max(axis=0))


def test_the_candidate_slot_day_field_stays_0(world, seq_world):
    from src.models.transformer import sequence_encoder as se
    st = seq_world["stats"]
    day = se.N_RUNNER_FEATURES + 1
    j = list(se.CANDIDATE_BOUNDED_COLUMNS).index(day)
    assert st["candidate_range"]["lo"][j] == 0.0 == st["candidate_range"]["hi"][j]
    assert day not in se.HISTORY_BOUNDED_COLUMNS
    tok = se.encode_candidate(world["E"][0], {**_a_candidate(world["E"][0])}, 0.9, 5.0, np.zeros(se.N_PARITY_FEATURES))
    z = se.normalize_token(tok, st).numpy()
    # The corpus is the view, so the standardized value is not exact in float32. normalize_token returns float32, so
    # the comparison is made at that dtype; it is still exact.
    assert z[day] == np.float32(se._standardize(np.asarray(tok), st)[day]), "the clip moved the candidate's day field"


def _a_candidate(profile, week=3):
    from src.data_gen import plan_catalog as pc
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE as sched
    return next(c for c in pc.build_plan_catalog(week, sched[week], profile) if c["prescribed_activity_type"] != "rest")


def test_an_out_of_range_sequence_input_reaches_the_model_as_its_boundary(world, seq_world):
    from src.models.transformer import sequence_encoder as se
    st = seq_world["stats"]
    p = world["E"][0]
    tok = np.asarray(se.encode_candidate(p, _a_candidate(p), 0.9, 5.0, np.zeros(se.N_PARITY_FEATURES)))
    cr = st["candidate_range"]
    rpe = se.N_RUNNER_FEATURES + 4
    j = list(cr["columns"]).index(rpe)
    far, edge = tok.copy(), tok.copy()
    far[rpe], edge[rpe] = cr["hi"][j] + 7.0, cr["hi"][j]
    far[0], edge[0] = cr["lo"][0] - 30.0, cr["lo"][0]
    assert np.array_equal(se.normalize_token(far, st).numpy(), se.normalize_token(edge, st).numpy())
    seq, mask = se.encode_history(world["P"][0], [], np.zeros(se.N_PARITY_FEATURES))
    seq = np.asarray(seq).copy(); mask = np.asarray(mask).copy()
    seq[-1] = tok; mask[-1] = True
    hr = st["history_range"]
    s_far, s_edge = seq.copy(), seq.copy()
    s_far[-1, 0], s_edge[-1, 0] = hr["hi"][0] + 30.0, hr["hi"][0]
    assert np.array_equal(se.normalize_sequence(s_far, mask, st).numpy(), se.normalize_sequence(s_edge, mask, st).numpy())


def test_the_sequence_history_built_columns_are_not_bounded(world, seq_world):
    from src.models.transformer import sequence_encoder as se
    st = seq_world["stats"]
    tok = np.zeros(se.TOKEN_DIM, dtype=np.float32)
    free = [se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES, se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES + 1] + \
        list(range(se.PARITY_COLUMNS.start, se.TOKEN_DIM))                # last adherence, last distance, parity
    tok[free] = 1e4
    assert np.array_equal(ir.clip(tok, st["candidate_range"])[free], tok[free])
    hist_free = list(range(se.N_RUNNER_FEATURES, se.TOKEN_DIM))           # a history token's plan, adherence, parity
    assert np.array_equal(ir.clip(tok, st["history_range"])[hist_free], tok[hist_free])


def test_the_sequence_validation_rows_are_bounded(world, seq_world):
    from src.models.transformer import sequence_encoder as se
    st, raw, rids = seq_world["stats"], seq_world["raw"], seq_world["rids"]
    val = np.isin(rids, sorted(world["held"]))
    cr = st["candidate_range"]; cols = list(cr["columns"])
    outside = (raw[val][:, cols] < cr["lo"]) | (raw[val][:, cols] > cr["hi"])
    assert outside.any(), "no held-out candidate is outside the range: the test would not bite"
    z = seq_world["seqs"][val][:, -1, :].astype(np.float64)             # the candidate slot, as the model reads it
    mean, sd = np.asarray(st["mean"])[cols], np.asarray(st["sd"])[cols]
    live = sd > 0
    z_lo, z_hi = (cr["lo"] - mean) / np.where(live, sd, 1.0), (cr["hi"] - mean) / np.where(live, sd, 1.0)
    zz = z[:, cols][:, live]
    assert np.all(zz >= np.float32(z_lo[live]) - 1e-6) and np.all(zz <= np.float32(z_hi[live]) + 1e-6)


def test_the_sequence_range_persists_and_statistics_without_one_are_refused(seq_world, tmp_path):
    from src.models.transformer import sequence_encoder as se
    st = seq_world["stats"]
    path = str(tmp_path / "n.json")
    se.save_normalization(st, path)
    back = se.load_normalization(path)
    for key in ("history_range", "candidate_range"):
        assert all(np.array_equal(back[key][k], st[key][k]) for k in ("columns", "lo", "hi")), key
    d = json.loads(open(path, encoding="utf-8").read())
    del d["candidate_range"]
    open(path, "w", encoding="utf-8").write(json.dumps(d))
    with pytest.raises(ValueError, match="training range"):
        se.load_normalization(path)
    with pytest.raises(ValueError, match="training range"):
        se.normalize_token(np.zeros(se.TOKEN_DIM, np.float32), {k: v for k, v in st.items() if k != "candidate_range"})


# ---------------------------------------------------------------------------- two_tower

@pytest.fixture(scope="module")
def tt_world(world):
    from src.training import two_tower_pretrain as ttp
    stats = {}
    with LH.patched(ttp, "TRAINING_DIR", world["d"]), LH.quiet():
        out = ttp._build_numpy_dataset(world["P"], stats=stats, held_out=world["held"])
    return {"stats": stats, "out": out}


def _stats4(stats, side):
    return (stats[f"{side}_mean"], stats[f"{side}_std"], stats[f"{side}_lo"], stats[f"{side}_hi"])


def test_an_out_of_range_two_tower_input_reaches_the_towers_as_its_boundary(world, tt_world, monkeypatch):
    from src.models.two_tower import runner_tower as rt
    from src.models.two_tower import plan_tower as pt
    from src.data_gen import parity_features as pf
    st = tt_world["stats"]
    p = world["E"][0]
    base = rt.extract_continuous_features(p)
    far, edge = base.copy(), base.copy()
    far[1], edge[1] = st["runner_hi"][1] + 20.0, st["runner_hi"][1]            # height_in
    par = np.zeros((1, pf.N_PARITY_FEATURES))
    out = {}
    for name, vec in (("far", far), ("edge", edge)):
        monkeypatch.setattr(rt, "extract_continuous_features", lambda _p, v=vec: v)
        out[name] = rt.profiles_to_tensors([p], par, stats=_stats4(st, "runner"))[0].numpy()
    assert np.array_equal(out["far"], out["edge"])
    plan = dict(_a_candidate(p))
    pf_, pe = dict(plan), dict(plan)
    pf_["prescribed_weekly_volume_mi"] = float(st["plan_hi"][1]) + 40.0
    pe["prescribed_weekly_volume_mi"] = float(st["plan_hi"][1])
    a = pt.plan_dict_to_tensors([pf_], stats=_stats4(st, "plan"))[0].numpy()
    b = pt.plan_dict_to_tensors([pe], stats=_stats4(st, "plan"))[0].numpy()
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="training range"):
        pt.plan_dict_to_tensors([pe], stats=(st["plan_mean"], st["plan_std"]))
    with pytest.raises(ValueError, match="training range"):
        rt.profiles_to_tensors([p], par, stats=(st["runner_mean"], st["runner_std"]))


def test_the_two_tower_parity_features_are_not_bounded(world, tt_world):
    from src.models.two_tower import runner_tower as rt
    from src.data_gen import parity_features as pf
    st = tt_world["stats"]
    assert len(st["runner_lo"]) == rt.N_CONTINUOUS_FEATURES == rt.N_RUNNER_CONTINUOUS - pf.N_PARITY_FEATURES
    p = world["E"][0]
    big = np.full((1, pf.N_PARITY_FEATURES), 1e4)
    got = rt.profiles_to_tensors([p], big, stats=_stats4(st, "runner"))[0].numpy()[0, rt.N_CONTINUOUS_FEATURES:]
    want = ((big[0].astype(np.float32) - st["runner_mean"][rt.N_CONTINUOUS_FEATURES:])
            / (st["runner_std"][rt.N_CONTINUOUS_FEATURES:] + 1e-8)).astype(np.float32)
    assert np.array_equal(got, want)


def test_the_two_tower_validation_rows_are_bounded(world, tt_world):
    from src.models.two_tower import runner_tower as rt
    st, out = tt_world["stats"], tt_world["out"]
    rids = out[6]   # the builder returns 7 arrays
    val = np.isin(rids, sorted(world["held"]))
    pm = {p.runner_id: p for p in world["P"]}
    raw = np.stack([rt.extract_continuous_features(pm[r]) for r in rids[val]]).astype(np.float64)
    assert ((raw < st["runner_lo"]) | (raw > st["runner_hi"])).any(), "no held-out value outside: would not bite"
    n = rt.N_CONTINUOUS_FEATURES
    z = out[0][val][:, :n].astype(np.float64)
    lo = (st["runner_lo"] - st["runner_mean"][:n]) / (st["runner_std"][:n] + 1e-8)
    hi = (st["runner_hi"] - st["runner_mean"][:n]) / (st["runner_std"][:n] + 1e-8)
    assert np.all(z >= lo - 1e-4) and np.all(z <= hi + 1e-4)


def test_the_two_tower_range_persists(tt_world, tmp_path):
    from src.training import two_tower_pretrain as ttp
    st = tt_world["stats"]
    path = str(tmp_path / "norm.json")
    ttp.save_normalization(st, path)
    back = ttp.load_normalization(path)
    for k in ("runner_lo", "runner_hi", "plan_lo", "plan_hi"):
        assert np.array_equal(back[k], np.asarray(st[k], dtype=np.float32)), k


def test_two_tower_passes_a_nonzero_constant_column_through_unscaled(world, monkeypatch):
    from src.training import two_tower_pretrain as ttp
    P = copy.deepcopy(world["P"])
    for p in P:
        p.bmi = 23.7                                                        # nonzero: its float32 SD is not 0 (bmi is read by two_tower and logreg)
    stats = {}
    with LH.patched(ttp, "TRAINING_DIR", world["d"]), LH.quiet():
        out = ttp._build_numpy_dataset(P, stats=stats, held_out=world["held"])
    assert stats["runner_mean"][1] == 0.0 and stats["runner_std"][1] == 1.0   # bmi is the runner tower's column 1
    assert np.all(out[0][:, 1] == np.float32(23.7))


# ---------------------------------------------------------------------------- logreg and xgb: the clip changes no pick

@pytest.fixture(scope="module")
def fitted(world):
    from src.models.logreg.logreg_recommender import LogRegRecommender
    from src.models.xgb.xgb_recommender import XGBRecommender
    out = {}
    for name, cls in (("logreg", LogRegRecommender), ("xgb", XGBRecommender)):
        r = cls()
        with LH.quiet():
            r.train(world["P"], world["d"])
        out[name] = r
    return out


class _NoClip:
    @staticmethod
    def clip(x, rng):
        return np.array(x, copy=True)


@pytest.mark.parametrize("arm", ["logreg", "xgb"])
def test_the_clip_changes_no_pick_in_logreg_or_xgb(world, fitted, arm, monkeypatch):
    import importlib
    from src.data_gen import plan_catalog as pc
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE as sched
    mod = importlib.import_module(f"src.models.{arm}.{arm}_recommender")
    r = fitted[arm]
    outside = differ = ties = 0
    for p in world["E"]:
        x = np.asarray(mod._runner_features(p), dtype=np.float64)
        n = len(x)
        outside += bool(((x < r.input_range["lo"][:n]) | (x > r.input_range["hi"][:n])).any())
        for week in range(1, 21):
            pool = [c for c in pc.build_plan_catalog(week, sched[week], p) if c["prescribed_activity_type"] != "rest"]
            a = r.select_plan(p, pool, [])
            with monkeypatch.context() as m:
                m.setattr(mod, "ir", _NoClip)
                b = r.select_plan(p, pool, [])
            if a is not b:
                differ += 1
                if arm == "logreg":   # only at a tie of predict_proba, up to rounding, either side
                    X = np.stack([np.concatenate([mod._runner_features(p), mod._plan_features(c),
                                                  mod.pf.parity_vector([], *mod.pf.pool_read_day(pool))])
                                  for c in pool]).astype(np.float32)
                    k = list(r.pipeline.classes_).index(1)
                    i, j = pool.index(a), pool.index(b)
                    for Xs in (X, ir.clip(X, r.input_range)):
                        pr = r.pipeline.predict_proba(Xs)[:, k]
                        assert np.isclose(pr[i], pr[j], rtol=1e-12, atol=0.0), (
                            f"logreg: a pick changed between candidates whose probabilities differ: {pr[i]!r}, {pr[j]!r}")
                    ties += 1
    assert outside > 0, "no evaluation runner is outside the range: the test would not bite"
    assert differ == ties, f"{arm}: {differ} picks changed, {ties} of them at a tie"


@pytest.mark.parametrize("arm", ["logreg", "xgb"])
def test_the_logreg_and_xgb_range_persists_and_a_model_without_one_is_refused(fitted, arm, tmp_path):
    import importlib, os
    mod = importlib.import_module(f"src.models.{arm}.{arm}_recommender")
    r = fitted[arm]
    path = str(tmp_path / ("m.pkl" if arm == "logreg" else "m.json"))
    with LH.quiet():
        r.save(path)
        t = type(r)()
        t.load(path)
    assert all(np.array_equal(t.input_range[k], r.input_range[k]) for k in ("columns", "lo", "hi"))
    os.remove(mod._range_path(path))
    with pytest.raises(FileNotFoundError, match="training range"), LH.quiet():
        type(r)().load(path)


# ---------------------------------------------------------------------------- logreg and xgb: the selection-time clip

N_BOUNDED = {"logreg": 40, "xgb": 29}    # the runner and plan columns: logreg 0-39, xgb 0-28


@pytest.mark.parametrize("arm", ["logreg", "xgb"])
def test_the_logreg_and_xgb_selection_clip_is_pinned(world, fitted, arm, monkeypatch):
    """The X that select_plan passes to predict_proba (logreg) or predict (xgb) has
    each bounded column at the training boundary where the input is outside it, and the parity columns untouched.
    Three cases: an evaluation runner outside the range, and every input below, then above, its range. The boundary
    is read from the training rows, not from the model's saved range."""
    import importlib
    from types import SimpleNamespace
    from src.data_gen import plan_catalog as pc
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE as sched
    mod = importlib.import_module(f"src.models.{arm}.{arm}_recommender")
    train = mod.build_training_data(world["P"], world["d"])[0]
    lo, hi = train.min(axis=0), train.max(axis=0)
    n_runner = len(mod._runner_features(world["E"][0]))
    n = n_runner + len(mod._plan_features(_a_candidate(world["E"][0])))
    assert n == N_BOUNDED[arm] == train.shape[1] - mod.pf.N_PARITY_FEATURES, "the layout moved"

    def outside(x):
        return (x < lo[:n_runner]) | (x > hi[:n_runner])
    runner = next((p for p in world["E"] if outside(mod._runner_features(p)).any()), None)
    assert runner is not None, "no evaluation runner is outside the range: the test would not bite"
    pool = [c for c in pc.build_plan_catalog(3, sched[3], runner) if c["prescribed_activity_type"] != "rest"]

    seen = []

    def capture(X, *args, **kwargs):
        seen.append(np.array(X, copy=True))
        return np.zeros((len(X), 2)) if arm == "logreg" else np.zeros(len(X))
    r = copy.copy(fitted[arm])                                          # the fitted model is shared: not patched
    if arm == "logreg":
        r.pipeline = SimpleNamespace(predict_proba=capture, classes_=np.array([0, 1]))
    else:
        r.model = SimpleNamespace(predict=capture)

    for case, far in (("evaluation runner", hi + 1e3), ("below", lo - 1e3), ("above", hi + 1e3)):
        with monkeypatch.context() as m:
            m.setattr(mod.pf, "parity_vector", lambda *a, **k: far[n:])     # beyond the range in every case
            if case != "evaluation runner":
                m.setattr(mod, "_runner_features", lambda *a, **k: far[:n_runner])
                m.setattr(mod, "_plan_features", lambda *a, **k: far[n_runner:n])
            raw = np.stack([np.concatenate([mod._runner_features(runner), mod._plan_features(c), far[n:]])
                            for c in pool]).astype(np.float32)
            seen.clear()
            r.select_plan(runner, pool, [])
        assert len(seen) == 1, f"{arm}, {case}: the model was not called once"
        got = seen[0]
        want = np.clip(raw[:, :n], lo[:n], hi[:n])
        assert (want != raw[:, :n]).any(), f"{arm}, {case}: nothing is outside the range"
        wrong = np.flatnonzero((got[:, :n] != want).any(axis=0)).tolist()
        assert not wrong, f"{arm}, {case}: bounded columns {wrong} are not at the training boundary"
        moved = (np.flatnonzero((got[:, n:] != raw[:, n:]).any(axis=0)) + n).tolist()
        assert not moved, f"{arm}, {case}: parity columns {moved} were changed"
