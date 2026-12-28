"""
test_constant_columns_every_arm.py
---------------------
The runner-level near-zero-variance rule (src/data_gen/near_zero_variance.py) is implemented in every learned
arm that standardizes its inputs, as TFN's scorer applies it: a column the rule flags on the rows the arm fits its
statistics on gets scale 0, so it is 0 in training and at selection alike.

(1) near_zero_variance.flagged_scaled_columns is exactly the set the fail-closed check names;
(2) each arm's standardization gives a flagged column scale 0, in training and at selection: logreg's scaler (and
    the tuning harness's logreg trial, which uses it), logreg-interaction's design (its main effect and every interaction built
    from it), the shared sequence encoder (sasrec, transformer), two_tower's two towers;
(3) the arms treat flagged columns identically: on the same rows, the columns TFN's scorer gives scale 0 under
    the rule are the columns the helper flags;
(4) each arm's own training path computes the mask on the rows it fits its statistics on and applies it (the
    rule's result planted, as the fixture's three runners are too few for the rule to flag a column).

xgb and xgb-fixed are trees and scale no input (xgb_fixed_recommender.py:24-26), so the rule has no site there.
"""

import types

import numpy as np
import pytest

from src.data_gen import near_zero_variance as nzv
from tests import leak_harness as LH
from tests.test_runner_level_near_zero_variance import _runner_column, world   # noqa: F401 (the fixture)

J = 2   # the planted column


def _planted(n_cols, j=J, seed=0):
    """39 runners, 3 rows each; column j is 1.0 for one runner and 0 for the rest (the rule flags it, SD > 0)."""
    col, g = _runner_column([1.0])
    X = np.random.default_rng(seed).normal(size=(len(g), n_cols))
    X[:, j] = col
    return X, g


def _mask(n, j=J):
    m = np.zeros(n, dtype=bool)
    m[j] = True
    return m


# ---------------------------------------------------------------- (1) the helper

def test_the_helper_flags_exactly_the_columns_the_check_names():
    X, g = _planted(6)
    X[:, 4] = 0.25   # exactly constant: each arm's own zero-variance handling, not the rule's
    assert nzv.flagged_scaled_columns(X, g).tolist() == _mask(6).tolist()
    with pytest.raises(RuntimeError, match=r"flags columns \[2\]"):
        nzv.assert_rule_does_not_fire(X, g, "toy")


def test_zero_flagged_sets_the_flagged_columns_to_zero_and_reads_a_saved_float_mask():
    Z = np.arange(12.0).reshape(3, 4)
    out = nzv.zero_flagged(Z, np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32))
    assert out[:, [1, 3]].tolist() == [[0.0, 0.0]] * 3 and out[:, [0, 2]].tolist() == Z[:, [0, 2]].tolist()
    assert Z[0, 1] == 1.0, "the input is not changed in place"
    with pytest.raises(ValueError):
        nzv.zero_flagged(Z, np.zeros(3, dtype=bool))


# ---------------------------------------------------------------- (2) each arm's standardization

def test_logregs_scaler_gives_a_flagged_column_scale_zero_in_training_and_at_selection():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from src.models.logreg import logreg_recommender as lr
    X, g = _planted(6)
    y = (X[:, 0] > 0).astype(int)
    pipe = Pipeline([("scaler", lr.FlaggedZeroScaler(flagged=nzv.flagged_scaled_columns(X, g))),
                     ("logreg", LogisticRegression())]).fit(X, y)
    Z = pipe.named_steps["scaler"].transform(X)
    assert not Z[:, J].any()
    ref = StandardScaler().fit(X).transform(X)
    assert np.allclose(np.delete(Z, J, axis=1), np.delete(ref, J, axis=1))
    assert pipe.named_steps["logreg"].coef_[0, J] == 0.0
    sel = X[:1].copy()
    sel[0, J] = 50.0   # a deviation at selection
    assert pipe.named_steps["scaler"].transform(sel)[0, J] == 0.0
    assert pipe.predict_proba(sel)[0, 1] == pipe.predict_proba(X[:1])[0, 1]


def test_the_interaction_design_gives_a_flagged_main_effect_and_its_interactions_scale_zero():
    from src.models.logreg import logreg_interaction_recommender as li
    j = int(next(c for c, b in zip(li.BASIS_COLUMNS, li.BASIS_BINARY) if not b))
    X, g = _planted(li.N_MAIN, j)
    X[:, list(li.ACTIVITY_COLUMNS)] = np.eye(len(li.ACTIVITY_COLUMNS))[np.arange(len(X)) % len(li.ACTIVITY_COLUMNS)]
    d = li.InteractionDesign(flagged=nzv.flagged_scaled_columns(X, g)).fit(X)
    T = d.transform(X)
    b = list(li.BASIS_COLUMNS).index(j)
    k = len(li.ACTIVITY_COLUMNS)
    assert not T[:, j].any(), "the main effect"
    assert not T[:, li.N_MAIN + b * k: li.N_MAIN + (b + 1) * k].any(), "its interactions"
    assert np.allclose(np.delete(T[:, :li.N_MAIN], j, axis=1),
                       np.delete(li.InteractionDesign().fit(X).transform(X)[:, :li.N_MAIN], j, axis=1))


def test_the_interaction_fit_computes_the_mask_on_its_own_rows():
    from src.models.logreg import logreg_interaction_recommender as li
    j = int(next(c for c, b in zip(li.BASIS_COLUMNS, li.BASIS_BINARY) if not b))
    X, g = _planted(li.N_MAIN, j)
    y = (np.random.default_rng(1).random(len(X)) > 0.5).astype(int)
    pipe, _, _ = li.fit_pipeline(X, y, 1.0, 0, g)
    assert np.asarray(pipe.named_steps["design"].flagged).tolist() == _mask(li.N_MAIN, j).tolist()


def test_the_sequence_encoder_gives_a_flagged_column_scale_zero_and_a_saved_statistic_carries_it(tmp_path):
    from src.models.transformer import sequence_encoder as se
    n = 5
    st = {"mean": np.zeros(n), "sd": np.ones(n) * 2.0, "zero_variance": [], "near_zero_variance": [J]}
    x = np.arange(10.0).reshape(2, n)
    z = se._standardize(x, st)
    assert not z[:, J].any() and np.allclose(np.delete(z, J, axis=1), np.delete(x / 2.0, J, axis=1))
    from src.models import input_range as ir
    rng = ir.fit_range(np.zeros((2, n)), [])
    full = {**st, "n_tokens": 2, "runner_ids": ["r1"], "history_range": rng, "candidate_range": rng}
    p = str(tmp_path / "s.normalisation.json")
    se.save_normalization(full, p)
    assert se.load_normalization(p)["near_zero_variance"] == [J]
    import json
    d = json.load(open(p, encoding="utf-8"))
    del d["near_zero_variance"]
    json.dump(d, open(p, "w", encoding="utf-8"))
    with pytest.raises(ValueError, match="no near-zero-variance list"):
        se.load_normalization(p)


def test_two_towers_give_a_flagged_column_scale_zero_at_selection(test_cohort):
    from src.data_gen import parity_features as pf
    from src.models.two_tower import plan_tower as pt
    from src.models.two_tower import runner_tower as rt
    p = test_cohort[0]
    width = rt.N_CONTINUOUS_FEATURES + pf.N_PARITY_FEATURES
    lo, hi = np.full(rt.N_CONTINUOUS_FEATURES, -1e9), np.full(rt.N_CONTINUOUS_FEATURES, 1e9)
    stats = (np.zeros(width, np.float32), np.ones(width, np.float32), lo, hi)
    parity = np.full((1, pf.N_PARITY_FEATURES), 3.0)
    base = rt.profiles_to_tensors([p], parity, stats=stats)[0].numpy()
    j = rt.N_CONTINUOUS_FEATURES + 1   # a parity column, as on the fixture
    got = rt.profiles_to_tensors([p], parity, stats=stats + (_mask(width, j).astype(np.float32),))[0].numpy()
    assert base[0, j] != 0.0 and got[0, j] == 0.0
    assert np.array_equal(np.delete(got, j, axis=1), np.delete(base, j, axis=1))
    plan = {"prescribed_distance_mi": 5.0, "prescribed_duration_min": 50.0, "prescribed_rpe_target": 5.0,
            "prescribed_weekly_volume_mi": 20.0, "weekly_volume_at_entry_mi": 18.0, "week_number": 3,
            "day_number": 2, "prescribed_activity_type": "easy_run", "training_phase": "base"}
    pw = pt.plan_dict_to_tensors([plan])[0].shape[1]
    pstats = (np.zeros(pw, np.float32), np.ones(pw, np.float32), np.full(pw, -1e9), np.full(pw, 1e9))
    pbase = pt.plan_dict_to_tensors([plan], stats=pstats)[0].numpy()
    pgot = pt.plan_dict_to_tensors([plan], stats=pstats + (_mask(pw, 0).astype(np.float32),))[0].numpy()
    assert pbase[0, 0] != 0.0 and pgot[0, 0] == 0.0 and np.array_equal(pgot[0, 1:], pbase[0, 1:])


# ---------------------------------------------------------------- (3) identical treatment

def test_the_columns_tfn_gives_scale_zero_are_the_columns_every_other_arm_zeroes():
    from src.models.tfn import cross_attention_scorer as cas
    R, g = _planted(cas.RUNNER_CONTEXT_DIM, j=40)
    R[:, 41] = 0.5   # exactly constant: TFN's SD rule, not the rule's
    P = np.random.default_rng(2).normal(size=(len(R), cas.PLAN_DIM))
    s = cas.CrossAttentionScorer(random_seed=0)
    s._fit_standardization(R.astype(np.float32), P.astype(np.float32), groups=g)
    sd = R.astype(np.float32).astype(np.float64).std(axis=0)
    tfn_constant_columns = (np.asarray(s.ctx_scale) == 0.0) & (sd > cas.ZERO_VARIANCE_SD)
    assert np.flatnonzero(tfn_constant_columns).tolist() == [40]
    assert np.array_equal(tfn_constant_columns, nzv.flagged_scaled_columns(R.astype(np.float32), g))


# ---------------------------------------------------------------- (4) each arm's training path

def _plant(monkeypatch, seen):
    def planted(X, groups):
        X = np.asarray(X)
        seen.append((X.shape[0], set(np.asarray(groups).astype(str).tolist())))
        return _mask(X.shape[1], 0)
    monkeypatch.setattr(nzv, "flagged_scaled_columns", planted)


def test_two_towers_pretraining_zeroes_a_flagged_column_on_every_row_and_stores_the_mask(world, monkeypatch):
    from src.training import two_tower_pretrain as ttp
    seen = []
    _plant(monkeypatch, seen)
    stats = {}
    with LH.patched(ttp, "TRAINING_DIR", world["d"]), LH.without_constant_column_check(), LH.quiet():
        out = ttp._build_numpy_dataset(list(world["P"]), stats=stats)
    assert not out[0][:, 0].any() and not out[2][:, 0].any(), "runner and plan column 0 on every row"
    assert stats["runner_nzv"][0] == 1.0 and not stats["runner_nzv"][1:].any()
    assert stats["plan_nzv"][0] == 1.0 and not stats["plan_nzv"][1:].any()
    rids = np.asarray(out[6])
    n_fit = int((~np.isin(rids, sorted(world["held"]))).sum())
    assert seen == [(n_fit, world["train"]), (n_fit, world["train"])], "the mask is computed on the fit rows"


def test_logregs_training_path_applies_the_rule_on_its_fit_rows(world, monkeypatch):
    from src.models.logreg import logreg_recommender as lr
    seen = []
    _plant(monkeypatch, seen)
    rec = lr.LogRegRecommender()
    with LH.quiet():
        rec.train(list(world["P"]), world["d"])
    X, _ = lr.build_training_data(list(world["P"]), world["d"])
    scaler = rec.pipeline.named_steps["scaler"]
    assert isinstance(scaler, lr.FlaggedZeroScaler) and np.asarray(scaler.flagged)[0]
    assert not scaler.transform(X)[:, 0].any()
    assert seen == [(len(X), {p.runner_id for p in world["P"]})], "logreg holds no runner out"


def test_the_interaction_arms_training_path_applies_the_rule(world, monkeypatch):
    from src.models.logreg import logreg_interaction_recommender as li
    seen = []
    _plant(monkeypatch, seen)
    rec = li.LogRegInteractionRecommender(tuning="loro", candidates=None)
    with LH.quiet():
        rec.train(list(world["P"]), world["d"])
    assert np.asarray(rec.pipeline.named_steps["design"].flagged)[0]
    X, _, _ = li.build_training_data(list(world["P"]), world["d"])
    assert not rec.pipeline.named_steps["design"].transform(X)[:, 0].any()


def test_the_sequence_encoders_statistics_carry_the_rule_from_their_corpus(world, monkeypatch):
    from src.models.transformer import sequence_encoder as se
    seen = []
    _plant(monkeypatch, seen)
    with LH.quiet():
        st = se.corpus_statistics(list(world["P"]), world["d"])
    assert st["near_zero_variance"] == [0]
    assert seen == [(st["n_tokens"], world["train"])]
    x = np.random.default_rng(3).normal(size=(4, len(st["mean"])))
    assert not se._standardize(x, st)[:, 0].any()


def test_the_tuning_logreg_trial_applies_the_rule_as_logreg_does(world, monkeypatch):
    from src.models.logreg import logreg_recommender as lr
    from src.tuning import tuning_harness as h
    seen = []
    _plant(monkeypatch, seen)
    arm = types.SimpleNamespace(training_dir=world["d"],
                                sim=types.SimpleNamespace(recommender=lr.LogRegRecommender()))
    with LH.quiet():
        out = h._score_logreg(arm, list(world["P"]))
    pipe = out["_model"][1]
    assert isinstance(pipe.named_steps["scaler"], lr.FlaggedZeroScaler)
    assert np.asarray(pipe.named_steps["scaler"].flagged)[0]
    assert len(seen) == 1 and seen[0][0] == out["fit_rows"]
