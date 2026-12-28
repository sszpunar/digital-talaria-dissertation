"""
test_runner_level_near_zero_variance.py
---------------------------------------
An input column that varies for too few runners for the weights to learn from
is treated as constant.

(1) the rule, src/data_gen/near_zero_variance.py: caret's nearZeroVar defaults (freqCut 95/5, uniqueCut 10, as its source)
    on one row per runner, for the columns constant within every runner;
(2) TFN's scorer: with each row's runner, a column the rule flags gets scale 0 (one runner of 39 at 1e-4 or 1e-5;
    two runners); a column with five values, a 0/1 column set for 4 of 39 runners, and a column varying within
    runners keep their scale; the row path (no runners) keeps the SD rule alone;
(3) two contexts that differ only in a flagged column score the same: CrossAttentionScorer,
    MultiheadCrossAttentionScorer, and MC dropout;
(4) every TFN configuration with a scorer, and TFN-no-physio, gives _fit_standardization the training rows' runners;
(5) the fail-closed check: it raises on a planted near-constant column, and is reached at the statistic site of
    sasrec/transformer (corpus_statistics), two_tower and logreg with exactly the rows those statistics are fitted on.
    (The arms implement the rule, as TFN does, and do not call the check; (5)'s second
    half pins the rule's site, near_zero_variance.flagged_scaled_columns, with the same rows. The rule in each arm:
    tests/test_constant_columns_every_arm.py.)

Toy fits only: the scorers train one epoch on synthetic rows; no study-cohort model is fitted.
"""

import copy

import numpy as np
import pytest

from src.data_gen import near_zero_variance as nzv
from src.data_gen.validation_runners import validation_runners
from tests import leak_harness as LH
from tests.tfn import graph_fixture as gf

N = 39


class _Stop(Exception):
    pass


def _runner_column(values, rows_per_runner=3, n=N):
    """A per-runner-constant column: runner i's rows all carry values[i] (0 where values is shorter)."""
    v = np.zeros(n)
    v[:len(values)] = values
    return np.repeat(v, rows_per_runner), np.repeat([f"r{i:02d}" for i in range(n)], rows_per_runner)


# ---------------------------------------------------------------- (1) the rule

def test_near_zero_variance_is_carets_rule_with_its_default_cuts_as_its_source_computes_them():
    # caret's R/nearZeroVar.R: freqRatio > freqCut & percentUnique <= uniqueCut
    one = np.r_[np.zeros(38), 1.0]                       # 38:1, 2 unique of 39 (5.1%)
    tie = np.r_[np.zeros(38), 1.0, 1.0]                  # ratio exactly 19: not above freqCut
    many = np.r_[np.zeros(90), np.arange(1, 11)]         # ratio 90, 11 unique of 100: not below uniqueCut
    ten = np.r_[np.zeros(91), np.arange(1, 10)]          # ratio 91, exactly 10% unique: at most uniqueCut
    const = np.zeros(39)
    got = [bool(nzv.near_zero_variance(c[:, None])[0]) for c in (one, tie, many, ten, const)]
    assert got == [True, False, False, True, True]


def test_the_runner_level_rule_reads_one_row_per_runner_and_skips_columns_varying_within_a_runner():
    col, g = _runner_column([1e-4])
    within = col.copy()
    within[1] += 1e-4                                    # runner r00's rows differ
    X = np.c_[col, within]
    assert nzv.runner_level_near_zero_variance(X, g).tolist() == [True, False]
    # over rows the first column has 3 non-zero of 117, the same ratio test; over runners it is 1 of 39
    assert nzv.runner_level_near_zero_variance(X, list(g)).tolist() == [True, False]


# ---------------------------------------------------------------- (2) TFN's scorer

def _scale(column, groups, use_groups=True):
    from src.models.tfn import cross_attention_scorer as cas
    n = len(column)
    R = np.random.default_rng(0).normal(size=(n, cas.RUNNER_CONTEXT_DIM))
    R[:, 10] = column
    P = np.random.default_rng(1).normal(size=(n, cas.PLAN_DIM))
    with LH.quiet():
        s = cas.CrossAttentionScorer(random_seed=0)
    s._fit_standardization(R, P, groups=groups if use_groups else None)
    return float(s.ctx_scale[10])


@pytest.mark.parametrize("value", [1e-4, 1e-5])
def test_a_column_one_runner_of_39_carries_gets_scale_zero(value):
    col, g = _runner_column([value])
    assert _scale(col, g) == 0.0, f"one runner at {value}: the column is scaled"


def test_a_column_two_runners_carry_gets_scale_zero_and_one_five_values_carry_keeps_its_scale():
    col, g = _runner_column([0.3, 0.7])
    assert _scale(col, g) == 0.0
    col, g = _runner_column([0.1, 0.2, 0.3, 0.4])         # five unique of 39 runners: 12.8%
    assert _scale(col, g) > 0.0


def test_a_binary_column_four_of_39_runners_set_keeps_its_scale():
    col, g = _runner_column([1.0, 1.0, 1.0, 1.0])         # 35:4, below freqCut
    assert _scale(col, g) > 0.0


def test_a_column_varying_within_runners_keeps_the_sd_rule():
    col, g = _runner_column([0.0])
    col[:3] = [1e-4, 2e-4, 3e-4]                         # one runner's rows differ: not constant within runners
    assert _scale(col, g) > 0.0


def test_the_row_path_without_runners_keeps_the_sd_rule_alone():
    col, g = _runner_column([1e-4])
    assert _scale(col, g, use_groups=False) > 0.0


# ---------------------------------------------------------------- (3) a flagged column cannot move a score

def _trained(cls):
    from src.models.tfn import cross_attention_scorer as cas
    n_runners, rows = 40, 4
    g = np.repeat([f"r{i:02d}" for i in range(n_runners)], rows)
    rng = np.random.default_rng(3)
    R = rng.normal(size=(len(g), cas.RUNNER_CONTEXT_DIM)).astype(np.float32)
    P = rng.normal(size=(len(g), cas.PLAN_DIM)).astype(np.float32)
    y = rng.uniform(size=len(g)).astype(np.float32)
    held = validation_runners(g)
    carrier = sorted(set(g) - held)[0]                   # one training runner carries the column
    R[:, 10] = np.where(g == carrier, 1e-4, 0.0)
    with LH.quiet():
        s = cls(random_seed=0)
    with LH.patched(cas, "MAX_EPOCHS", 1), LH.quiet():
        s.train(R, P, y, groups=g)
    assert s.ctx_scale[10] == 0.0
    a = R[0].copy()
    b = a.copy()
    b[10] = 0.5
    return s, a, b, P[0]


@pytest.mark.parametrize("cls_name", ["CrossAttentionScorer", "MultiheadCrossAttentionScorer"])
def test_two_contexts_differing_only_in_a_flagged_column_score_the_same(cls_name):
    from src.models.tfn.cross_attention_scorer import CrossAttentionScorer
    from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer
    cls = {"CrossAttentionScorer": CrossAttentionScorer, "MultiheadCrossAttentionScorer": MultiheadCrossAttentionScorer}[cls_name]
    s, a, b, pf = _trained(cls)
    assert s.score(a, pf) == s.score(b, pf)


def test_mc_dropout_gives_the_same_result_for_contexts_differing_only_in_a_flagged_column():
    from src.models.tfn.cross_attention_scorer import CrossAttentionScorer
    from src.models.tfn.uncertainty import MCDropoutWrapper
    s, a, b, pf = _trained(CrossAttentionScorer)
    ra = MCDropoutWrapper(s, n_passes=8, random_seed=5).predict_with_uncertainty(a, pf)
    rb = MCDropoutWrapper(s, n_passes=8, random_seed=5).predict_with_uncertainty(b, pf)
    assert (ra.mean_score, ra.std_score) == (rb.mean_score, rb.std_score)


# ---------------------------------------------------------------- (4) every scorer arm passes its runners

@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(test_cohort)
    P = copy.deepcopy(list(training[:3]))
    d = str(tmp_path_factory.mktemp("nzv_world"))
    LH.gen_logs(P, d)
    held = validation_runners(p.runner_id for p in P)
    return {"P": P, "d": d, "held": held, "train": {p.runner_id for p in P} - held}


def _scorer_arms():
    from src.models.tfn import tfn_recommender as tfr
    def tfn(c):
        rec = tfr.TFNRecommender(config=c, random_seed=42)
        rec.graph_encoder = gf.small_graph()   # a pool of 2 runners
        return rec
    arms = {c.label: (lambda c=c: tfn(c)) for c in tfr.ALL_CONFIGS if c.use_scorer}

    def no_physio():
        from src.simulation import tfn_no_physio_simulation as nps
        rec = nps.TFNNoPhysioRecommender(random_seed=42)
        rec._graph_encoder = gf.small_graph()   # a pool of 2 runners
        return rec
    arms["TFN-no-physio"] = no_physio
    return arms


SCORER_ARMS = _scorer_arms()


@pytest.mark.parametrize("arm", list(SCORER_ARMS))
def test_every_scorer_arm_gives_the_standardization_its_training_rows_runners(world, arm):
    from src.models.tfn import cross_attention_scorer as cas
    cap = {}

    def spy(self, R, P, groups=None, graph=False):   # + graph
        cap.update(n=len(R), groups=None if groups is None else np.asarray(groups))
        raise _Stop()
    rec = SCORER_ARMS[arm]()
    with LH.patched(cas.CrossAttentionScorer, "_fit_standardization", spy), LH.quiet():
        with pytest.raises(_Stop):
            rec.train(list(world["P"]), world["d"], graph_pool=list(world["P"]))
    assert cap["groups"] is not None, f"{arm}: the standardization is given no runners"
    assert len(cap["groups"]) == cap["n"] and set(cap["groups"]) == world["train"], (
        f"{arm}: the runners given are {sorted(set(cap['groups']))}, not the training runners")


# ---------------------------------------------------------------- (5) the fail-closed check elsewhere

def test_the_check_raises_on_a_near_constant_column_and_not_on_a_constant_or_clean_one():
    col, g = _runner_column([1e-4])
    clean = np.random.default_rng(0).normal(size=(len(g), 3))
    with pytest.raises(RuntimeError, match="the runner-level near-zero-variance rule"):
        nzv.assert_rule_does_not_fire(np.c_[clean, col], g, "toy")
    nzv.assert_rule_does_not_fire(np.c_[clean, np.zeros(len(g))], g, "toy")   # exactly constant: not this rule's
    nzv.assert_rule_does_not_fire(clean, g, "toy")


def _sites(world, tmp_path):
    from src.models.logreg import logreg_recommender as lr
    from src.models.transformer import sequence_encoder as se
    from src.training import two_tower_pretrain as ttp

    def sequence():
        st = se.corpus_statistics(list(world["P"]), world["d"])
        return [st["n_tokens"]], world["train"]

    def two_tower():
        with LH.patched(ttp, "TRAINING_DIR", world["d"]), LH.without_constant_column_check():   # a small fixture; the constant-column check is pinned elsewhere
            out = ttp._build_numpy_dataset(list(world["P"]), stats={})
        rids = np.asarray(out[6])
        n = int((~np.isin(rids, sorted(world["held"]))).sum())
        return [n, n], world["train"]

    def logreg():
        # The rule is applied where the scaler is fitted (train), not in build_training_data.
        lr.LogRegRecommender().train(list(world["P"]), world["d"])
        X, _ = lr.build_training_data(list(world["P"]), world["d"])
        return [len(X)], {p.runner_id for p in world["P"]}      # logreg holds no runner out
    return {"sasrec/transformer": sequence, "two_tower": two_tower, "logreg": logreg}


@pytest.mark.parametrize("site", ["sasrec/transformer", "two_tower", "logreg"])
def test_the_check_is_reached_with_the_rows_each_arms_statistics_are_fitted_on(world, tmp_path, monkeypatch, site):
    calls = []
    def seen(X, groups):
        X = np.asarray(X)
        calls.append((X.shape[0], set(np.asarray(groups)), "rule"))
        return np.zeros(X.shape[1], dtype=bool)
    monkeypatch.setattr(nzv, "flagged_scaled_columns", seen)
    with LH.quiet():
        rows, runners = _sites(world, tmp_path)[site]()
    assert [c[0] for c in calls] == rows, f"{site}: the check saw {[c[0] for c in calls]} rows, not {rows}"
    assert all(c[1] == runners for c in calls), f"{site}: the check saw runners {[sorted(c[1]) for c in calls]}"

    def planted(X, groups):
        raise RuntimeError("planted")
    monkeypatch.setattr(nzv, "flagged_scaled_columns", planted)
    with pytest.raises(RuntimeError, match="planted"), LH.quiet():
        _sites(world, tmp_path)[site]()
