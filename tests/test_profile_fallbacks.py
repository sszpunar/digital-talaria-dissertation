"""
The six silent fallbacks on a missing profile, graph entry or type.

REACH (the `test_reach_*` tests). Whether each site is reachable on a generated
cohort, measured on the declared test cohort rather than read from the code:
the cohort's training split's logs come from the production generator, and the
tables are built as the arms build them (every cohort profile passed to train,
the training split as the graph pool). These pass before and after the repair.

REPAIR (the other tests). Each site raises with the count and the ids,
in the form of the evaluator's _require_profiles, through
profile_loader.require_profiles where a set of known ids is checked.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io

import numpy as np
import pytest

from tests.tfn import graph_fixture as gf

from tests import leak_harness as LH

N_SMALL = 6
# At N_SMALL 4 and 5 the training slice holds no skipped session, so the adherence test's control fails; 6 is the smallest
# that holds one.


class _Stop(Exception):
    """Raised by a stubbed scorer.train: the rows were built, no scorer is trained."""


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    cohort = test_cohort
    training, _ = build_training_split(cohort)
    d = str(tmp_path_factory.mktemp("fallback_logs"))
    with contextlib.redirect_stdout(io.StringIO()):
        H = LH.gen_logs(training, d)
    return cohort, training, d, H


@pytest.fixture(scope="module")
def small(test_cohort, tmp_path_factory):
    """N_SMALL training-split runners and their production-generated logs."""
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    profs = training[:N_SMALL]
    d = str(tmp_path_factory.mktemp("fallback_small_logs"))
    with contextlib.redirect_stdout(io.StringIO()):
        H = LH.gen_logs(profs, d)
    return profs, d, H


# --------------------------------------------------------------------- reach

def test_reach_1_every_spss_row_has_a_profile_a_known_type_and_a_tier(world):
    from src.evaluation import comparison_evaluator as ce
    from src.evaluation import evaluator as ev
    cohort, _, _, H = world
    old = ev._PROFILE_INDEX
    ev._PROFILE_INDEX = {p.runner_id: p for p in cohort}
    try:
        rows = object.__new__(ev.Evaluator)._build_spss_rows([e for es in H.values() for e in es])
    finally:
        ev._PROFILE_INDEX = old
    ids = {p.runner_id for p in cohort}
    tiers = ce._derive_fitness_tiers(cohort)
    assert rows and all(r.runner_id in ids for r in rows)
    assert {r.profile_type for r in rows} <= {"PA", "UW", "OW", "HS", "SD", "NM"}
    assert set(tiers) == ids and set(tiers.values()) <= set(ce.FITNESS_TIERS)


def test_reach_2_5_every_cohort_runner_has_a_graph_entry_and_profile_features(world):
    """As TFNRecommender.train and TFNNoPhysioRecommender.train build them: every cohort profile, the training
    split as the pool. No runner the arms score is outside them, so sites (2) and (5) are not reached with a
    scorer."""
    from src.models.tfn import tfn_recommender as tfr
    cohort, training, _, _ = world
    t = tfr.TFNRecommender(config=tfr.TFNConfig.tfn(), random_seed=42)
    with contextlib.redirect_stdout(io.StringIO()):
        t.graph_encoder.fit(cohort, pool=training)
    feats = tfr.profile_features_by_runner(cohort, training)
    ids = {p.runner_id for p in cohort}
    assert set(t.graph_encoder._runner_index) == ids
    assert set(feats) == ids


def test_reach_2_tfn_b_reaches_the_profile_block_for_every_runner_and_reads_none_of_it(world):
    """TFN-B (use_scorer=False) builds a runner context at every selection with no profile features, so zero-filling
    at site (2) would act for EVERY runner: reachable. No scorer reads the context, so it is inert: a
    context of NaNs leaves every pick unchanged."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    from src.models.tfn import tfn_recommender as tfr
    cohort, training, d, H = world
    b = tfr.TFNRecommender(config=tfr.TFNConfig.tfn_b(), random_seed=42)
    with contextlib.redirect_stdout(io.StringIO()):
        b.train(cohort, d, graph_pool=training)
    assert b._profile_features == {}
    n = 0
    for p in training:
        hist = LH.history(H, p.runner_id)
        pool = [c for c in build_plan_catalog(LH.READ_WEEK, MARATHON_PHASE_SCHEDULE[LH.READ_WEEK], p)
                if c["prescribed_activity_type"] != "rest"]
        pick = b.select_plan(p, pool, hist, 1.0)
        real = b._build_runner_context
        b._build_runner_context = lambda *a, **k: np.full(tfr.RUNNER_CONTEXT_DIM, np.nan, np.float32)
        try:
            assert b.select_plan(p, pool, hist, 1.0) is pick
        finally:
            b._build_runner_context = real
        n += 1
    assert n == len(training)


def test_reach_3_the_training_log_dir_holds_only_runners_the_arms_pass_profiles_for(world):
    cohort, training, d, _ = world
    from src.data_gen.log_store import LogStore
    logged = set(LogStore(log_dir=d).load_all_runners())
    assert logged == {p.runner_id for p in training} and logged <= {p.runner_id for p in cohort}


def test_reach_4_every_generated_type_has_wearable_parameters(world):
    from src.data_gen.wearable_data import WearableSimulator
    types = {p.profile_type for p in world[0]}
    assert types <= set(WearableSimulator._PROFILE_PARAMS)


def test_reach_6_every_generated_age_is_in_a_division(world):
    assert all(20 <= p.age <= 69 for p in world[0])


# -------------------------------------------------------------------- repair

def test_require_profiles_names_the_count_and_every_missing_id_sorted():
    from src.data_gen.profile_loader import require_profiles
    require_profiles(["a", "b"], {"a": 1, "b": 2, "c": 3}, "here")
    with pytest.raises(ValueError, match=r"^2 runner_id\(s\) have no profile in here: \['x', 'y'\]$"):
        require_profiles(["y", "a", "x", "y"], ["a"], "here")


def _builders():
    def logreg(profs, d):
        from src.models.logreg.logreg_recommender import build_training_data
        return build_training_data(profs, d)

    def xgb(profs, d):
        from src.models.xgb.xgb_recommender import build_training_data
        return build_training_data(profs, d)

    def corpus(profs, d):
        from src.models.transformer.sequence_encoder import corpus_statistics
        return corpus_statistics(profs, d)

    def sasrec(profs, d, full):
        from src.models.sasrec.sasrec_recommender import build_training_data
        from src.models.transformer.sequence_encoder import corpus_statistics
        return build_training_data(profs, d, corpus_statistics(full, d))

    def transformer(profs, d, full):
        from src.models.transformer.transformer_recommender import build_training_data
        from src.models.transformer.sequence_encoder import corpus_statistics
        return build_training_data(profs, d, corpus_statistics(full, d))

    def two_tower(profs, d):
        from src.training import two_tower_pretrain as ttp
        old = ttp.TRAINING_DIR
        ttp.TRAINING_DIR = d
        try:
            return ttp._build_numpy_dataset(profs)
        finally:
            ttp.TRAINING_DIR = old

    def tfn(profs, d):
        from src.models.tfn import tfn_recommender as tfr
        t = tfr.TFNRecommender(config=tfr.TFNConfig(use_graph=False, use_uncertainty=False), random_seed=42)
        t.scorer.train = lambda *a, **k: (_ for _ in ()).throw(_Stop())
        t.train(profs, d)

    def no_physio(profs, d):
        from src.simulation import tfn_no_physio_simulation as nps
        n = nps.TFNNoPhysioRecommender()
        n._graph_encoder = gf.small_graph()   # a pool of N_SMALL - 1 runners
        n._scorer.train = lambda *a, **k: (_ for _ in ()).throw(_Stop())
        n.train(profs, d, graph_pool=list(profs))   # required with the graph block

    return {"logreg": logreg, "xgb": xgb, "corpus_statistics": corpus, "sasrec": sasrec,
            "transformer": transformer, "two_tower": two_tower, "TFN": tfn, "TFN-no-physio": no_physio}


BUILDERS = _builders()


@pytest.mark.parametrize("name", list(BUILDERS))
def test_a_training_builder_raises_on_a_log_runner_with_no_profile(small, name):
    """Site (3), in all eight builders: the arm's profiles lack one runner whose log is in the directory."""
    profs, d, _ = small
    fn = BUILDERS[name]
    args = (profs[1:], d, profs) if name in ("sasrec", "transformer") else (profs[1:], d)
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(ValueError, match=rf"^1 runner_id\(s\) have no profile in .*\['{profs[0].runner_id}'\]$"):
            fn(*args)


def _tfn_tables(rec_graph, rec_feats_attr, rec, graph_profs, feat_profs, graph_attr):
    from src.models.tfn import tfn_recommender as tfr
    setattr(rec, graph_attr, gf.small_graph())   # a pool of N_SMALL - 1 runners
    with contextlib.redirect_stdout(io.StringIO()):
        getattr(rec, graph_attr).fit(graph_profs, pool=graph_profs)
    gf.zero_graph(getattr(rec, graph_attr))   # fit()'s registration, the block not this test's
    setattr(rec, rec_feats_attr, tfr.profile_features_by_runner(feat_profs, feat_profs))


def _recs():
    from src.models.tfn import tfn_recommender as tfr
    from src.simulation import tfn_no_physio_simulation as nps
    return {"TFN": (lambda: tfr.TFNRecommender(config=tfr.TFNConfig.tfn(), random_seed=42),
                    "graph_encoder", "_profile_features"),
            "TFN-no-physio": (lambda: nps.TFNNoPhysioRecommender(), "_graph_encoder", "_profile_features")}


@pytest.mark.parametrize("arm", ["TFN", "TFN-no-physio"])
def test_the_runner_context_raises_on_a_runner_the_graph_was_not_fitted_on(small, arm):
    """Site (5): the graph is fitted without the runner; its profile features are present."""
    profs, _, H = small
    make, graph_attr, feats_attr = _recs()[arm]
    rec = make()
    _tfn_tables(None, feats_attr, rec, profs[1:], profs, graph_attr)
    rec._build_runner_context(profs[1], LH.history(H, profs[1].runner_id), (9, 1))
    with pytest.raises(ValueError, match=rf"^1 runner_id\(s\) have no profile in the graph .*\['{profs[0].runner_id}'\]$"):
        rec._build_runner_context(profs[0], LH.history(H, profs[0].runner_id), (9, 1))


@pytest.mark.parametrize("arm", ["TFN", "TFN-no-physio"])
def test_the_runner_context_raises_on_a_runner_with_no_profile_features(small, arm):
    """Site (2): the graph has the runner; its profile features do not."""
    profs, _, H = small
    make, graph_attr, feats_attr = _recs()[arm]
    rec = make()
    _tfn_tables(None, feats_attr, rec, profs, profs[1:], graph_attr)
    rec._build_runner_context(profs[1], LH.history(H, profs[1].runner_id), (9, 1))
    with pytest.raises(ValueError, match=rf"^1 runner_id\(s\) have no profile in the profile features .*"
                                         rf"\['{profs[0].runner_id}'\]$"):
        rec._build_runner_context(profs[0], LH.history(H, profs[0].runner_id), (9, 1))


def test_the_off_states_zero_their_blocks_without_raising(small):
    """TFN-B (use_scorer=False) has no profile features and TFN-noG (use_graph=False) no graph: each block is
    zero by configuration, for a runner nothing was built for. Passes before and after: the off-state."""
    from src.models.tfn import tfn_recommender as tfr
    from src.models.tfn.graph_encoder import GRAPH_OUT_DIM
    profs, _, H = small
    hist = LH.history(H, profs[0].runner_id)
    b = tfr.TFNRecommender(config=tfr.TFNConfig.tfn_b(), random_seed=42)
    ctx = b._build_runner_context(profs[0], hist, (9, 1))
    assert not ctx[3 + GRAPH_OUT_DIM:3 + GRAPH_OUT_DIM + tfr.PROFILE_FEATURE_DIM].any()
    g = tfr.TFNRecommender(config=tfr.TFNConfig(use_graph=False), random_seed=42)
    g._profile_features = tfr.profile_features_by_runner(profs, profs)
    ctx = g._build_runner_context(profs[0], hist, (9, 1))
    assert not ctx[3:3 + GRAPH_OUT_DIM].any()


def test_an_unknown_profile_type_has_no_wearable_parameters_and_does_not_reach_adherence(small, test_cohort):
    """Site (4), generator side: an unknown type cannot take another type's parameters.

    The session reads no type, so every session of a runner relabeled "XX" is its
    known-type twin's, day for day, on 20 weeks.
    """
    from src.data_gen.wearable_data import WearableSimulator
    from src.simulation.adherence_model import simulate_adherence
    from src.simulation.runner_physiology import PhysiologyReading
    p = dataclasses.replace(small[0][0], profile_type="XX")
    with pytest.raises(ValueError, match=rf"^1 runner_id\(s\) have a profile_type with no wearable parameters "
                                         rf"\('XX'; .*\['{p.runner_id}'\]$"):
        WearableSimulator.generate(p, week_number=9, day_number=1)

    def sessions(q):
        return [simulate_adherence(physiology=PhysiologyReading.neutral(), profile=q, activity_type="easy_run",
                                   prescribed_distance_mi=5.0, prescribed_rpe_target=4, week_number=w, day_number=d,
                                   prescribed_duration_min=50.0) for w in range(1, 21) for d in range(1, 8)]
    n_skip = 0
    # At the declared SPLIT_SEED the first N_SMALL training runners skip no session
    # here, so the control could not bite; the whole training split is the sample (20 of 48 runners skip).
    from src.simulation.training_split import build_training_split
    for known in build_training_split(copy.deepcopy(test_cohort))[0]:
        twin = sessions(known)
        assert sessions(dataclasses.replace(known, profile_type="XX")) == twin, known.runner_id
        n_skip += sum(s[3] == "skipped" for s in twin)
    assert n_skip > 0, "control: no skip in the sample, so the check would not bite"


def test_an_age_outside_the_divisions_raises():
    """Site (6)."""
    from src.evaluation.evaluator import _age_to_division
    assert [_age_to_division(a) for a in (20, 29, 30, 69)] == ["20-29", "20-29", "30-39", "60-69"]
    for a in (19, 70):
        with pytest.raises(ValueError, match=rf"^age {a} is outside the study's age divisions \(20-69\)$"):
            _age_to_division(a)


def test_comparison_enrichment_raises_on_a_missing_profile_or_an_unread_label(small):
    """Site (1)."""
    from src.evaluation import comparison_evaluator as ce
    profs = small[0]
    pm = {p.runner_id: p for p in profs}
    tiers = {p.runner_id: t for p, t in zip(profs, ["low", "mid", "high", "mid", "low", "high"])}
    assert len(tiers) == len(profs) == N_SMALL   # one tier per runner at N_SMALL 6.
    rows = [{"runner_id": p.runner_id, "profile_type": p.profile_type, "gender": "", "age_division": ""}
            for p in profs]
    ce._enrich_rows(rows, pm, tiers)
    assert all(r["fitness_tier"] == tiers[r["runner_id"]] and r["gender"] == pm[r["runner_id"]].gender
               and r["age_division"] == pm[r["runner_id"]].age_division for r in rows)
    with pytest.raises(ValueError, match=rf"^1 runner_id\(s\) have no profile in .*\['{profs[0].runner_id}'\]$"):
        ce._enrich_rows([dict(r) for r in rows], {k: v for k, v in pm.items() if k != profs[0].runner_id}, tiers)
    bad = [dict(r) for r in rows]
    bad[1]["profile_type"] = ""
    with pytest.raises(ValueError, match=rf"^1 runner_id\(s\) have a profile_type outside .*\['{profs[1].runner_id}'\]$"):
        ce._enrich_rows(bad, pm, tiers)
