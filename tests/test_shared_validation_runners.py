"""
test_shared_validation_runners.py
---------------------------------
Every early-stopping arm chooses the epoch whose weights it keeps on the same held-out runners,
validation_runners() of its training runners, and fits every statistic it standardizes or scales with without them.

(1) validation_runners: int(n x 0.20) runners, at least 1; fewer than 2 raise; a function of the set of ids alone;
(2) every early-stopping arm validates on exactly the shared runners' rows and trains on every other row: sasrec,
    transformer, two_tower, every TFN configuration with a scorer, TFN-replicate, TFN-no-fitness, TFN-no-constraint
    (TFNRecommender(TFNConfig.tfn()), as TFN) and TFN-no-physio;
(3) no held-out runner contributes to any fitted statistic: changing the held-out runner's profile and logs leaves
    every arm's statistics unchanged, while the same change to a training runner moves them (the control);
(4) the set does not move with the training seed: TFN's scorer at two seeds and under the replicate's stream, and
    two_tower at two seeds, hold out the same rows; validation_runners reads no global random state.

Which rows validate is observed, not assumed: each arm's targets are replaced by their row index before its fit,
and the fit's own arguments (Keras, two_tower's batch and validation passes, the TFN scorer's objective) report the
rows. No study-cohort model is fitted: Keras's fit is replaced by a capture, two_tower's training step by a spy that
takes no gradient step, and the TFN scorer runs one epoch with its weight update disabled, on three test-cohort
runners' logs from logreg's training-log generator.
"""

import contextlib
import copy
import json
import os
import random
import shutil

import numpy as np
import pytest
import tensorflow as tf

from src.data_gen.validation_runners import n_validation, split_runners, validation_runners
from tests import leak_harness as LH
from tests.tfn import graph_fixture as gf

N_RUNNERS = 3


class _Stop(Exception):
    pass


# ---------------------------------------------------------------- (1) the draw

def test_n_validation_is_a_fifth_rounded_down_and_at_least_one():
    assert [n_validation(n) for n in (2, 3, 4, 5, 9, 10, 48, 100)] == [1, 1, 1, 1, 1, 2, 9, 20]
    for n in (0, 1):
        with pytest.raises(ValueError):
            n_validation(n)


def test_validation_runners_is_a_function_of_the_set_of_ids():
    ids = [f"r{i:03d}" for i in range(48)]
    held = validation_runners(ids)
    assert len(held) == 9 and held <= set(ids)
    rng = np.random.default_rng(0)
    for _ in range(5):
        shuffled = list(rng.permutation(ids)) + ids[:7]          # any order, duplicates
        assert validation_runners(shuffled) == held
    train, out = split_runners(ids)
    assert out == sorted(held) and sorted(train + out) == ids and not set(train) & held


# ---------------------------------------------------------------- the world and each arm's observed split

@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(test_cohort)
    P = copy.deepcopy(list(training[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("shared_validation_H"))
    LH.gen_logs(P, d)
    held = validation_runners(p.runner_id for p in P)
    assert len(held) == 1
    return {"P": P, "d": d, "held": held, "tmp": tmp_path_factory}


def _indexed(targets):
    return np.arange(len(targets), dtype=np.float32)


def _sequence(mod_name):
    def run(P, d, seed=42):
        import keras
        mod = __import__(f"src.models.{mod_name}", fromlist=["x"])
        cls = mod.SASRecRecommender if "sasrec" in mod_name else mod.TransformerRecommender
        built, cap = {}, {}
        real = mod.build_training_data

        def build(*a, **k):
            out = list(real(*a, **k))
            built["rids"] = np.asarray(out[3]) if len(out) > 3 else None
            out[2] = _indexed(out[2])
            return tuple(out)

        def fit(self, *a, **k):
            cap.update(k)
            raise _Stop()
        rec = cls()
        with LH.patched(mod, "build_training_data", build), LH.patched(keras.Model, "fit", fit), LH.quiet():
            with contextlib.suppress(_Stop):
                rec.train(list(P), d)
        assert "validation_data" in cap, f"{mod_name}: fit was given no validation_data ({sorted(cap)})"
        rids = built["rids"]
        val, train = cap["validation_data"][1].astype(int), np.asarray(cap["y"]).astype(int)
        st = rec.normalization
        stats = {"mean": st["mean"], "sd": st["sd"], "n_tokens": st["n_tokens"], "runner_ids": st["runner_ids"]}
        return rids, train, val, stats
    return run


def _two_tower(P, d, seed=42, tmp=None):
    from src.training import two_tower_pretrain as ttp
    cap = {"train": [], "val": [], "stats": None, "rids": None, "epoch": 0, "phase": None}
    real = ttp._build_numpy_dataset

    def build(*a, **k):
        out = list(real(*a, **k))
        cap["rids"] = np.asarray(out[6]) if len(out) > 6 else None   # 7 arrays
        out[5] = _indexed(out[5])
        return tuple(out)

    # the spies read the target however it is passed, and record by epoch; an epoch's
    # validation targets are concatenated over its calls, so a correct batched, size-weighted validation pass
    # passes. A training call after a validation call opens the next epoch; the run stops as epoch 2 opens.
    def _target(args, kwargs):
        return np.asarray(kwargs["target"] if "target" in kwargs else args[-1]).astype(int)

    def tb(this, *args, **kwargs):
        if cap["phase"] != "train":
            cap["epoch"] += 1
            cap["phase"] = "train"
            if cap["epoch"] == 2:
                raise _Stop()
        cap["train"].append(_target(args, kwargs))
        return tf.constant(0.0, tf.float32)

    def vl(this, *args, **kwargs):
        cap["phase"] = "val"
        cap["val"].append(_target(args, kwargs))
        return 1.0
    patches = [(ttp, "TRAINING_DIR", d), (ttp, "load_profiles", lambda *a, **k: list(P)),
               (ttp, "build_training_split", lambda ps: (list(ps), [])), (ttp, "_build_numpy_dataset", build),
               (ttp, "expected_pretrain_manifest", lambda *a, **k: {}),
               (ttp, "save_normalization", lambda stats, *a, **k: cap.update(stats=dict(stats))),
               (ttp.TwoTowerPretrain, "_train_batch", tb), (ttp.TwoTowerPretrain, "_validation_loss", vl)]
    for k in ("SPLIT_LOG_PATH", "REPORT_PATH", "RUNNER_WEIGHTS", "PLAN_WEIGHTS", "NORMALIZATION_PATH"):
        patches.append((ttp, k, os.path.join(tmp, k.lower() + (".weights.h5" if "WEIGHTS" in k else ""))))
    for name in ("_write_split_log", "_generate_training_logs", "remove_pretrain_manifest", "write_pretrain_manifest"):
        patches.append((ttp, name, lambda *a, **k: None))
    with contextlib.ExitStack() as es:
        for obj, name, value in patches:
            es.enter_context(LH.patched(obj, name, value))
        es.enter_context(LH.quiet())
        es.enter_context(LH.without_constant_column_check())   # a small fixture; the constant-column check is pinned elsewhere
        with contextlib.suppress(_Stop):
            ttp.TwoTowerPretrain(seed=seed).run()
    assert cap["rids"] is not None, "two_tower's builder returns no per-row runner ids"
    assert cap["val"], "two_tower: no validation pass in epoch 1"
    return (cap["rids"], np.concatenate(cap["train"]), np.concatenate(cap["val"]),
            {k: v for k, v in cap["stats"].items()})


def _tfn(build_rec, transform=None, stream=None):
    """One TFN-family arm: build_rec(seed) -> (recommender, graph attr, scorer attr). The scorer runs one epoch
    with its weight update disabled; its objective reports each call's targets (row indices): every training
    batch's, then the validation pass's."""
    def run(P, d, seed=42):
        from src.models.tfn import cross_attention_scorer as cas
        rec, g_attr, s_attr = build_rec(seed)
        scorer = getattr(rec, s_attr)
        if stream is not None:
            scorer.seed_training_stream(seed + stream)
        cap = {"y": []}
        real_train, real_obj = scorer.train, scorer._objective

        def train(R, Pf, y, *a, **k):
            cap["rids"] = np.asarray(k.get("groups"))
            return real_train(R, Pf, _indexed(y), *a, **k)

        def objective(scores, y, cache):
            cap["y"].append(np.asarray(y).astype(int))
            return real_obj(scores, y, cache)
        scorer.train, scorer._objective, scorer._adam_update = train, objective, lambda grads: None
        profiles = list(P) if transform is None else [transform(p) for p in P]
        with LH.patched(cas, "MAX_EPOCHS", 1), LH.quiet():
            rec.train(profiles, d, graph_pool=list(profiles))
        rids = cap["rids"]
        train, val = np.concatenate(cap["y"][:-1]), cap["y"][-1]
        held = set(rids[val])
        kept = [p.runner_id for p in P if p.runner_id not in held]
        stats = {name: getattr(scorer, name) for name in cas.STANDARDIZATION_NAMES}
        stats["profile_features"] = np.stack([rec._profile_features[r] for r in kept])
        graph = getattr(rec, g_attr)
        if graph.n_runners:
            stats["graph"] = np.stack([graph.encode(r) for r in kept])
        return rids, train, val, stats
    return run


def _tfn_config(label):
    def build(seed):
        from src.models.tfn import tfn_recommender as tfr
        config = tfr.TFNConfig.tfn() if label in ("TFN-no-fitness", "TFN-no-constraint", "TFN-replicate") else \
            next(c for c in tfr.ALL_CONFIGS if c.label == label)
        rec = tfr.TFNRecommender(config=config, random_seed=seed)
        rec.graph_encoder = gf.small_graph(seed)   # a pool of N_RUNNERS - 1 runners
        return rec, "graph_encoder", "scorer"
    return build


def _no_physio(seed):
    from src.simulation import tfn_no_physio_simulation as nps
    rec = nps.TFNNoPhysioRecommender(random_seed=seed)
    rec._graph_encoder = gf.small_graph(seed)   # a pool of N_RUNNERS - 1 runners
    return rec, "_graph_encoder", "_scorer"


def _zero_fitness(p):
    from src.simulation.tfn_no_fitness_simulation import _zero_fitness_features
    return _zero_fitness_features(p)


def _arms():
    from src.models.tfn.tfn_recommender import ALL_CONFIGS
    arms = {"sasrec": _sequence("sasrec.sasrec_recommender"),
            "transformer": _sequence("transformer.transformer_recommender"), "two_tower": "two_tower"}
    for c in ALL_CONFIGS:
        if c.use_scorer:
            arms[c.label] = _tfn(_tfn_config(c.label))
    arms["TFN-replicate"] = _tfn(_tfn_config("TFN-replicate"), stream=500)
    arms["TFN-no-fitness"] = _tfn(_tfn_config("TFN-no-fitness"), transform=_zero_fitness)
    arms["TFN-no-constraint"] = _tfn(_tfn_config("TFN-no-constraint"))
    arms["TFN-no-physio"] = _tfn(_no_physio)
    return arms


ARMS = _arms()
# The 14 arms and configurations: TFN-B, logreg, xgb, the heuristic and the oracle select no
# epoch on held-out data
assert len(ARMS) == 14


def _run(arm, P, d, seed=42, tmp=None):
    fn = ARMS[arm]
    if fn == "two_tower":
        return _two_tower(P, d, seed=seed, tmp=str(tmp.mktemp("tt")))
    return fn(P, d, seed=seed)


# ---------------------------------------------------------------- (2) the same runners

@pytest.mark.parametrize("arm", list(ARMS))
def test_every_early_stopping_arm_validates_on_the_shared_runners_rows(world, arm):
    rids, train, val, _ = _run(arm, world["P"], world["d"], tmp=world["tmp"])
    n = len(rids)
    want_val = np.flatnonzero(np.isin(rids, sorted(world["held"])))
    assert sorted(set(rids[val])) == sorted(world["held"]), f"{arm} validates on {sorted(set(rids[val]))}"
    assert np.array_equal(np.sort(val), want_val), f"{arm}: not every held-out row validates, or others do"
    assert np.array_equal(np.sort(train), np.setdiff1d(np.arange(n), want_val)), (
        f"{arm}: the training rows are not every other row, each once")


# ---------------------------------------------------------------- (3) nothing fitted on the held-out runners

def _perturbed(world, runner_id, name):
    """A copy of the world in which runner_id's profile and logs are changed in fields every arm reads. bmi is
    changed too: TFN-no-fitness's transform zeroes vo2_proxy and the mileage baseline, so
    without a field it keeps, its graph and profile pool could keep the held-out runner and pass."""
    d = str(world["tmp"].mktemp(name))
    for f in os.listdir(world["d"]):
        shutil.copy(os.path.join(world["d"], f), d)
    path = os.path.join(d, f"{runner_id}.json")
    with open(path, encoding="utf-8") as fh:
        entries = json.load(fh)
    for e in entries:
        e["adherence_score"] = round(1.0 - 0.5 * float(e["adherence_score"]), 6)
        e["actual_distance_mi"] = 3.0 * float(e["actual_distance_mi"]) + 1.0
        e["prescribed_weekly_volume_mi"] = 2.0 * float(e["prescribed_weekly_volume_mi"]) + 5.0
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(entries, fh)
    P = copy.deepcopy(world["P"])
    p = next(q for q in P if q.runner_id == runner_id)
    p.vo2_proxy = 2.0 * p.vo2_proxy + 10.0
    p.weekly_mileage_baseline_mi = 3.0 * p.weekly_mileage_baseline_mi + 20.0
    p.bmi = 1.5 * p.bmi + 8.0
    return P, d


def _same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


@pytest.fixture(scope="module")
def perturbed(world):
    held = next(iter(world["held"]))
    other = next(p.runner_id for p in world["P"] if p.runner_id not in world["held"])
    return {"held": _perturbed(world, held, "held_out_changed"), "train": _perturbed(world, other, "training_changed")}


@pytest.mark.parametrize("arm", list(ARMS))
def test_no_held_out_runner_contributes_to_any_fitted_statistic(world, perturbed, arm):
    base = _run(arm, world["P"], world["d"], tmp=world["tmp"])[3]
    held = _run(arm, *perturbed["held"], tmp=world["tmp"])[3]
    control = _run(arm, *perturbed["train"], tmp=world["tmp"])[3]
    assert not _same(base, control), f"{arm}: changing a training runner moved no statistic: the check cannot bite"
    moved = [k for k in base if not np.array_equal(np.asarray(base[k]), np.asarray(held[k]))]
    assert not moved, f"{arm}: the held-out runner's profile and logs moved {moved}"


# ---------------------------------------------------------------- (3b) TFN's load(), as train()

@pytest.mark.parametrize("label", ["TFN", "TFN-noG"])
def test_tfn_load_fits_the_graph_and_profile_features_without_the_held_out_runners(world, test_cohort, tmp_path, label):
    """load() reads the held-out runners train() saved and fits the graph and the profile
    features on the same pool, so two evaluation runners outside the pool are encoded as train() encoded them.
    A scorer saved without the list is refused. Toy fit: one epoch, the weight update disabled."""
    from src.models.tfn import cross_attention_scorer as cas
    from src.models.tfn import tfn_recommender as tfr
    from src.simulation.training_split import build_training_split
    _, evaluation = build_training_split(test_cohort)
    P, E = list(world["P"]), copy.deepcopy(list(evaluation[:2]))
    config = next(c for c in tfr.ALL_CONFIGS if c.label == label)
    rec = tfr.TFNRecommender(config=config, random_seed=42)
    rec.graph_encoder = gf.small_graph()   # a pool of N_RUNNERS - 1 runners
    rec.scorer._adam_update = lambda grads: None
    with LH.patched(cas, "MAX_EPOCHS", 1), LH.quiet():
        rec.train(P + E, world["d"], graph_pool=list(P))
    # train() registers the pool only; the evaluation runners are attached after
    # training, as every TFN driver attaches its scored runners, and load() must encode them as that path does
    rec.attach(E)
    assert rec.held_out_runners == world["held"]
    model_dir = str(tmp_path / "model")
    rec.save(model_dir)
    back = tfr.TFNRecommender(config=config, random_seed=42)
    back.graph_encoder = gf.small_graph()
    with LH.quiet():
        back.load(P + E, model_dir, graph_pool=list(P))
    assert back.held_out_runners == rec.held_out_runners
    for p in P + E:
        r = p.runner_id
        assert np.array_equal(back._profile_features[r], rec._profile_features[r]), (
            f"{label}: {r}'s profile features after load() are not train()'s")
        if config.use_graph:
            assert np.array_equal(back.graph_encoder.encode(r), rec.graph_encoder.encode(r)), (
                f"{label}: {r}'s graph embedding after load() is not train()'s")
    os.remove(os.path.join(model_dir, tfr.HELD_OUT_FILE))
    third = tfr.TFNRecommender(config=config, random_seed=42)
    third.graph_encoder = gf.small_graph()
    with pytest.raises(FileNotFoundError, match="retrain"), LH.quiet():
        third.load(P + E, model_dir, graph_pool=list(P))


# ---------------------------------------------------------------- (4) not with the training seed

def _scorer_validation_rows(cls, seed, stream=None):
    """The rows the TFN scorer validates on, ten synthetic runners of four rows each, at random_seed seed."""
    from src.models.tfn import cross_attention_scorer as cas
    g = np.random.default_rng(0)
    R = g.normal(size=(40, cas.RUNNER_CONTEXT_DIM)).astype(np.float32)
    Pf = g.normal(size=(40, cas.PLAN_DIM)).astype(np.float32)
    groups = np.repeat([f"r{i}" for i in range(10)], 4)
    with LH.quiet():
        s = cls(random_seed=seed)
    if stream is not None:
        s.seed_training_stream(stream)
    seen, real = [], s._objective
    s._objective = lambda scores, y, cache: (seen.append(np.asarray(y).astype(int)), real(scores, y, cache))[1]
    s._adam_update = lambda grads: None
    with LH.patched(cas, "MAX_EPOCHS", 1), LH.quiet():
        s.train(R, Pf, np.arange(40, dtype=np.float32), groups=groups)
    return groups, np.sort(seen[-1])


@pytest.mark.parametrize("cls_name", ["CrossAttentionScorer", "MultiheadCrossAttentionScorer"])
def test_the_tfn_scorers_held_out_runners_do_not_move_with_its_seed_or_stream(cls_name):
    from src.models.tfn.cross_attention_scorer import CrossAttentionScorer
    from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer
    cls = {"CrossAttentionScorer": CrossAttentionScorer,
           "MultiheadCrossAttentionScorer": MultiheadCrossAttentionScorer}[cls_name]
    runs = [_scorer_validation_rows(cls, 42), _scorer_validation_rows(cls, 1042),
            _scorer_validation_rows(cls, 42, stream=542), _scorer_validation_rows(cls, 4042, stream=4542)]
    groups = runs[0][0]
    want = np.flatnonzero(np.isin(groups, sorted(validation_runners(groups))))
    for (_, val), label in zip(runs, ("seed 42", "seed 1042", "seed 42, stream 542", "seed 4042, stream 4542")):
        assert np.array_equal(val, want), f"{cls_name}, {label}: validates on runners {sorted(set(groups[val]))}"


@pytest.mark.parametrize("arm", ["TFN", "TFN-noMh", "TFN-replicate", "TFN-no-physio", "two_tower"])
def test_the_held_out_rows_do_not_move_with_the_training_seed(world, arm):
    runs = [_run(arm, world["P"], world["d"], seed=s, tmp=world["tmp"]) for s in (42, 1042)]
    (r0, _, v0, _), (r1, _, v1, _) = runs
    assert np.array_equal(r0, r1) and np.array_equal(np.sort(v0), np.sort(v1)), (
        f"{arm}: the held-out rows differ between training seeds 42 and 1042")


def test_validation_runners_reads_no_global_random_state():
    ids = [f"r{i:03d}" for i in range(48)]
    got = []
    for s in (0, 1, 2):
        random.seed(s)
        np.random.seed(s)
        tf.random.set_seed(s)
        got.append(validation_runners(ids))
    assert got[0] == got[1] == got[2]
