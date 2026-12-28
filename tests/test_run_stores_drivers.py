"""
Each driver on a confirmatory member, per driver class and prepare path.

Each driver is run twice in its own working directory: the study run (prepare() with no stores) and
a confirmatory run on the stand-in member C (prepare(stores=RunStores.confirmatory(...))). Training is replaced by a
spy at the recommender's train call (a spy may stop each driver at its train call, so no model is fitted), the
week loop by a recorder (no week is simulated), race_day_record.write by a recorder, and the evaluator by one. The
training logs are written for real (the behavior pick is recorded on its way through), and so is every split. TFN's own
scored-runner expression and the three variants' split-log reader run for real (T10).

- T1: no split on a confirmatory run is given a runner of C.
- T2: the training side (the runners whose logs are written, the profiles passed to train restricted to the log
  runners, the held-out runners of those, the behavior picks' runners, two-tower's pretraining runners) equals the study
  run's, id for id.
- T3: the week loop, race_day_record.write and the scoring get exactly C's runners, all 3,000, in store order.
- T4: no training-side input holds a runner of C (the train call's profiles and graph pool, the training logs, the
  two-tower pretraining's dataset, the TFN graph pool and profile-feature reference of a real TFN training).
- T10: TFN's scored-runner site and the three variants' split-log reads score exactly C's runners.
"""

from __future__ import annotations

import os
import shutil
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

from src.data_gen.log_store import LogStore
from src.data_gen.validation_runners import validation_runners
from tests import run_stores_harness as H

pytestmark = pytest.mark.slow


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """S's files, C's store directory, the stand-in range registered and the code check reporting no difference."""
    with H.world_of(tmp_path_factory.mktemp("stores_drivers")) as w:
        yield w


def _run(name, kind, world):
    """One driver's run of `kind` ("study" or "confirmatory") in its own directory; what the spies recorded."""
    from src.evaluation import evaluator
    from src.simulation import harness_action_space, race_day_record, training_split
    from src.training import two_tower_pretrain
    from src.models.tfn import graph_encoder as GE
    from src.models.tfn import tfn_recommender as TR
    from src.simulation import tfn_no_physio_simulation as NP

    here = world.root / f"{kind}_{name}"
    if here.exists():          # a run that raised is not cached; it starts again from a clean directory
        shutil.rmtree(here)
    os.makedirs(here / "data" / "profiles")
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(world.root / "data" / "profiles" / f, here / "data" / "profiles" / f)
    rec = {"split_inputs": [], "train": [], "f2": set(), "pretrain": {}, "weights_profiles": None,
           "weeks": None, "race_day": None, "race_day_stores": "unset", "scored": []}
    cwd = os.getcwd()
    with pytest.MonkeyPatch.context() as mp:
        os.chdir(here)
        try:
            mp.setattr(evaluator, "_PROFILE_INDEX", None)
            module, sim = H.construct(name)

            real_split = training_split.build_training_split

            def split_spy(profiles):
                rec["split_inputs"].append(H.ids(profiles))
                return real_split(profiles)
            for m in (training_split, module, two_tower_pretrain,
                      __import__("src.simulation.tfn_simulation", fromlist=["x"])):
                if hasattr(m, "build_training_split"):
                    mp.setattr(m, "build_training_split", split_spy)

            real_pick = harness_action_space.behavior_pick

            def pick_spy(pool, runner_id, week):
                rec["f2"].add(runner_id)
                return real_pick(pool, runner_id, week)
            for m in (harness_action_space, module, two_tower_pretrain,
                      __import__("src.simulation.tfn_simulation", fromlist=["x"])):
                if hasattr(m, "behavior_pick"):
                    mp.setattr(m, "behavior_pick", pick_spy)

            def train_spy(*args, **kwargs):
                args = list(args)
                if args and not isinstance(args[0], list):      # a class-level spy: args[0] is the recommender
                    args = args[1:]
                profiles = kwargs.get("profiles", args[0] if args else None)
                log_dir = kwargs.get("log_dir", args[1] if len(args) > 1 else None)
                pool = kwargs.get("graph_pool")
                logs = sorted(LogStore(log_dir=log_dir).load_all_runners()) if log_dir else []
                rec["train"].append({"profiles": H.ids(profiles), "pool": None if pool is None else H.ids(pool),
                                     "log_runners": logs})
            if name in ("TFN", "TFN-no-fitness", "TFN-no-constraint"):
                mp.setattr(TR.TFNRecommender, "train", train_spy)
            elif name == "TFN-no-physio":
                mp.setattr(NP.TFNNoPhysioRecommender, "train", train_spy)
            elif name not in H.REFERENCES + ("type_blind", "two_tower"):
                r = H.recommender_of(sim)
                r.train = train_spy
                r.save = lambda *a, **k: None

            if name == "two_tower":
                def weights_spy(profiles):
                    rec["weights_profiles"] = H.ids(profiles)
                sim._load_pretrained_weights = weights_spy

            def week_spy(*args):
                if rec["weeks"] is None:
                    rec["weeks"] = H.ids(args[0])
                return H.fake_metrics(args[-2], args[-1])
            sim._run_week = week_spy

            def write_spy(driver, arm, profiles, replicate_seed, **kw):
                rec["race_day"] = H.ids(profiles)
                rec["race_day_stores"] = kw.get("stores", "absent")
                driver.race_day_file = None
            mp.setattr(race_day_record, "write", write_spy)

            scorer = types.SimpleNamespace(
                evaluate=lambda runner_ids=None, **k: rec["scored"].append(list(runner_ids)) or {},
                export_spss_csv=lambda path=None, runner_ids=None, **k: rec["scored"].append(list(runner_ids)))
            sim.evaluator = sim._evaluator = scorer
            for writer in ("_write_by_type_csv", "_write_by_phase_csv", "_write_full_report"):
                if hasattr(module, writer):
                    mp.setattr(module, writer, lambda *a, **k: None)

            stores = None if kind == "study" else H.confirmatory_stores(world.member_dir)
            with H.quiet():
                if name == "TFN":
                    orchestrator = module.TFNSimulation(seed=42)
                    if stores is None:
                        all_p, training, simulation = orchestrator.prepare()
                        sim.train(all_p, training)
                    else:
                        all_p, training, simulation = orchestrator.prepare(stores=stores)
                        sim.train(all_p, training, stores=orchestrator.stores)
                    sim.simulate(simulation, training, seed=42)
                else:
                    sim.prepare() if stores is None else sim.prepare(stores=stores)
                    if name == "two_tower":
                        def build_spy(all_profiles, stats=None, held_out=None):
                            rec["pretrain"]["dataset_profiles"] = H.ids(all_profiles)
                            rec["pretrain"]["held_out"] = sorted(held_out)
                            raise _Stop
                        mp.setattr(two_tower_pretrain, "_build_numpy_dataset", build_spy)
                        pre = two_tower_pretrain.TwoTowerPretrain(seed=42)
                        try:
                            pre.run() if stores is None else pre.run(stores=stores)
                        except _Stop:
                            pass
                        rec["pretrain"]["log_runners"] = sorted(
                            LogStore(log_dir=two_tower_pretrain.TRAINING_DIR).load_all_runners())
                    sim.simulate(seed=42)
            training_dir = getattr(module, "TRAINING_DIR", None) or getattr(module, "TRAINING_LOG_DIR", None)
            rec["log_runners"] = sorted(LogStore(log_dir=training_dir).load_all_runners()) if training_dir else []
        finally:
            os.chdir(cwd)
    return rec


def _records(name, world):
    if name not in world.cache:
        world.cache[name] = {kind: _run(name, kind, world) for kind in ("study", "confirmatory")}
    return world.cache[name]


# ---------------------------------------------------------------------------------------------------------------
# T1: a confirmatory store is never split
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", H.DRIVERS)
def test_no_split_on_a_confirmatory_run_is_given_a_runner_of_the_member(name, world):
    rec = _records(name, world)["confirmatory"]
    member = set(H.ids(world.member))
    assert rec["split_inputs"], "no split was taken at all"
    for given in rec["split_inputs"]:
        assert not member & set(given), f"a split was given {len(member & set(given))} of the member's runners"
        assert set(given) == set(H.ids(world.study))


# ---------------------------------------------------------------------------------------------------------------
# T2: every arm's training runners are the study cohort's, id for id
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", H.DRIVERS)
def test_the_training_side_of_a_confirmatory_run_is_the_study_runs_id_for_id(name, world):
    recs = _records(name, world)
    study, conf = recs["study"], recs["confirmatory"]
    assert conf["log_runners"] == study["log_runners"]
    assert sorted(conf["f2"]) == sorted(study["f2"])
    if name in H.REFERENCES + ("type_blind",):
        assert conf["train"] == study["train"] == [] and not conf["f2"]
    elif name == "two_tower":   # the driver writes no training logs; its pretraining does
        assert conf["weights_profiles"] == study["weights_profiles"] == H.ids(world.study)
        assert conf["pretrain"] == study["pretrain"]
        assert study["pretrain"]["log_runners"] and study["f2"]
        assert set(study["pretrain"]["held_out"]) == validation_runners(study["pretrain"]["log_runners"])
    else:
        assert study["log_runners"], "the study run wrote no training logs"
        assert validation_runners(conf["log_runners"]) == validation_runners(study["log_runners"])
        assert len(conf["train"]) == len(study["train"]) == 1
        c, s = conf["train"][0], study["train"][0]
        assert c["log_runners"] == s["log_runners"] == study["log_runners"]
        logs = set(s["log_runners"])
        assert [r for r in c["profiles"] if r in logs] == [r for r in s["profiles"] if r in logs]
        assert c["profiles"] == s["profiles"]           # S, in store order, as the study run passes it
        assert c["pool"] == s["pool"]


# ---------------------------------------------------------------------------------------------------------------
# T3: the simulated runners are exactly the member's, all of them, in store order
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", H.DRIVERS)
def test_the_weeks_the_race_day_file_and_the_scoring_get_the_members_runners_in_store_order(name, world):
    rec = _records(name, world)["confirmatory"]
    member = H.ids(world.member)
    assert len(member) == 3000
    assert rec["weeks"] == member
    assert rec["race_day"] == member
    assert rec["race_day_stores"] not in ("unset", "absent", None)
    assert rec["scored"] and all(s == member for s in rec["scored"])


# ---------------------------------------------------------------------------------------------------------------
# T4: no confirmatory runner enters any training-side fit
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", H.DRIVERS)
def test_no_training_side_input_holds_a_runner_of_the_member(name, world):
    rec = _records(name, world)["confirmatory"]
    member = set(H.ids(world.member))
    assert not member & set(rec["log_runners"])
    assert not member & rec["f2"]
    for call in rec["train"]:
        assert not member & set(call["profiles"])
        assert not member & set(call["pool"] or [])
        assert not member & set(call["log_runners"])
    for value in rec["pretrain"].values():
        assert not member & set(value)
    assert not member & set(rec["weights_profiles"] or [])


def test_a_real_tfn_training_fits_its_graph_and_profile_features_on_study_runners_only(world, monkeypatch):
    """The graph pool (GraphEncoder.fit's pool), what it registers, pool_without's pool and the profile features'
    reference, in a real TFN training on a confirmatory run: none holds a runner of C."""
    from src.models.tfn import graph_encoder as GE
    from src.models.tfn import tfn_recommender as TR
    from src.simulation import tfn_simulation as m
    from src.models.tfn.tfn_recommender import ALL_CONFIGS

    seen = {}
    real_fit, real_pool, real_feat = GE.GraphEncoder.fit, TR.pool_without, TR.profile_features_by_runner

    def fit_spy(self, profiles, pool):
        seen.setdefault("registered", []).extend(H.ids(profiles))
        seen.setdefault("pool", []).extend(H.ids(pool))
        return real_fit(self, profiles, pool)

    def pool_spy(profiles, graph_pool, held_out):
        out = real_pool(profiles, graph_pool, held_out)
        seen.setdefault("pool_without", []).extend(H.ids(out or []))
        return out

    def feat_spy(profiles, pool=None):
        seen.setdefault("feature_reference", []).extend(H.ids(pool or profiles))
        return real_feat(profiles, pool)
    monkeypatch.setattr(GE.GraphEncoder, "fit", fit_spy)
    monkeypatch.setattr(TR, "pool_without", pool_spy)
    monkeypatch.setattr(TR, "profile_features_by_runner", feat_spy)
    here = world.root / "t4_tfn_real"
    os.makedirs(here / "data" / "profiles")
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(world.root / "data" / "profiles" / f, here / "data" / "profiles" / f)
    monkeypatch.chdir(here)
    stores = H.confirmatory_stores(world.member_dir)
    with H.quiet():
        orchestrator = m.TFNSimulation(seed=42)
        all_p, training, _ = orchestrator.prepare(stores=stores)
        sim = m.TFNConfigSimulation(next(c for c in ALL_CONFIGS if c.label == "TFN"), seed=42, label="TFN")
        sim.train(all_p, training, stores=orchestrator.stores)
    member = set(H.ids(world.member))
    assert set(seen) == {"registered", "pool", "pool_without", "feature_reference"}
    for key, value in seen.items():
        assert value and not member & set(value), key
    assert set(seen["registered"]) == set(H.ids(training))          # the pool only
    assert not any(sim.recommender.is_registered(r) for r in member)


# ---------------------------------------------------------------------------------------------------------------
# T10: TFN's scored-runner sites
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ("TFN",) + H.TFN_VARIANTS)
def test_tfns_scored_runner_sites_score_exactly_the_members_runners(name, world):
    rec = _records(name, world)
    assert rec["confirmatory"]["scored"] == [H.ids(world.member)] * 2      # evaluate, then the SPSS export
    study_scored = [r for r in H.ids(world.study) if r not in set(rec["study"]["log_runners"])]
    assert all(set(s) == set(study_scored) for s in rec["study"]["scored"])
