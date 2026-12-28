"""
RunStores, its guards, TFN's attachment, the refusals, the manifests, the evaluator, the matrix and the fingerprint
check.

S is the study cohort built at the study's seeds under a temporary directory; C is a 3,000-runner stand-in member
written through the test-only override (tests/run_stores_harness.py). The declared confirmatory range is never
generated or read.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pytest

from src.data_gen import profile_generator as pg
from src.data_gen.profile_loader import load_profiles
from src.evaluation import estimand as E
from tests import run_stores_harness as H


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with H.world_of(tmp_path_factory.mktemp("stores")) as w:
        yield w


def _copy_store(world, name: str) -> str:
    """A copy of C's store directory, to plant a defect in."""
    out = os.path.join(str(world.root), name)
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(world.member_dir, out)
    return out


def _rewrite(store: str, record_edit=None, profiles_edit=None) -> None:
    """Edit a store copy's provenance record and/or profiles.json; the record's outputs_sha256 then names the new
    profiles.json bytes, so only the planted condition is broken."""
    jp, rp_ = os.path.join(store, "profiles.json"), os.path.join(store, pg.PROVENANCE_FILENAME)
    if profiles_edit is not None:
        with open(jp, "rb") as f:
            data = f.read()
        with open(jp, "wb") as f:
            f.write(profiles_edit(data))
    with open(rp_, encoding="utf-8") as f:
        record = json.load(f)
    with open(jp, "rb") as f:
        record["outputs_sha256"]["profiles.json"] = hashlib.sha256(f.read()).hexdigest()
    if record_edit is not None:
        record_edit(record)
    with open(rp_, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------------------------------------------
# The guards
# ---------------------------------------------------------------------------------------------------------------

def test_the_split_the_held_out_draw_and_the_behavior_pick_refuse_a_registered_stand_in_runner(world):
    from src.data_gen import evaluation_ranges as ER
    from src.data_gen.validation_runners import validation_runners
    from src.simulation import harness_action_space as HA
    from src.simulation import training_split
    from src.data_gen.plan_catalog import build_plan_catalog
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    with pytest.raises(ER.EvaluationOnlyRunner):
        training_split.build_training_split(world.member)
    with pytest.raises(ER.EvaluationOnlyRunner):
        validation_runners(H.ids(world.member[:48]))
    p, q = world.member[0], world.study[0]
    with pytest.raises(ER.EvaluationOnlyRunner):
        HA.behavior_pick(build_plan_catalog(1, MARATHON_PHASE_SCHEDULE[1], p), p.runner_id, 1)
    assert HA.behavior_pick(build_plan_catalog(1, MARATHON_PHASE_SCHEDULE[1], q), q.runner_id, 1)
    # a mixed list is refused as well, and the study cohort is not (the ranges are disjoint)
    with pytest.raises(ER.EvaluationOnlyRunner):
        validation_runners(H.ids(world.study[:47]) + [p.runner_id])
    training, simulation = training_split.build_training_split(world.study)
    assert len(training) == 48 and len(simulation) == 2952
    assert len(validation_runners(H.ids(training))) == 9


def test_a_stand_in_range_is_registered_by_the_override_only_and_never_over_the_filed_range():
    from src.data_gen import evaluation_ranges as ER
    with pytest.raises(TypeError):
        with ER.stand_in_range(6_000_000, 10, test_only_override=object()):
            pass
    with pytest.raises(ValueError):
        with ER.stand_in_range(pg.CONFIRMATORY_FIRST_INDEX - 5, 10, test_only_override=pg.TEST_ONLY_OVERRIDE):
            pass
    before = ER.stand_in_ranges()
    with ER.stand_in_range(6_000_000, 10, test_only_override=pg.TEST_ONLY_OVERRIDE):
        assert ER.is_evaluation_only("r6000009") and not ER.is_evaluation_only("r6000010")
    assert ER.stand_in_ranges() == before
    assert ER.is_evaluation_only(f"r{pg.CONFIRMATORY_FIRST_INDEX}")      # the declared range, by its index only
    assert not ER.is_evaluation_only("r02999")


# ---------------------------------------------------------------------------------------------------------------
# TFN's attachment
# ---------------------------------------------------------------------------------------------------------------

def _pool_and_scored(world):
    from src.data_gen.validation_runners import validation_runners
    from src.simulation import training_split
    training, simulation = training_split.build_training_split(world.study)
    held = validation_runners(H.ids(training))
    pool = [p for p in training if p.runner_id not in held]
    return training, pool, simulation[:200] + world.member[:60]


def test_a_runner_attached_after_the_fit_has_the_features_and_edges_a_registration_at_the_fit_gives(world):
    from src.models.tfn.graph_encoder import GraphEncoder
    training, pool, scored = _pool_and_scored(world)
    at_fit, late = GraphEncoder(random_seed=42), GraphEncoder(random_seed=42)
    with H.quiet():
        at_fit.fit(training + scored, pool=pool)           # every runner registered at the fit
        late.fit(training, pool=pool)                      # the pool only, then attached
    assert not any(r in late._runner_index for r in H.ids(scored))
    late.attach(scored)
    for p in training + scored:
        a, b = at_fit._features[at_fit._runner_index[p.runner_id]], late._features[late._runner_index[p.runner_id]]
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
        (na, da), (nb, db) = at_fit._edges[p.runner_id], late._edges[p.runner_id]
        assert na.tobytes() == nb.tobytes() and da.tobytes() == db.tobytes()
    for name in ("col_min", "col_max", "_X_pool", "sigma2"):
        assert np.asarray(getattr(at_fit, name)).tobytes() == np.asarray(getattr(late, name)).tobytes()
    with pytest.raises(ValueError):
        late.attach(scored[:1])                            # attached twice
    with pytest.raises(ValueError):
        late.attach(training[:1])                          # a pool runner


def test_the_profile_features_of_an_attached_runner_equal_those_computed_with_every_runner(world):
    from src.models.tfn.tfn_recommender import profile_features_by_runner
    training, pool, scored = _pool_and_scored(world)
    together = profile_features_by_runner(training + scored, pool)
    apart = {**profile_features_by_runner(training, pool), **profile_features_by_runner(scored, pool)}
    assert sorted(together) == sorted(apart)
    for rid in together:
        assert together[rid].dtype == apart[rid].dtype and together[rid].tobytes() == apart[rid].tobytes()


def test_the_recommender_attaches_after_training_and_refuses_before_twice_and_a_pool_runner(world):
    from src.models.tfn.tfn_recommender import ALL_CONFIGS, TFNRecommender, profile_features_by_runner
    training, pool, scored = _pool_and_scored(world)
    rec = TFNRecommender(config=next(c for c in ALL_CONFIGS if c.label == "TFN"), random_seed=42)
    assert not rec.attach_ready()
    with pytest.raises(RuntimeError):
        rec.attach(scored)
    with H.quiet():
        rec._begin_attach(training, pool)
        rec.graph_encoder.fit(training, pool=pool)
        rec._profile_features = profile_features_by_runner(training, pool)
    assert rec.attach_ready() and all(rec.is_registered(r) for r in H.ids(training))
    assert not any(rec.is_registered(r) for r in H.ids(scored))
    rec.attach(scored)
    assert all(rec.is_registered(r) for r in H.ids(scored))
    assert set(rec._profile_features) == set(H.ids(training + scored))
    for bad in (scored[:1], training[:1], scored[:1] + scored[:1]):
        with pytest.raises(ValueError):
            rec.attach(bad)


@pytest.mark.parametrize("name", ("TFN",) + H.TFN_VARIANTS)
def test_every_tfn_driver_attaches_exactly_its_unregistered_scored_runners_after_training(name, world, tmp_path,
                                                                                          monkeypatch):
    from src.simulation import race_day_record
    monkeypatch.chdir(tmp_path)
    module, sim = H.construct(name)
    attached, pool = [], set(H.ids(world.study[:5]))
    fake = types.SimpleNamespace(
        attach_ready=lambda: True, is_registered=lambda r: r in pool or r in {p.runner_id for p in attached},
        attach=lambda profiles: attached.extend(profiles), select_plan=H.stub_select, uq_wrapper=None,
        _uq_wrapper=None, config=None)
    sim.recommender = sim._recommender = fake
    sim._run_week = lambda *a: H.fake_metrics(a[-2], a[-1])
    monkeypatch.setattr(race_day_record, "write", lambda *a, **k: None)
    sim._evaluate_and_export = lambda *a, **k: {}
    runners = world.study[:5] + world.study[100:103]
    with H.quiet():
        if name == "TFN":
            sim.simulate(runners, [], seed=42)
            sim.simulate(runners, [], seed=43)             # a second replicate attaches nothing again
        else:
            sim._split = ([], runners)
            sim.simulate(seed=42)
            sim.simulate(seed=43)
    assert H.ids(attached) == H.ids(world.study[100:103])
    if name == "TFN-no-fitness":
        from src.simulation.tfn_no_fitness_simulation import _zero_fitness_features
        assert [dataclasses.asdict(p) for p in attached] == \
            [dataclasses.asdict(_zero_fitness_features(p)) for p in world.study[100:103]]


# ---------------------------------------------------------------------------------------------------------------
# The refusals (the nine refusal conditions; the week loop outside the streams is below)
# ---------------------------------------------------------------------------------------------------------------

def test_the_stand_in_member_is_accepted_and_the_constructors_are_the_only_way_in(world):
    from src.simulation import run_stores
    stores = H.confirmatory_stores(world.member_dir)
    assert stores.cohort == "confirmatory" and stores.member == H.MEMBER
    assert H.ids(stores.simulation) == H.ids(world.member)
    assert stores.streams_seed == H.STAND_IN_SEED
    assert H.ids(stores.study_profiles) == H.ids(world.study)
    with pytest.raises(TypeError):
        run_stores.RunStores(object(), cohort="confirmatory")
    with pytest.raises(AttributeError):
        stores.cohort = "study"
    study = run_stores.RunStores.study()
    assert study.cohort == "study" and study.member is None and study.streams_seed is None
    assert H.ids(study.training) == H.ids(stores.training)


def test_refused_1_the_record_names_another_member(world):
    from src.simulation import run_stores
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(1\)"):
        H.confirmatory_stores(world.member_dir, member="C350-turnover")


def test_refused_2_the_world_or_c_is_not_the_members(world):
    from src.simulation import run_stores
    for world_, c in (("monotone", 300.0), ("turnover", 350.0)):
        with pytest.raises(run_stores.RunStoresRefused, match=r"\(2\)"):
            run_stores.RunStores.confirmatory(H.MEMBER, world.member_dir, world=world_,
                                              central_optimum_au_per_day=c,
                                              test_only_override=pg.TEST_ONLY_OVERRIDE)


def test_refused_3_the_store_is_not_the_bytes_its_record_names(world):
    from src.simulation import run_stores
    store = _copy_store(world, "plant3")
    with open(os.path.join(store, "profiles.json"), "ab") as f:
        f.write(b" ")
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(3\)"):
        H.confirmatory_stores(store)


def test_refused_4_n_is_not_the_records_or_confirmatory_size(world):
    from src.simulation import run_stores
    store = _copy_store(world, "plant4")
    _rewrite(store, record_edit=lambda r: r["confirmatory"].__setitem__("n", 2_999))
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(4\)"):
        H.confirmatory_stores(store)


def test_refused_5_a_runner_outside_the_filed_and_registered_ranges(world):
    from src.simulation import run_stores
    store = _copy_store(world, "plant5")
    _rewrite(store, profiles_edit=lambda d: d.replace(b'"r5000017"', b'"r6000017"', 1))
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(5\)"):
        H.confirmatory_stores(store)


def test_refused_6_the_seed_is_not_the_filed_one_or_a_stand_ins_under_the_override(world, monkeypatch):
    from src.simulation import run_stores
    store = _copy_store(world, "plant6")
    _rewrite(store, record_edit=lambda r: r["confirmatory"].__setitem__("seed", None))
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(6\)"):
        H.confirmatory_stores(store)
    # Without the override a stand-in is refused at (5) first; with (5) admitted by a test double (the stand-in
    # range read as the filed one), the stand-in's seed is refused at (6)
    monkeypatch.setattr(pg, "in_confirmatory_range", lambda index: index is not None and
                        H.STAND_IN_FIRST_INDEX <= index < H.STAND_IN_FIRST_INDEX + H.STAND_IN_SIZE)
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(6\)"):
        run_stores.RunStores.confirmatory(H.MEMBER, world.member_dir, world="turnover",
                                          central_optimum_au_per_day=300.0)


def test_refused_7_the_records_override_flag_without_the_override(world, monkeypatch):
    from src.simulation import run_stores
    store = _copy_store(world, "plant7")
    _rewrite(store, record_edit=lambda r: r["confirmatory"].__setitem__("seed", pg.CONFIRMATORY_SEED))
    monkeypatch.setattr(pg, "in_confirmatory_range", lambda index: index is not None and
                        H.STAND_IN_FIRST_INDEX <= index < H.STAND_IN_FIRST_INDEX + H.STAND_IN_SIZE)
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(7\)"):
        run_stores.RunStores.confirmatory(H.MEMBER, store, world="turnover", central_optimum_au_per_day=300.0)


def test_refused_8_a_runner_of_the_member_in_the_study_store(world, monkeypatch, tmp_path):
    """(8) is unreachable while (5) and the split's guard hold (a member's runner is in a range, no study runner is),
    so the split's guard is switched off by a test double to show (8) refuses on its own."""
    from src.simulation import run_stores, training_split
    from src.data_gen import evaluation_ranges as ER
    study_dir = tmp_path / "study"
    os.makedirs(study_dir)
    with open(world.root / "data" / "profiles" / "profiles.json", "rb") as f:
        data = f.read()
    shared = world.member[7].runner_id
    victim = H.ids(training_split.build_training_split(world.study)[1])[0]
    (study_dir / "profiles.json").write_bytes(data.replace(f'"{victim}"'.encode(), f'"{shared}"'.encode(), 1))
    monkeypatch.setattr(training_split, "evaluation_ranges",
                        types.SimpleNamespace(refuse_evaluation_only=lambda ids, where: None))
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(8\)"):
        H.confirmatory_stores(world.member_dir, study_path=str(study_dir / "profiles.json"))
    assert ER.is_evaluation_only(shared)


def test_refused_9_the_code_is_not_src_at_the_stores_recorded_commit(world, monkeypatch):
    from src.simulation import run_stores
    monkeypatch.setattr(run_stores, "src_differs_from_commit", lambda commit, root=None: ["src/x.py differs"])
    with pytest.raises(run_stores.RunStoresRefused, match=r"\(9\)"):
        H.confirmatory_stores(world.member_dir)


def test_a_reference_rung_is_refused_on_a_confirmatory_run(world):
    from src.simulation import run_stores
    with pytest.raises(run_stores.RunStoresRefused, match="rung"):
        H.confirmatory_stores(world.member_dir, rung="R1")


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def test_src_is_compared_with_src_at_the_recorded_commit_and_committed_logs_do_not_refuse(tmp_path, monkeypatch):
    """The member-run code check on a repository of its own."""
    from src.simulation import run_stores
    monkeypatch.setattr(run_stores, "src_differs_from_commit", H.real_src_differs_from_commit())
    root = tmp_path / "repo"
    os.makedirs(root / "src")
    os.makedirs(root / "notes")
    (root / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "c0")
    c0 = _git(root, "rev-parse", "HEAD")
    assert run_stores.src_differs_from_commit(c0, str(root)) == []
    (root / "notes" / "run.txt").write_text("a run's log\n", encoding="utf-8")         # a committed log moves HEAD
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "c1")
    assert run_stores.src_differs_from_commit(c0, str(root)) == []
    (root / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")                      # a tracked change
    assert run_stores.src_differs_from_commit(c0, str(root))
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-am", "c2")  # committed: still not c0
    assert run_stores.src_differs_from_commit(c0, str(root))
    c2 = _git(root, "rev-parse", "HEAD")
    assert run_stores.src_differs_from_commit(c2, str(root)) == []
    (root / "src" / "b.py").write_text("y = 1\n", encoding="utf-8")                      # untracked code
    assert run_stores.src_differs_from_commit(c2, str(root))
    os.remove(root / "src" / "b.py")
    assert run_stores.src_differs_from_commit("0" * 40, str(root))                       # not in the repository


# ---------------------------------------------------------------------------------------------------------------
# Both stores in the manifests; the week loop inside the streams; the evaluator's index
# ---------------------------------------------------------------------------------------------------------------

def _heuristic_run(world, here, stores, n=3, reset_index=True):
    """A real heuristic run (nothing trains) of n runners of the stores' simulation, selection as the heuristic's.
    The evaluator's process index is emptied first unless reset_index is False."""
    from src.evaluation import evaluator
    if reset_index:
        evaluator._PROFILE_INDEX = None
    os.makedirs(here, exist_ok=True)
    os.makedirs(os.path.join(here, "data", "profiles"), exist_ok=True)
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(world.root / "data" / "profiles" / f, os.path.join(here, "data", "profiles", f))
    cwd = os.getcwd()
    os.chdir(here)
    try:
        _, sim = H.construct("heuristic")
        with H.quiet():
            sim.prepare(stores=stores)
            sim._simulation = sim._simulation[:n]
            sim.simulate(seed=42)
        return sim
    finally:
        os.chdir(cwd)


def test_a_confirmatory_runs_manifests_carry_both_stores(world, tmp_path, monkeypatch):
    from src.evaluation import evaluator
    from src.simulation import run_stores
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    stores = H.confirmatory_stores(world.member_dir)
    sim = _heuristic_run(world, str(tmp_path / "run"), stores)
    path = tmp_path / "run" / sim.race_day_file
    rf = E.read_runner_file(path, member=H.MEMBER, cohort="confirmatory", arm="heuristic", seed_pair=(42, 42))
    assert [r.runner_id for r in rf.rows] == H.ids(world.member[:3])
    for manifest_file in (E.manifest_path(path), E.manifest_path(tmp_path / "run" / sim.panel_file)):
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert manifest["training_store"] == stores.training_store
        assert manifest["simulation_store"] == stores.simulation_store
        assert manifest["simulation_store"]["cohort"] == "confirmatory"
        assert manifest["simulation_store"]["member"] == H.MEMBER
        assert manifest["simulation_store"]["seed"] == H.STAND_IN_SEED
        assert manifest["simulation_store"]["test_only_override"] is True
        assert manifest["training_store"]["profiles_json_sha256"] == hashlib.sha256(
            (world.root / "data" / "profiles" / "profiles.json").read_bytes()).hexdigest()
        assert "training_fingerprint" in manifest
    # the flag is on, so the off-state is set here; off, a study run at the default records
    # neither block.
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    study_sim = _heuristic_run(world, str(tmp_path / "study"), None)
    smanifest = json.loads(E.manifest_path(tmp_path / "study" / study_sim.race_day_file).read_text(encoding="utf-8"))
    assert not {"training_store", "simulation_store", "training_fingerprint"} & set(smanifest)


def test_on_a_study_run_the_blocks_are_written_only_with_the_flag_on(world, tmp_path, monkeypatch):
    from src.evaluation import evaluator
    from src.simulation import run_stores
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", True)
    sim = _heuristic_run(world, str(tmp_path / "study_on"), None)
    manifest = json.loads(E.manifest_path(tmp_path / "study_on" / sim.race_day_file).read_text(encoding="utf-8"))
    assert manifest["simulation_store"]["cohort"] == "study"
    assert {"path", "profiles_json_sha256", "recorded_profiles_json_sha256", "split_sha256",
            "training_ids_sha256"} <= set(manifest["training_store"])
    assert "evaluation_ids_sha256" in manifest["simulation_store"]


def test_a_confirmatory_run_whose_week_loop_is_outside_the_streams_is_refused(world, tmp_path, monkeypatch):
    from src.evaluation import evaluator
    from src.simulation import run_stores
    import contextlib
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    stores = H.confirmatory_stores(world.member_dir)
    monkeypatch.setattr(run_stores, "weeks", lambda driver: contextlib.nullcontext())
    with pytest.raises(E.RecordRefused, match="streams"):
        _heuristic_run(world, str(tmp_path / "outside"), stores)


def test_the_weeks_run_inside_the_members_streams_and_the_training_side_outside(world):
    from src.simulation import runner_physiology as rp
    stores = H.confirmatory_stores(world.member_dir)
    seen = []
    with stores.simulation_streams():
        seen.append((pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED))
    outside = (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED)
    assert seen == [(H.STAND_IN_SEED,) * 3] and H.STAND_IN_SEED not in outside
    assert stores.take_weeks_in_streams() is True and stores.take_weeks_in_streams() is False


def _rows(ids_):
    return tuple(E.RunnerRow(runner_id=r, raceday_performance=1.0, floored_raceday=False,
                             min_start_of_day_performance=0.5, vdot0=50.0) for r in ids_)


def _write_member(directory, provenance_of):
    for cohort, ids_ in (("study", ["r00001", "r00002"]), ("confirmatory", ["r5000001", "r5000002"])):
        for pair in E.SEED_PAIRS:
            E.write_runner_file(directory, E.RunnerFile(arm="logreg", member=H.MEMBER, cohort=cohort, seed_pair=pair,
                                                        rows=_rows(ids_)), provenance=provenance_of(cohort, pair))


def test_load_member_refuses_cohorts_naming_different_training_stores_or_fingerprints(tmp_path):
    block = {"path": "data/profiles/profiles.json", "profiles_json_sha256": "a" * 64}
    other = dict(block, profiles_json_sha256="b" * 64)
    fp = {"model_sha256": "m", "training_logs_sha256": "l"}
    cases = {
        "both": (lambda c, p: {"training_store": block, "training_fingerprint": fp}, None),
        "neither": (lambda c, p: {}, None),
        "one_cohort": (lambda c, p: {"training_store": block} if c == "confirmatory" else {}, "training stores"),
        "different": (lambda c, p: {"training_store": block if c == "study" else other}, "training stores"),
        "fingerprint": (lambda c, p: {"training_store": block,
                                      "training_fingerprint": fp if c == "study" or p != E.SEED_PAIRS[2]
                                      else dict(fp, model_sha256="m2")}, "fingerprints"),
    }
    for name, (prov, refused) in cases.items():
        d = tmp_path / name
        os.makedirs(d)
        _write_member(d, prov)
        if refused is None:
            records = E.load_member(d, member=H.MEMBER, arms=["logreg"])
            assert records.confirmatory.runner_ids == ("r5000001", "r5000002")
        else:
            with pytest.raises(E.RecordRefused, match=refused):
                E.load_member(d, member=H.MEMBER, arms=["logreg"])


def test_the_evaluator_indexes_the_runners_a_confirmatory_run_scored(world, tmp_path, monkeypatch):
    from src.evaluation import evaluator
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    cwd = os.getcwd()
    os.chdir(world.root)
    try:
        first = evaluator._profile_index()                     # the process's first index: S, the lazy load
    finally:
        os.chdir(cwd)
    assert set(first) == set(H.ids(world.study))
    stores = H.confirmatory_stores(world.member_dir)
    sim = _heuristic_run(world, str(tmp_path / "run"), stores, reset_index=False)
    assert set(evaluator._profile_index()) == set(H.ids(world.member))
    spss = tmp_path / "run" / sim.eval_dir / "spss_export.csv"
    text = spss.read_text(encoding="utf-8")
    assert all(r in text for r in H.ids(world.member[:3]))


# ---------------------------------------------------------------------------------------------------------------
# The matrix; the retry rule
# ---------------------------------------------------------------------------------------------------------------

def _frozen_of(world):
    from src.simulation import training_split
    root = world.root / "data" / "profiles"
    training, simulation = training_split.build_training_split(world.study)
    return {"profiles.json": hashlib.sha256((root / "profiles.json").read_bytes()).hexdigest(),
            "profiles.csv": hashlib.sha256((root / "profiles.csv").read_bytes()).hexdigest(),
            "split": hashlib.sha256(json.dumps([H.ids(training), H.ids(simulation)]).encode()).hexdigest()}, \
        H.ids(simulation)


def test_the_matrix_checks_s_against_frozen_and_c_against_its_record(world, monkeypatch):
    from src.simulation import replicate_matrix as M
    frozen, study_sim = _frozen_of(world)
    monkeypatch.setattr(M, "FROZEN", frozen)
    monkeypatch.chdir(world.root)
    stores = H.confirmatory_stores(world.member_dir)
    arm = types.SimpleNamespace(stores=stores, simulation_ids=H.ids(world.member))
    out = M._check_inputs(arm)
    assert out["sim_ids"] == H.ids(world.member)
    assert out["split"]["sha256"] == frozen["split"]
    assert out["training_store"] == stores.training_store and out["simulation_store"] == stores.simulation_store
    arm.simulation_ids = H.ids(world.member)[::-1]
    with pytest.raises(RuntimeError, match="member's store"):
        M._check_inputs(arm)
    arm.simulation_ids = study_sim
    with pytest.raises(RuntimeError, match="member's store"):
        M._check_inputs(arm)
    monkeypatch.setattr(M, "FROZEN", dict(frozen, split="0" * 64))
    arm.simulation_ids = H.ids(world.member)
    with pytest.raises(RuntimeError, match="frozen split"):
        M._check_inputs(arm)
    # a study arm at the default is checked as before and records no block (RECORD_STUDY_STORE_BLOCKS off;
    # the flag is on, so the off-state is set here, and the on-state follows)
    from src.simulation import run_stores
    monkeypatch.setattr(M, "FROZEN", frozen)
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    study = M._check_inputs(types.SimpleNamespace(simulation_ids=study_sim))
    assert set(study) == {"cohort", "split", "sim_ids"} and study["sim_ids"] == study_sim
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", True)
    study = M._check_inputs(types.SimpleNamespace(simulation_ids=study_sim))
    assert set(study) == {"cohort", "split", "sim_ids", "training_store", "simulation_store"}
    assert study["simulation_store"]["cohort"] == "study" and study["sim_ids"] == study_sim


@pytest.mark.slow   # about a minute
def test_the_matrix_counts_cs_n(world, monkeypatch, tmp_path):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    ids_ = H.ids(world.member)
    os.makedirs("logs")
    os.makedirs("evaluation")
    for i, rid in enumerate(ids_):
        entries = [{"log_id": f"{rid}-{k}"} for k in range(M.LOG_ENTRIES_PER_RUNNER)]
        with open(os.path.join("logs", f"{rid}.json"), "w", encoding="utf-8") as f:
            json.dump(entries, f)
    for name in M.EVAL_FILES:
        with open(os.path.join("evaluation", name), "w", encoding="utf-8") as f:
            f.write("runner_id\n" + "".join(f"{rid}\n" for rid in ids_ for _ in range(M.SPSS_ROWS_PER_RUNNER))
                    if name == "spss_export.csv" else "x")
    arm = types.SimpleNamespace(log_dir="logs", eval_dir="evaluation")
    counts, _ = M._check_outputs(arm, ids_)
    assert counts["log_runners"] == 3000 and counts["spss_rows"] == 3000 * M.SPSS_ROWS_PER_RUNNER


def test_the_matrix_keys_its_results_by_cohort_and_refuses_a_world_or_c_not_the_members(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    study_dir = M._run_dir("logreg", 42, 42, "turnover", 300.0)
    conf_dir = M._run_dir("logreg", 42, 42, "turnover", 300.0, "C300-turnover")
    assert study_dir == os.path.join(M.RESULTS_DIR, "logreg", "t42", "r42")          # as before
    assert conf_dir == os.path.join(M.RESULTS_DIR, "confirmatory", "C300-turnover", "logreg", "t42", "r42")
    os.makedirs(study_dir)
    with open(os.path.join(study_dir, "meta.json"), "w", encoding="utf-8") as f:
        f.write("{}")
    assert M._done("logreg", 42, 42, "turnover", 300.0)
    assert not M._done("logreg", 42, 42, "turnover", 300.0, "C300-turnover")
    assert M._name("logreg", "monotone", 350.0, "C350-monotone") == "logreg@monotone@C350.0@confirmatory-C350-monotone"

    def parse(*argv):
        p = argparse.ArgumentParser()
        p.add_argument("--world", default=None)
        p.add_argument("--central-optimum", type=float, default=None)
        p.add_argument("--cohort", default="study")
        p.add_argument("--member")
        p.add_argument("--store")
        args = p.parse_args(list(argv))
        return M._cohort_args(p, args), args
    (member, store), args = parse("--cohort", "confirmatory", "--member", "C350-monotone", "--store", "x")
    assert (member, store, args.world, args.central_optimum) == ("C350-monotone", "x", "monotone", 350.0)
    (member, store), args = parse()
    assert (member, store, args.world, args.central_optimum) == (None, None, "turnover", 300.0)
    for bad in (("--cohort", "confirmatory", "--member", "C350-monotone", "--store", "x", "--world", "turnover"),
                ("--cohort", "confirmatory", "--member", "C350-monotone", "--store", "x",
                 "--central-optimum", "300"),
                ("--cohort", "confirmatory", "--member", "C350-monotone"),
                ("--member", "C350-monotone"),
                ("--cohort", "confirmatory", "--member", "C999-turnover", "--store", "x")):
        with pytest.raises(SystemExit):
            parse(*bad)


def test_a_failed_confirmatory_training_is_recorded_with_its_cohort_and_not_retried_unless_transient(
        world, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    with H.quiet():
        rc = M.run_cell("logreg", 42, [42], 0, 0, 1, member="C350-turnover", store=world.member_dir,
                        world="turnover", central_optimum_au_per_day=350.0)
    assert rc == 2
    with open(M.FAILURES_LOG, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == 1
    assert records[0]["kind"] == "training" and records[0]["cohort"] == "confirmatory"
    assert records[0]["member"] == "C350-turnover" and records[0]["will_retry"] is False
    assert "(1)" in records[0]["error"]


# ---------------------------------------------------------------------------------------------------------------
# A confirmatory cell refuses when its training fingerprint is not the study run's
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.slow   # about a minute
def test_a_confirmatory_cell_refuses_a_training_fingerprint_other_than_the_study_runs(world, tmp_path,
                                                                                           monkeypatch):
    """The cell retrains in its own process and refuses unless its fingerprint is the study run's at the same
    (config, t, world, C). The plant is the study run's recorded fingerprint altered (a "t + 1" would not do for
    logreg: its training does not move with t)."""

    from src.evaluation import evaluator
    from src.simulation import replicate_matrix as M
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    here = tmp_path / "matrix"
    os.makedirs(here / "data" / "profiles")
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(world.root / "data" / "profiles" / f, here / "data" / "profiles" / f)
    monkeypatch.chdir(here)
    with H.quiet():
        study = M._Arm("logreg", 42)
        study.prepare()
    fingerprint = study.training_fingerprint()
    assert fingerprint["model_sha256"] and fingerprint["training_logs_sha256"]
    cell = M._run_dir("logreg", 42, 42)
    os.makedirs(cell)

    def record(fp):
        with open(os.path.join(cell, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"training": fp}, f)
    stores = H.confirmatory_stores(world.member_dir)
    record(fingerprint)
    with H.quiet():
        same = M._Arm("logreg", 42, stores=stores)
        same.prepare()                                  # the fingerprint is the study run's: accepted
    assert same.training_fingerprint() == fingerprint
    assert same.sim._training_fingerprint == fingerprint
    for altered in (dict(fingerprint, model_sha256="0" * 64), dict(fingerprint, training_logs_sha256="0" * 64)):
        record(altered)
        with H.quiet(), pytest.raises(RuntimeError, match="confirmatory cell's training fingerprint"):
            M._Arm("logreg", 42, stores=stores).prepare()
    os.remove(os.path.join(cell, "meta.json"))
    with H.quiet(), pytest.raises(RuntimeError, match="no study run"):
        M._Arm("logreg", 42, stores=stores).prepare()
