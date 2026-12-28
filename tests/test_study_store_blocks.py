"""
Study runs record both store blocks. The study path's race-day and panel manifests and the matrix's meta.json
carry the two identity blocks (training_store, simulation_store), and the cross-check (estimand.load_member) accepts
a member whose study files carry them, and refuses one whose study files do not.

S is the study cohort built at the study's seeds under a temporary directory; C is the 3,000-runner stand-in member
written through the test-only override (tests/run_stores_harness.py). The filed confirmatory range is never
generated or read.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import types

import pytest

from src.evaluation import estimand as E
from tests import run_stores_harness as H

BLOCKS = ("training_store", "simulation_store")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with H.world_of(tmp_path_factory.mktemp("store_blocks")) as w:
        yield w


def _heuristic_run(world, here, stores, n=3):
    """A real heuristic run (nothing trains) of n runners, selection as the heuristic's, in its own directory holding
    a copy of S (as tests/test_run_stores.py's _heuristic_run)."""
    from src.evaluation import evaluator
    evaluator._PROFILE_INDEX = None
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


def _study_blocks(here):
    """RunStores.study()'s two blocks, built in `here` (S at the loader's default path there)."""
    from src.simulation import run_stores
    cwd = os.getcwd()
    os.chdir(here)
    try:
        return run_stores.RunStores.study().manifest_blocks()
    finally:
        os.chdir(cwd)


def _manifests(here, sim):
    return [json.loads(E.manifest_path(os.path.join(here, f)).read_text(encoding="utf-8"))
            for f in (sim.race_day_file, sim.panel_file)]


def test_the_flag_is_on():
    from src.simulation import run_stores
    assert run_stores.RECORD_STUDY_STORE_BLOCKS is True


def test_a_study_runs_race_day_and_panel_manifests_carry_both_blocks(world, tmp_path, monkeypatch):
    from src.evaluation import evaluator
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    here = str(tmp_path / "study")
    sim = _heuristic_run(world, here, None)                   # a study run: no stores passed, as every caller
    want = _study_blocks(here)
    assert want["simulation_store"]["cohort"] == "study"
    for manifest in _manifests(here, sim):
        assert manifest["cohort"] == "study"
        for block in BLOCKS:
            assert manifest[block] == want[block]
        assert "training_fingerprint" in manifest
    # the off-state is still the flag's: off, a study run records neither block
    from src.simulation import run_stores
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    off = _heuristic_run(world, str(tmp_path / "study_off"), None)
    for manifest in _manifests(str(tmp_path / "study_off"), off):
        assert not {"training_store", "simulation_store", "training_fingerprint"} & set(manifest)


def _frozen_of(world):
    from src.simulation import training_split
    root = world.root / "data" / "profiles"
    training, simulation = training_split.build_training_split(world.study)
    return {"profiles.json": hashlib.sha256((root / "profiles.json").read_bytes()).hexdigest(),
            "profiles.csv": hashlib.sha256((root / "profiles.csv").read_bytes()).hexdigest(),
            "split": hashlib.sha256(json.dumps([H.ids(training), H.ids(simulation)]).encode()).hexdigest()}, \
        H.ids(simulation)


def test_the_matrix_meta_json_of_a_study_run_carries_both_blocks(world, monkeypatch):
    from src.simulation import replicate_matrix as M
    from src.simulation import run_stores
    frozen, study_sim = _frozen_of(world)
    monkeypatch.setattr(M, "FROZEN", frozen)
    monkeypatch.chdir(world.root)
    want = _study_blocks(str(world.root))
    # an arm with no stores of its own (the matrix's study cell: _Arm(config, t, world, C))
    out = M._check_inputs(types.SimpleNamespace(simulation_ids=study_sim))
    assert set(out) == {"cohort", "split", "sim_ids"} | set(BLOCKS)
    for block in BLOCKS:
        assert out[block] == want[block]
    # an arm whose driver prepared its own study stores: those are the ones recorded
    driver = types.SimpleNamespace()
    run_stores.prepare_stores(driver, None)
    out = M._check_inputs(types.SimpleNamespace(simulation_ids=study_sim, sim=driver))
    assert out["training_store"] == driver._stores.training_store
    assert out["simulation_store"] == driver._stores.simulation_store
    # off, the study meta is as before (no block)
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    out = M._check_inputs(types.SimpleNamespace(simulation_ids=study_sim))
    assert set(out) == {"cohort", "split", "sim_ids"}



def test_a_tfn_matrix_cell_trains_with_its_orchestrators_stores(world, tmp_path, monkeypatch):
    """The matrix's TFN cell hands the configuration the stores its orchestrator's prepare kept (as TFNSimulation.run
    does), so a study cell's manifests record both blocks; off, it calls train with no stores keyword."""
    from src.simulation import replicate_matrix as M
    from src.simulation import run_stores
    from src.simulation import tfn_simulation as m
    here = tmp_path / "tfn"
    os.makedirs(here / "data" / "profiles")
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(world.root / "data" / "profiles" / f, here / "data" / "profiles" / f)
    monkeypatch.chdir(here)

    def prepare(self, stores=None):          # the real prepare's stores line (tfn_simulation.py), nothing trained
        self.stores = run_stores.prepare_stores(self, stores)
        return [], [], []
    got = []
    monkeypatch.setattr(m.TFNSimulation, "prepare", prepare)
    monkeypatch.setattr(m.TFNConfigSimulation, "train", lambda self, a, t, **k: got.append(k))
    M._Arm("TFN", 42).prepare()
    assert set(got[0]) == {"stores"}
    assert got[0]["stores"].manifest_blocks() == _study_blocks(str(here))
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    M._Arm("TFN", 42).prepare()
    assert got[1] == {}


def _rows(ids_):
    return tuple(E.RunnerRow(runner_id=r, raceday_performance=1.0, floored_raceday=False,
                             min_start_of_day_performance=0.5, vdot0=50.0) for r in ids_)


def _write_member(directory, provenance_of):
    for cohort, ids_ in (("study", ["r00001", "r00002"]), ("confirmatory", ["r5000001", "r5000002"])):
        for pair in E.SEED_PAIRS:
            E.write_runner_file(directory, E.RunnerFile(arm="heuristic", member=H.MEMBER, cohort=cohort,
                                                        seed_pair=pair, rows=_rows(ids_)),
                                provenance=provenance_of(cohort, pair))


def test_load_member_accepts_study_files_that_carry_the_blocks_and_refuses_ones_that_do_not(
        world, tmp_path, monkeypatch):
    """The blocks the drivers write: a real study run (flag on) and a real confirmatory run each give their
    manifests' training store and fingerprint; a member assembled from them is accepted. A study run with the flag
    off records none, and the member is refused (absence counts as a value)."""
    from src.evaluation import evaluator
    from src.simulation import run_stores
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    study = _heuristic_run(world, str(tmp_path / "s"), None)
    conf = _heuristic_run(world, str(tmp_path / "c"), H.confirmatory_stores(world.member_dir))
    s_manifest = _manifests(str(tmp_path / "s"), study)[0]
    c_manifest = _manifests(str(tmp_path / "c"), conf)[0]
    assert s_manifest["training_store"] == c_manifest["training_store"]
    named = {cohort: {k: m[k] for k in ("training_store", "training_fingerprint")}
             for cohort, m in (("study", s_manifest), ("confirmatory", c_manifest))}
    accepted = tmp_path / "accepted"
    os.makedirs(accepted)
    _write_member(accepted, lambda cohort, pair: named[cohort])
    records = E.load_member(accepted, member=H.MEMBER, arms=["heuristic"])
    assert records.confirmatory.runner_ids == ("r5000001", "r5000002")

    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    off = _heuristic_run(world, str(tmp_path / "s_off"), None)
    off_manifest = _manifests(str(tmp_path / "s_off"), off)[0]
    assert "training_store" not in off_manifest
    named["study"] = {k: off_manifest[k] for k in ("training_store", "training_fingerprint") if k in off_manifest}
    refused = tmp_path / "refused"
    os.makedirs(refused)
    _write_member(refused, lambda cohort, pair: named[cohort])
    with pytest.raises(E.RecordRefused, match="training stores"):
        E.load_member(refused, member=H.MEMBER, arms=["heuristic"])
