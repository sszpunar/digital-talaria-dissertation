"""
The study path's pin: at the default, every driver's outputs equal the recorded values.

What is pinned, per driver class and prepare path, on S (the study cohort built at the study's seeds, under a
temporary directory): prepare() at the default (the real split, split log and training logs), then simulate(seed=42)
on the first 4 runners of the split's simulated half (the real week loop, physiology, race-day and panel files,
evaluator and SPSS export). Every file the run writes is digested, byte for byte, with one structural exception: the
JSON fields that hash the code itself (generator_sha256, generator_sources, code_sha256), which no change to a
driver's source can leave equal, are removed before the digest. The recorded values are stored in
tests/run_stores_study_pin.json.

- The TFN family (TFN, TFN-no-physio, TFN-no-fitness, TFN-no-constraint), where only the pool is registered at
  training and the scored runners are attached after it, train for real and select
  for real, so the selections pin the attachment.
- Every other driver's train call is replaced by a recorder (its arguments are
  pinned: the profiles, log directory runners and graph pool, by id and order) and its selection is stubbed as in
  tests/test_race_day_file.py; the two-tower weight load is a recorder (its profiles pinned).
- The matrix's meta.json for a study run, written by _write_run from a fixed cell on S (its inputs checked against
  S's own FROZEN-form hashes), byte for byte but code_sha256 (a fixed value here).

The one declared exception, TFN's recorded training fingerprint (the matrix's meta "training"), is not
in this pin: the cell's fingerprint is passed in fixed.

Plants that must fail it (test_t6_plant_*): the split's simulated half reordered; one scored runner's registration
skipped (TFN).

RECORD_STUDY_STORE_BLOCKS is on, so every study run's race-day and panel manifests and the matrix's meta.json carry
both identity blocks. The drivers' test also asserts that both manifests of each run carry both blocks, equal to
RunStores.study()'s in the run's directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

from src.data_gen.log_store import LogStore
from tests import run_stores_harness as H

pytestmark = pytest.mark.slow

PIN_PATH = os.path.join(os.path.dirname(__file__), "run_stores_study_pin.json")
CODE_FIELDS = ("generator_sha256", "generator_sources", "code_sha256")
REAL = ("TFN",) + H.TFN_VARIANTS
N_SIMULATED = 4


def _digest_file(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return hashlib.sha256(data).hexdigest()
    if isinstance(doc, dict) and any(k in doc for k in CODE_FIELDS):
        doc = {k: v for k, v in doc.items() if k not in CODE_FIELDS}
        return "code-fields-removed:" + hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    return hashlib.sha256(data).hexdigest()


def _digest_tree(root: str) -> dict:
    out = {}
    for d, _, files in os.walk(root):
        for name in files:
            rel = os.path.relpath(os.path.join(d, name), root).replace("\\", "/")
            if rel.startswith("data/profiles/"):
                continue
            out[rel] = _digest_file(os.path.join(d, name))
    return dict(sorted(out.items()))


def compute_pin(name: str, root: str, study_dir: str, mp, plant=None) -> dict:
    """One driver's study run at the default in root (a copy of study_dir's S); its files' digests and its train
    calls. `plant`, if given, is called with (mp, module, sim) before the run."""
    from src.evaluation import evaluator
    os.makedirs(os.path.join(root, "data", "profiles"))
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(os.path.join(study_dir, "data", "profiles", f), os.path.join(root, "data", "profiles", f))
    cwd = os.getcwd()
    os.chdir(root)
    calls = []
    try:
        mp.setattr(evaluator, "_PROFILE_INDEX", None)
        module, sim = H.construct(name)
        if plant is not None:
            plant(mp, module, sim)
        if name not in REAL and name not in H.REFERENCES + ("type_blind",):
            rec = H.recommender_of(sim)

            def train_spy(*args, **kwargs):
                profiles = kwargs.get("profiles", args[0] if args else None)
                log_dir = kwargs.get("log_dir", args[1] if len(args) > 1 else None)
                pool = kwargs.get("graph_pool")
                calls.append({"profiles": H.ids(profiles), "pool": None if pool is None else H.ids(pool),
                              "log_runners": sorted(LogStore(log_dir=log_dir).load_all_runners())})
            if name == "two_tower":
                sim._load_pretrained_weights = lambda profiles: calls.append({"weights": H.ids(profiles)})
            else:
                rec.train = train_spy
                rec.save = lambda *a, **k: None
        with H.quiet():
            if name == "TFN":
                # train with the orchestrator's stores, as the matrix's TFN cell does
                # (replicate_matrix._Arm.prepare) and TFNSimulation.run hands them.
                from src.simulation import run_stores
                orchestrator = module.TFNSimulation(seed=42)
                all_p, training, simulation = orchestrator.prepare()
                sim.train(all_p, training, **run_stores.stores_kw(orchestrator))
                sim.simulate(simulation[:N_SIMULATED], training, seed=42)
            else:
                sim.prepare()
                if name not in REAL:
                    stub = types.SimpleNamespace(select_plan=H.stub_select, uq_wrapper=None, _uq_wrapper=None,
                                                 config=None)
                    if name not in H.REFERENCES + ("type_blind",):
                        sim.recommender = sim._recommender = stub
                    if name in H.REFERENCES:
                        sim._select_plan = H.stub_reference
                    if name == "two_tower":
                        sim._select_plan = H.stub_select
                if hasattr(sim, "_split") and getattr(sim, "_split", None):
                    training, simulation = sim._split
                    sim._split = (training, simulation[:N_SIMULATED])
                sim._simulation = (sim._split[1] if getattr(sim, "_split", None)
                                   else sim._simulation[:N_SIMULATED])
                sim.simulate(seed=42)
    finally:
        os.chdir(cwd)
    return {"files": _digest_tree(root), "train_calls": hashlib.sha256(json.dumps(calls).encode()).hexdigest()}


def compute_meta_pin(root: str, study_dir: str, mp) -> str:
    """The matrix's meta.json for a study run from a fixed cell, its inputs checked on S (FROZEN set to S's own)."""
    from src.simulation import replicate_matrix as M
    from src.simulation import training_split
    from src.data_gen.profile_loader import load_profiles
    os.makedirs(os.path.join(root, "data", "profiles"))
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(os.path.join(study_dir, "data", "profiles", f), os.path.join(root, "data", "profiles", f))
    cwd = os.getcwd()
    os.chdir(root)
    try:
        training, simulation = training_split.build_training_split(load_profiles())
        frozen = {n: hashlib.sha256(open(os.path.join("data", "profiles", n), "rb").read()).hexdigest()
                  for n in ("profiles.json", "profiles.csv")}
        frozen["split"] = hashlib.sha256(json.dumps([H.ids(training), H.ids(simulation)]).encode()).hexdigest()
        mp.setattr(M, "FROZEN", frozen)
        mp.setattr(M, "_check_outputs", lambda arm, ids: ({"log_runners": len(ids)}, {"r.json": b"[]"}))
        os.makedirs("evaluation")
        for n in M.EVAL_FILES:
            with open(os.path.join("evaluation", n), "wb") as f:
                f.write(n.encode())
        arm = types.SimpleNamespace(config="logreg", t=42, world=__import__("src.simulation.run_world",
                                    fromlist=["x"]).World("turnover"), eval_dir="evaluation", uq=False,
                                    central_optimum_au_per_day=300.0, simulation_ids=H.ids(simulation))
        M._write_run(arm, 42, {"training": {"model_sha256": "m", "training_logs_sha256": "l"},
                               "code_sha256": "fixed"}, {"started": "fixed"})
        with open(os.path.join(M._run_dir("logreg", 42, 42), "meta.json"), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    finally:
        os.chdir(cwd)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("t6_study")
    H.build_study_store(str(root))
    return str(root)


@pytest.fixture(scope="module")
def pin():
    with open(PIN_PATH, encoding="utf-8") as f:
        return json.load(f)


def _study_blocks(root: str) -> dict:
    """RunStores.study()'s two blocks, built in root (S at the loader's default path there)."""
    from src.simulation import run_stores
    cwd = os.getcwd()
    os.chdir(root)
    try:
        return run_stores.RunStores.study().manifest_blocks()
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize("name", H.DRIVERS)
def test_every_drivers_study_run_at_the_default_is_heads(name, study, pin, tmp_path, monkeypatch):
    got = compute_pin(name, str(tmp_path / name), study, monkeypatch)
    assert got == pin["drivers"][name]
    # both of the run's manifests carry both identity blocks, the study store's
    want = _study_blocks(str(tmp_path / name))
    manifests = sorted(f for f in os.listdir(tmp_path / name / "data" / "race_day") if f.endswith(".manifest"))
    # a plan-maker that keeps the uncertainty record writes a third manifest, the uncertainty file's, with the same
    # provenance (race_day_record.write), so the run's manifests are the pin's: two, or three for TFN,
    # TFN-no-fitness and TFN-no-constraint.
    pinned = sorted(f.rsplit("/", 1)[1] for f in pin["drivers"][name]["files"]
                    if f.startswith("data/race_day/") and f.endswith(".manifest"))
    assert manifests == pinned and len(manifests) in (2, 3), manifests
    for f in manifests:
        manifest = json.loads((tmp_path / name / "data" / "race_day" / f).read_text(encoding="utf-8"))
        assert manifest["training_store"] == want["training_store"], f
        assert manifest["simulation_store"] == want["simulation_store"], f
        assert manifest["simulation_store"]["cohort"] == "study"


def test_the_matrix_meta_json_of_a_study_run_is_heads(study, pin, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    assert compute_meta_pin(str(tmp_path / "meta"), study, monkeypatch) == pin["meta_json"]
    # the study run's meta.json carries both identity blocks, the study store's
    meta = json.loads((tmp_path / "meta" / M._run_dir("logreg", 42, 42) / "meta.json").read_text(encoding="utf-8"))
    want = _study_blocks(str(tmp_path / "meta"))
    assert meta["training_store"] == want["training_store"]
    assert meta["simulation_store"] == want["simulation_store"]


# ---------------------------------------------------------------------------------------------------------------
# The plants: each must fail the pin
# ---------------------------------------------------------------------------------------------------------------

def _reorder_the_simulated_half(mp, module, sim):
    from src.simulation import training_split
    real = training_split.build_training_split

    def reordered(profiles):
        training, simulation = real(profiles)
        return training, simulation[::-1]
    mp.setattr(training_split, "build_training_split", reordered)
    for m in (module, __import__("src.simulation.tfn_simulation", fromlist=["x"])):
        if hasattr(m, "build_training_split"):
            mp.setattr(m, "build_training_split", reordered)


@pytest.mark.parametrize("name", ("logreg", "TFN", "oracle"))
def test_plant_the_split_reordered_fails_the_pin(name, study, pin, tmp_path, monkeypatch):
    got = compute_pin(name, str(tmp_path / name), study, monkeypatch, plant=_reorder_the_simulated_half)
    assert got != pin["drivers"][name]


def test_plant_one_scored_runner_not_registered_fails_the_pin(study, pin, tmp_path, monkeypatch):
    from src.simulation import run_stores
    real = run_stores.attach_scored

    def skip_one(mp, module, sim):
        mp.setattr(run_stores, "attach_scored", lambda rec, profiles: real(rec, list(profiles)[1:]))
    with pytest.raises((KeyError, ValueError)):
        compute_pin("TFN", str(tmp_path / "TFN"), study, monkeypatch, plant=skip_one)
