"""
test_two_tower_artifact_provenance.py
-------------------------------------
The pretrained artifacts' provenance.

two_tower_simulation.prepare() loads the pretrained weights and normalization, while every other arm retrains
inside prepare(). The artifacts must carry
a manifest matching this run's cohort (provenance.json's hash, bound to the
training profiles), split, seed and code; otherwise they are refused and the
pretraining is re-run.

Constructed, with the pretraining redirected to a temporary directory, one
epoch, two weeks of training logs:
  (1) cohort differs   (2) split differs   (3) seed differs
  (4) no manifest      -> refused and retrained, the global RNG state restored
  (5) everything matches -> loaded, not retrained.
"""

import copy
import dataclasses
import json
import os
import random

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pytest

PRETRAIN_MANIFEST = "pretrain.manifest"      # literal: the tests predate the helper


@pytest.fixture(scope="module")
def cohort(test_cohort):
    return test_cohort


def write_store(profiles, store_dir):
    from src.data_gen import profile_generator as pg
    os.makedirs(store_dir, exist_ok=True)
    json_path = os.path.join(store_dir, "profiles.json")
    csv_path = os.path.join(store_dir, "profiles.csv")
    pg.save_profiles(list(profiles), json_path, csv_path)
    record = pg.provenance_record(len(profiles), pg.NON_VO2_PERFORMANCE_SD, {
        "profiles.json": pg._file_sha256(json_path), "profiles.csv": pg._file_sha256(csv_path)})
    with open(os.path.join(store_dir, "provenance.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    return json_path


@pytest.fixture(scope="module")
def store(cohort, tmp_path_factory):
    return write_store(cohort, str(tmp_path_factory.mktemp("profiles")))


class Env:
    """The pretraining and the simulation's artifact paths, redirected into tmp."""

    def __init__(self, monkeypatch, tmp_path, store_path, cohort):
        from src.data_gen import profile_loader
        from src.training import two_tower_pretrain as pre
        from src.simulation import two_tower_simulation as sim
        self.mp, self.pre, self.sim = monkeypatch, pre, sim
        d = str(tmp_path / "pretrain")
        os.makedirs(os.path.join(d, "training_logs"))
        paths = dict(TRAINING_DIR=os.path.join(d, "training_logs"),
                     RUNNER_WEIGHTS=os.path.join(d, "runner_tower.weights.h5"),
                     PLAN_WEIGHTS=os.path.join(d, "plan_tower.weights.h5"),
                     NORMALIZATION_PATH=os.path.join(d, "normalisation.json"),
                     SPLIT_LOG_PATH=os.path.join(d, "training_split.txt"),
                     REPORT_PATH=os.path.join(d, "pretrain_report.txt"))
        for k, v in paths.items():
            monkeypatch.setattr(pre, k, v)
        for k in ("RUNNER_WEIGHTS", "PLAN_WEIGHTS", "NORMALIZATION_PATH"):
            monkeypatch.setattr(sim, k, paths[k])
        # Guard: default paths bound at definition must not reach data/two_tower/
        monkeypatch.setattr(pre.save_normalization, "__defaults__", (paths["NORMALIZATION_PATH"],))
        monkeypatch.setattr(pre.load_normalization, "__defaults__", (paths["NORMALIZATION_PATH"],))
        monkeypatch.setattr(sim.load_normalization, "__defaults__", (paths["NORMALIZATION_PATH"],))
        monkeypatch.setattr(pre, "MAX_EPOCHS", 1)
        monkeypatch.setattr(pre, "SIMULATION_WEEKS", 2)
        self.use(store_path, cohort)
        self.dir, self.paths = d, paths
        self.runs = []
        orig = pre.TwoTowerPretrain.run

        def spy(this):
            self.runs.append(this.seed)
            return orig(this)
        monkeypatch.setattr(pre.TwoTowerPretrain, "run", spy)

    def use(self, store_path, cohort):
        from src.data_gen import profile_loader
        self.mp.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", store_path)
        self.mp.setattr(self.pre, "load_profiles", lambda *a, **k: list(cohort))
        self.cohort = cohort

    def pretrain(self, seed):
        self.pre.TwoTowerPretrain(seed=seed).run()
        n = len(self.runs)
        self.runs.clear()
        return n

    def load(self, seed):
        """_load_pretrained_weights as prepare() calls it; returns (pretrain runs, RNG kept)."""
        from src.models.two_tower.runner_tower import build_runner_tower
        from src.models.two_tower.plan_tower import build_plan_tower
        s = self.sim.TwoTowerSimulation.__new__(self.sim.TwoTowerSimulation)
        s.seed = seed
        s.runner_tower, s.plan_tower = build_runner_tower(), build_plan_tower()
        s.normalization = {}
        random.seed(seed)
        np.random.seed(seed)
        before = (random.getstate(), np.random.get_state())
        s._load_pretrained_weights(self.cohort)
        after = (random.getstate(), np.random.get_state())
        kept = before[0] == after[0] and all(
            np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
            for x, y in zip(before[1], after[1]))
        return list(self.runs), kept


@pytest.fixture
def env(monkeypatch, tmp_path, store, cohort):
    return Env(monkeypatch, tmp_path, store, cohort)


def test_refused_when_cohort_differs(env, cohort, tmp_path):
    """(1) Weights trained on another cohort with the same ids -> refused and retrained."""
    from src.simulation.training_split import build_training_split
    env.pretrain(seed=7)
    training, _ = build_training_split(cohort)
    target = training[0].runner_id
    cohort2 = [dataclasses.replace(p, weekly_mileage_baseline_mi=p.weekly_mileage_baseline_mi + 5.0)
               if p.runner_id == target else p for p in cohort]
    env.use(write_store(cohort2, str(tmp_path / "store2")), cohort2)
    runs, kept = env.load(seed=7)
    print(f"[two_tower] cohort differs (runner {target} changed): pretrain runs {runs}; RNG state kept {kept}")
    assert runs == [7], "weights trained on another cohort were loaded"
    assert kept


def test_refused_when_split_differs(env, cohort, monkeypatch):
    """(2) Weights trained on another training split -> refused and retrained."""
    from src.simulation import training_split as ts
    ids0 = {p.runner_id for p in ts.build_training_split(cohort)[0]}
    monkeypatch.setattr(ts, "SPLIT_SEED", ts.SPLIT_SEED + 1)
    ids1 = {p.runner_id for p in ts.build_training_split(cohort)[0]}
    env.pretrain(seed=7)
    monkeypatch.setattr(ts, "SPLIT_SEED", ts.SPLIT_SEED - 1)
    assert ids0 != ids1
    runs, kept = env.load(seed=7)
    print(f"[two_tower] split differs ({len(ids0 ^ ids1)} runners differ): pretrain runs {runs}; RNG kept {kept}")
    assert runs == [7], "weights trained on another split were loaded"
    assert kept


def test_refused_when_seed_differs(env):
    """(3) Weights trained under another training seed -> refused and retrained."""
    env.pretrain(seed=7)
    runs, kept = env.load(seed=8)
    print(f"[two_tower] seed 7 -> 8: pretrain runs {runs}; RNG kept {kept}")
    assert runs == [8], "weights trained under another seed were loaded"
    assert kept


def test_refused_when_manifest_missing(env):
    """(4) Legacy artifacts with no manifest -> refused and retrained."""
    env.pretrain(seed=7)
    path = os.path.join(env.dir, PRETRAIN_MANIFEST)
    if os.path.exists(path):
        os.remove(path)
    runs, kept = env.load(seed=7)
    print(f"[two_tower] no manifest: pretrain runs {runs}; RNG kept {kept}; "
          f"manifest now {'present' if os.path.exists(path) else 'absent'}")
    assert runs == [7], "artifacts with no manifest were loaded"
    assert kept and os.path.exists(path)


def test_loaded_when_manifest_matches(env):
    """(5) Cohort, split, seed and code all match -> loaded as they are, not retrained."""
    env.pretrain(seed=7)
    with open(env.paths["RUNNER_WEIGHTS"], "rb") as f:
        weights = f.read()
    runs, kept = env.load(seed=7)
    with open(env.paths["RUNNER_WEIGHTS"], "rb") as f:
        same = f.read() == weights
    print(f"[two_tower] everything matches: pretrain runs {runs}; weights file unchanged {same}; RNG kept {kept}")
    assert runs == [] and same and kept


def _refusal_kind(printed):
    """The kind named in the simulation's refusal message, or None if it printed none."""
    marker = "-- refused ("
    if marker not in printed:
        return None
    return printed.split(marker, 1)[1].split(":", 1)[0]


def test_refusals_name_different_causes(env, cohort, tmp_path, capsys):
    """
    Artifacts whose bytes changed after their manifest
    was written, and artifacts trained on another cohort, are BOTH refused and
    retrained, and the refusals name DIFFERENT causes.
    """
    from src.simulation.training_split import build_training_split
    env.pretrain(seed=7)
    with open(env.paths["PLAN_WEIGHTS"], "ab") as f:
        f.write(b"x")
    capsys.readouterr()
    runs_bytes, kept_bytes = env.load(seed=7)
    printed_bytes = capsys.readouterr().out

    env.pretrain(seed=7)
    training, _ = build_training_split(cohort)
    target = training[0].runner_id
    cohort2 = [dataclasses.replace(p, weekly_mileage_baseline_mi=p.weekly_mileage_baseline_mi + 5.0)
               if p.runner_id == target else p for p in cohort]
    env.use(write_store(cohort2, str(tmp_path / "store2")), cohort2)
    capsys.readouterr()
    runs_cohort, kept_cohort = env.load(seed=7)
    printed_cohort = capsys.readouterr().out

    kinds = (_refusal_kind(printed_bytes), _refusal_kind(printed_cohort))
    print(f"[two_tower] changed bytes -> {kinds[0]}, runs {runs_bytes}; other cohort -> {kinds[1]}, runs {runs_cohort}")
    assert runs_bytes == [7] and runs_cohort == [7], "a refusal was not retrained"
    assert kept_bytes and kept_cohort
    assert kinds == ("artifact_bytes_differ", "manifest_differs"), kinds
    assert "profiles_sha256" in printed_cohort


def test_unreadable_missing_and_corrupt_are_told_apart(env):
    """
    An unreadable artifact, a missing manifest and a
    corrupt one each refuse, each under its own kind, none of them "match".
    """
    pre = env.pre
    env.pretrain(seed=7)
    paths = (env.paths["RUNNER_WEIGHTS"], env.paths["PLAN_WEIGHTS"], env.paths["NORMALIZATION_PATH"])
    expected = pre.expected_pretrain_manifest(env.cohort, 7)
    assert pre.pretrain_artifacts_verdict(expected, *paths) == ("match", "")
    manifest = os.path.join(env.dir, PRETRAIN_MANIFEST)
    kinds = {}

    with open(manifest, "rb") as f:
        good = f.read()
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("{")
    kinds["corrupt manifest"] = pre.pretrain_artifacts_verdict(expected, *paths)
    os.remove(manifest)
    kinds["missing manifest"] = pre.pretrain_artifacts_verdict(expected, *paths)
    with open(manifest, "wb") as f:
        f.write(good)

    os.replace(paths[2], paths[2] + ".moved")
    os.mkdir(paths[2])                       # opening a directory raises an OSError on every platform
    kinds["unreadable artifact"] = pre.pretrain_artifacts_verdict(expected, *paths)
    os.rmdir(paths[2])
    os.replace(paths[2] + ".moved", paths[2])

    print(f"[two_tower] {kinds}")
    assert {k: v[0] for k, v in kinds.items()} == {"corrupt manifest": "manifest_unreadable",
                                                  "missing manifest": "manifest_missing",
                                                  "unreadable artifact": "artifact_unreadable"}
    assert all(v[1] for v in kinds.values()), "a refusal carried no cause"
    assert pre.pretrain_artifacts_verdict(expected, *paths) == ("match", ""), "the restored files were refused"
