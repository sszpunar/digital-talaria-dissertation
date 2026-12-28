"""
A tuned cell's training fingerprint is one value in meta.json, the race-day and
panel manifests, cell_check and the confirmatory check.

In a tuned run `_Arm.prepare` adds a "tuning" block to the fingerprint it keeps on the driver
(`self.sim._training_fingerprint`), which the race-day and panel manifests record, and meta.json's "training" must
carry the same block: cell_check compares the two, and `_require_study_fingerprint` compares a tuned
confirmatory cell against the study runs' meta.json.

These tests run the matrix's own `run_cell` and the real `_Arm.prepare` on the cell harness of
tests/test_cell_check.py (the study cohort S built at the study's seeds under a temporary directory, the
identity blocks recorded, training seed and replicate seed 42, so the race-day and panel files and their manifests
are written and cell_check compares the fingerprint, as in a study run). The arm is that harness's heuristic arm (nothing
trains), with the real `_Arm.prepare` and, in its `_train`, `self.tuned` set by the real
`tuning_harness.apply_for_cell` from a tuned selection directory, as `_Arm._train` sets it when the matrix is given
`--tuning-selection` (study_orchestrator.default_plan(tuning_selection=...)). The record's arm is logreg's, so the
model check (`check_cell`) does not apply to the heuristic configuration, and the side check (`check_side_cell`)
applies only to the side variant: neither is under test here.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from src.data_gen import profile_generator as pg
from src.evaluation import estimand as E
from src.simulation import race_day_record
from src.simulation.replicate_matrix import _Arm as RealArm
from src.tuning import tuning_harness as PB
from src.tuning import tuning_spec as S
from tests import run_stores_harness as H
from tests.test_cell_check import FakeArm, R, T, cell_env, world  # noqa: F401  (the cell harness's fixtures)

DRAW = 3   # a filed draw (1 to 8); its setting is S.setting(arm, DRAW)


def _tuned_selection(directory: str, member: str) -> str:
    """A tuned selection for the member, every arm at DRAW, as tuning_harness.select writes it (read_selection's
    checks pass: the schema, the member, all eight arms, each setting its filed draw's)."""
    doc = {"schema": PB.SELECTION_SCHEMA, "version": PB.VERSION, "mode": "tuned", "member": member, "head": "h",
           "arms": {arm: {"draw": DRAW, "setting": PB.encode(S.setting(arm, DRAW)), "score": PB.encode(0.5),
                          "deployed_model_sha256": f"{arm}-{DRAW}"} for arm in S.ARMS}}
    PB.write_json(os.path.join(directory, f"{member}.json"), doc)
    PB.read_selection(directory, member)   # refused here if the stand-in is not a selection the cell would read
    return directory


class TunedArm(FakeArm):
    """The cell harness's arm with the real _Arm.prepare: its _train builds the harness driver and sets self.tuned as
    _Arm._train does (tuning_harness.apply_for_cell, from the selection directory in the environment)."""

    prepare = RealArm.prepare

    def _train(self):
        self.tuned = PB.apply_for_cell("logreg", self.world.value, self.central_optimum_au_per_day)
        FakeArm.prepare(self)   # the driver, cut to N runners; it keeps an untuned fingerprint, which prepare replaces


@pytest.fixture
def tuned(cell_env, tmp_path, monkeypatch):
    """cell_env with _Arm the tuned stand-in and a tuned selection directory in the environment."""
    M = cell_env
    monkeypatch.setattr(M, "_Arm", TunedArm)
    monkeypatch.setenv(PB.SELECTION_ENV, _tuned_selection(str(tmp_path / "selection"), H.MEMBER))
    yield M
    PB.restore()


def _failures(M) -> list:
    if not os.path.exists(M.FAILURES_LOG):
        return []
    with open(M.FAILURES_LOG, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _manifest(path) -> dict:
    return json.loads(E.manifest_path(path).read_bytes().decode("utf-8"))


def test_a_tuned_cell_passes_the_cell_check(tuned):
    """run_cell on a tuned arm: the run passes cell_check and is made final."""
    M = tuned
    with H.quiet():
        rc = M.run_cell("heuristic", T, [R], 0, 0, 1)
    failures = _failures(M)
    assert rc == 0
    assert failures == [], [f["error"] for f in failures]
    assert M._done("heuristic", T, R)


def test_meta_json_and_both_manifests_record_prepares_fingerprint_with_its_tuning_block(tuned):
    M = tuned
    with H.quiet():
        M.run_cell("heuristic", T, [R], 0, 0, 1)
    assert M._done("heuristic", T, R), [f["error"] for f in _failures(M)]
    with open(os.path.join(M._run_dir("heuristic", T, R), "meta.json"), encoding="utf-8") as f:
        training = json.load(f)["training"]
    assert training["tuning"] == {"arm": "logreg", "member": H.MEMBER, "mode": "tuned", "draw": DRAW}
    name = E.runner_file_name("heuristic", H.MEMBER, "study", (T, R))
    race = os.path.join(race_day_record.RACE_DAY_DIR, name)
    panel = race[:-len(".json")] + ".panels.json"
    assert _manifest(race)["training_fingerprint"] == training
    assert _manifest(panel)["training_fingerprint"] == training


def test_a_tuned_confirmatory_cell_is_accepted_against_the_tuned_study_run(tuned, monkeypatch):
    """The study cell runs (cell_check bypassed, so this test shows the confirmatory check alone); a confirmatory arm of the
    same configuration, t, world and C, tuned alike, then passes _require_study_fingerprint in the real prepare."""
    from src.simulation import cell_check
    M = tuned
    monkeypatch.setattr(cell_check, "check_run", lambda *a, **k: None)
    with H.quiet():
        assert M.run_cell("heuristic", T, [R], 0, 0, 1) == 0
    assert M._done("heuristic", T, R), [f["error"] for f in _failures(M)]
    conf = TunedArm()
    conf.member = H.MEMBER   # as _Arm.__init__ sets it from a confirmatory store; the study run is compared
    conf.stores = SimpleNamespace(streams_seed=pg.CONFIRMATORY_SEED)   # prepare reads the store's seed
    conf.prepare()           # raises RuntimeError "... is not the study run's" unless the two are equal
    with open(os.path.join(M._run_dir("heuristic", T, R), "meta.json"), encoding="utf-8") as f:
        assert json.load(f)["training"] == conf.sim._training_fingerprint


def test_an_untuned_cell_records_the_fingerprint_as_before(cell_env):
    """No selection directory: no tuning block anywhere, meta.json's "training" is the untuned fingerprint, as before."""
    M = cell_env
    with H.quiet():
        assert M.run_cell("heuristic", T, [R], 0, 0, 1) == 0
    assert M._done("heuristic", T, R), [f["error"] for f in _failures(M)]
    with open(os.path.join(M._run_dir("heuristic", T, R), "meta.json"), encoding="utf-8") as f:
        assert json.load(f)["training"] == {"model_sha256": None, "training_logs_sha256": None}
