"""
test_confirmatory_physiology.py
-----------------------------------
Two defects that only a confirmatory cell can meet:

1. A confirmatory cell drawing its runners' physiology under the study's PHYSIOLOGY_SEED (refused by check_cohort_draw
   on the confirmatory cohort): every driver builds its PhysiologyCohort before its week loop opens the member's
   streams, so it must use the member's seed. The stand-in member lies outside the confirmatory range, where the guard
   does not refuse.
2. The orchestrator's audit of a confirmatory phase running the cell in a root with no study run, where
   replicate_matrix._require_study_fingerprint refuses it.

The confirmatory range is neither generated nor drawn here (the stand-in member only).
"""

from __future__ import annotations

import dataclasses
import json
import os

import pytest

from src.evaluation import evaluator
from src.simulation import study_orchestrator as J
from src.simulation import replicate_matrix as RM
from src.simulation import runner_physiology as rp
from tests import run_stores_harness as H

STUDY_SEEDS = (20261104, 5559606655155964395)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with H.world_of(tmp_path_factory.mktemp("w7jq")) as w:
        yield w


def _record_study(arm) -> None:
    run = RM._run_dir(arm.config, arm.t, 42, arm.world, arm.central_optimum_au_per_day)
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"training": arm.sim._training_fingerprint}, f)


@pytest.fixture(scope="module")
def arms(world):
    """A study heuristic cell and a confirmatory one of the stand-in member, prepared as the matrix prepares them."""
    with H.quiet():
        study = RM._Arm("heuristic", 42)
        study.prepare()
        _record_study(study)
        confirmatory = RM._Arm("heuristic", 42, stores=H.confirmatory_stores(world.member_dir))
        confirmatory.prepare()
    return study, confirmatory


def _params(phys) -> dict:
    return dataclasses.asdict(phys._tracker.params)


def test_a_confirmatory_cell_draws_physiology_under_the_members_seed(arms):
    _, arm = arms
    runners = arm.sim._simulation[:3]
    arm.sim._simulation = list(runners)
    with H.quiet():
        arm.simulate(42)
    assert arm.sim._physiology.seed == H.STAND_IN_SEED
    for p in runners:
        drawn = _params(arm.sim._physiology.of(p))
        assert drawn == _params(rp.SimulatedPhysiology.for_profile(p, H.STAND_IN_SEED))
        assert drawn != _params(rp.SimulatedPhysiology.for_profile(p, STUDY_SEEDS[0]))
    assert (rp.PHYSIOLOGY_SEED, rp.PACE_SEED) == STUDY_SEEDS   # restored


def test_a_study_cell_is_not_wrapped_and_keeps_the_study_seed(arms):
    study, confirmatory = arms
    assert "simulate" in vars(confirmatory.sim) and "simulate" not in vars(study.sim)
    study.sim._simulation = study.sim._simulation[:2]
    evaluator.set_profile_index(study.sim._simulation)   # a confirmatory run in this process set it to C's runners
    with H.quiet():
        study.simulate(42)
    assert study.sim._physiology.seed == STUDY_SEEDS[0]


def test_only_a_confirmatory_cell_reaches_the_wrapper(arms, monkeypatch):
    calls = []
    monkeypatch.setattr(RM, "_simulate_in_member_streams", lambda *a: calls.append(a))
    with H.quiet():
        RM._Arm("heuristic", 42).prepare()
    assert calls == []


def test_the_seeds_are_restored_when_a_run_fails():
    class Driver:
        def simulate(self, *args, **kwargs):
            seen.append((rp.PHYSIOLOGY_SEED, rp.PACE_SEED, args, kwargs))
            raise RuntimeError("planted")
    seen: list = []
    driver = Driver()
    RM._simulate_in_member_streams(driver, H.STAND_IN_SEED)
    for _ in range(2):                                          # a retry runs inside the streams again
        with pytest.raises(RuntimeError, match="planted"):
            driver.simulate(1, 2, seed=3)
    assert seen == [(H.STAND_IN_SEED, H.STAND_IN_SEED, (1, 2), {"seed": 3})] * 2
    assert (rp.PHYSIOLOGY_SEED, rp.PACE_SEED) == STUDY_SEEDS


@pytest.mark.parametrize("cohort", ["confirmatory", "study"])
def test_the_audit_root_holds_the_study_runs_a_confirmatory_cell_needs(cohort, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ("src", "data/profiles", "store"):
        os.makedirs(d)
    study = RM._run_dir("heuristic", 42, 42)
    os.makedirs(study)
    with open(os.path.join(study, "meta.json"), "w", encoding="utf-8") as f:
        f.write('{"training": "study"}')
    phase = {"name": f"{cohort}:C300-turnover", "kind": "matrix", "cohort": cohort, "member": "C300-turnover",
             "configs": ["heuristic"], "training_seeds": [42]}
    if cohort == "confirmatory":
        phase["store"] = "store"

    class Ledger:
        entries: list = []

        def append(self, *args, **kwargs):
            pass

    class Lock:
        def add(self, *args):
            pass
        remove = add
    seen = []

    class Popen:
        pid = 0

        def __init__(self, cmd, **kwargs):
            root = cmd[cmd.index("--matrix-root") + 1]
            at = os.path.join(root, study, "meta.json")
            seen.append(open(at, encoding="utf-8").read() if os.path.isfile(at) else None)

        def wait(self):
            return 2
    monkeypatch.setattr(J.subprocess, "Popen", Popen)
    monkeypatch.setattr(J._Run, "_wait_memory", lambda *a: None)
    run = J._Run({"phases": [phase], "race_day_dir": "data/race_day"}, "plan", Ledger(), Lock(), None)
    assert run._audit(phase) is False
    assert seen == [None if cohort == "study" else '{"training": "study"}'] * J.MAX_ATTEMPTS
