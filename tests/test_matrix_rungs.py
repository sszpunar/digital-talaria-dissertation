"""
The reference rungs in the study matrix.

The reference rungs (`ceiling-open`, `ceiling-closed`) run on the 300-runner subsample, study store only, refused
on a confirmatory store, with the floor's searched schedule as their start. The drivers are in
src/simulation/reference_rungs_simulation.py; this tests the matrix's wiring:
the configurations are in CONFIGS; a cell reads its member's rung-2 search record and runs; it is refused without
it, with another member's, with a record not searched from the member's own type_blind schedule, and on a
confirmatory store; _check_inputs requires exactly the subsample of the split (rung_ids_problem).

The cells run on the declared test cohort (tests/conftest.py), never the study cohort, at stand-in seeds.
The subsample is drawn from the study cohort's index range
(race_day_record.COHORT_INDEX_RANGES["study"]); in these tests that range is set to the test cohort's, so the draw
(reference_rungs.subsample_ids, unchanged) runs on the test cohort's simulated runners. The closed-loop cell is cut
to one runner (its rollouts are costly).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import types

import pytest

from src.evaluation import estimand as E
from tests.test_matrix_configs import C, R, T, WORLD, _schedule_file, _sha, matrix   # noqa: F401


@pytest.fixture
def rung_env(matrix, test_cohort, tmp_path, monkeypatch):
    """The matrix fixture, the study range set to the test cohort's, the member's type_blind schedule (the start
    one) and its rung-2 record (each subsample runner's picks under that schedule, reference_rungs.start_picks)."""
    from src.simulation import race_day_record
    from src.simulation import reference_rungs as RR
    from src.simulation import reference_rungs_simulation as rrs
    from src.simulation import type_blind_simulation as tbs
    from src.simulation.training_split import build_training_split
    M, arms = matrix
    monkeypatch.setitem(race_day_record.COHORT_INDEX_RANGES, "study", (1_100_000, 1_102_999))
    member = E.member_of(WORLD, C)
    tb_dir, rung_dir = str(tmp_path / "tb"), str(tmp_path / "rungs")
    floor = tbs.read_schedule(_schedule_file(tb_dir, member))
    _, simulation = build_training_split(list(test_cohort))
    keep = set(RR.subsample_ids([p.runner_id for p in simulation]))
    sub = [p for p in simulation if p.runner_id in keep]
    schedule = RR.RungSchedule.of(member, {p.runner_id: RR.start_picks(p, floor.schedule) for p in sub})
    from tests.test_study_wiring import rung_provenance
    record = rrs.schedule_record(schedule, rung=RR.OPEN, floor_schedule_sha256=floor.schedule.sha256,
                                 **rung_provenance(member))   # with its provenance
    os.makedirs(rung_dir, exist_ok=True)
    rrs.write_schedule(os.path.join(rung_dir, f"{member}.json"), record)
    monkeypatch.setenv(M.TYPE_BLIND_SCHEDULES_ENV, tb_dir)
    monkeypatch.setenv(M.RUNG_SCHEDULES_ENV, rung_dir)
    yield types.SimpleNamespace(M=M, arms=arms, member=member, rung_dir=rung_dir, tb_dir=tb_dir, record=record,
                                sub=[p.runner_id for p in sub], sim_ids=[p.runner_id for p in simulation],
                                floor=floor)


def test_the_rungs_are_matrix_configurations_after_type_blind_and_the_variant():
    from src.simulation import replicate_matrix as M
    assert M.CONFIGS[20:24] == ["type_blind", "logreg-interaction-shared", "ceiling-open", "ceiling-closed"]
    assert M.MODULES["ceiling-open"] == ("reference_rungs_simulation", "OpenLoopSimulation")
    assert M.MODULES["ceiling-closed"] == ("reference_rungs_simulation", "ClosedLoopSimulation")
    assert M.RUNG_CONFIGS == ("ceiling-open", "ceiling-closed")


@pytest.mark.parametrize("rung,n", [("ceiling-open", 3), ("ceiling-closed", 1)])
def test_a_rung_cell_runs_its_members_rung_two_schedule_on_the_subsample(rung_env, rung, n, monkeypatch):
    M = rung_env.M
    monkeypatch.setattr("tests.test_matrix_configs.N", n)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = M.run_cell(rung, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C)
    assert rc == 0, open(M.FAILURES_LOG, encoding="utf-8").read() if os.path.exists(M.FAILURES_LOG) else rc
    arm = rung_env.arms[0]
    assert arm.sim.RUNG == rung and arm.sim.schedule.sha256 == rung_env.record["schedule_sha256"]
    assert arm.simulation_ids == rung_env.sub[:n]
    path = os.path.join(rung_env.rung_dir, f"{rung_env.member}.json")
    meta = json.load(open(os.path.join(M._run_dir(rung, T, R, WORLD, C), "meta.json"), encoding="utf-8"))
    assert meta["training"]["schedule"] == {
        "member": rung_env.member, "rung": rung, "file": f"{rung_env.member}.json", "file_sha256": _sha(path),
        "schedule_sha256": rung_env.record["schedule_sha256"], "floor_schedule_sha256": rung_env.floor.schedule.sha256,
        "floor_file_sha256": _sha(os.path.join(rung_env.tb_dir, f"{rung_env.member}.json"))}
    assert meta["counts"]["log_runners"] == n


def test_the_matrix_requires_exactly_the_subsample_of_the_split(rung_env):
    M = rung_env.M
    assert M.rung_ids_problem(rung_env.sub, rung_env.sim_ids) is None
    for bad in (list(rung_env.sim_ids), list(rung_env.sub)[1:], list(reversed(rung_env.sub))):
        assert "the study's subsample" in M.rung_ids_problem(bad, rung_env.sim_ids)
    assert "no study subsample" in M.rung_ids_problem(rung_env.sub, rung_env.sim_ids[1:])


def test_a_rung_cell_is_refused_without_its_members_rung_two_schedule_from_its_own_floor(rung_env, monkeypatch):
    from src.simulation import reference_rungs as RR
    from src.simulation import reference_rungs_simulation as rrs
    M, member = rung_env.M, rung_env.member
    path = os.path.join(rung_env.rung_dir, f"{member}.json")

    def refused(match, rung="ceiling-open"):
        with pytest.raises(ValueError, match=match):
            M._Arm(rung, T, WORLD, C).prepare()
        for d in ("ceiling_open", "ceiling_closed"):
            assert not os.path.exists(os.path.join("data", d)), "built before the refusal"

    for rung in M.RUNG_CONFIGS:
        monkeypatch.delenv(M.RUNG_SCHEDULES_ENV)
        refused("no rung schedule directory", rung)
        monkeypatch.setenv(M.RUNG_SCHEDULES_ENV, rung_env.rung_dir)
    rrs.write_schedule(path, dict(rung_env.record, floor_schedule_sha256="0" * 64))    # another floor
    refused("was not searched from")
    rrs.write_schedule(path, dict(rung_env.record, rung=RR.CLOSED))                   # not rung 2's search
    refused("not rung 2's search record")
    other = next(m for m in E.MEMBERS if m != member)
    picks = {rid: list(v) for rid, v in rung_env.record["picks"].items()}
    rrs.write_schedule(path, rrs.schedule_record(RR.RungSchedule.of(other, picks), rung=RR.OPEN,
                                                 floor_schedule_sha256=rung_env.floor.schedule.sha256))
    refused("rung schedule, and this cell is")
    os.remove(path)
    refused("no searched rung schedule")
    rrs.write_schedule(path, rung_env.record)
    monkeypatch.delenv(M.TYPE_BLIND_SCHEDULES_ENV)
    refused("no schedule directory")                                                  # the floor is read too


def test_a_rung_cell_is_refused_on_a_confirmatory_store(rung_env):
    from src.simulation import run_stores
    M = rung_env.M
    for rung in M.RUNG_CONFIGS:
        with pytest.raises(run_stores.RunStoresRefused, match="refuse[sd].* permanently"):
            M._Arm(rung, T, WORLD, C, stores=types.SimpleNamespace(cohort="confirmatory", member=rung_env.member)
                   ).prepare()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = M.run_cell(rung, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C,
                            member=rung_env.member, store="no_such_store")
        assert rc != 0
        rec = [json.loads(line) for line in open(M.FAILURES_LOG, encoding="utf-8")][-1]
        assert rec["kind"] == "training" and "permanently" in rec["error"] and rec["config"] == rung
    assert not os.path.exists(os.path.join("data", "ceiling_open"))
    assert not os.path.exists(os.path.join("data", "ceiling_closed"))
