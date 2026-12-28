"""`type_blind-ll`, the like-for-like type_blind, as a study configuration.

It is the same policy form, search, cohort and draws as type_blind (`src/simulation/type_blind_simulation.py`,
ARMS), its schedule searched on the mean simulated session-adherence score; descriptive only (on the estimand's
exclusion list), substituted for type_blind inside the fixed class. Here: it is in CONFIGS after every existing
configuration, its cell runs the member's own
like-for-like schedule through the type_blind driver, it refuses type_blind's schedule (and type_blind's cell still
refuses its schedule), and no other configuration changes.

The cells are the matrix's own on the declared test cohort, cut to N runners, at stand-in seeds, through
`tests/test_matrix_configs.py`'s fixture.
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import pytest

from src.evaluation import estimand as E
from tests.test_matrix_configs import C, HEAD_CONFIGS, N, R, T, VARIANT, WORLD, _schedule_file, _sha, matrix  # noqa: F401

LL = "type_blind-ll"
# CONFIGS before type_blind-ll
CONFIGS_BEFORE = HEAD_CONFIGS + ["type_blind", VARIANT, "ceiling-open", "ceiling-closed"]
MODULES_BEFORE = {
    "logreg": ("logreg_simulation", "LogRegSimulation"),
    "xgb": ("xgb_simulation", "XGBSimulation"),
    "sasrec": ("sasrec_simulation", "SASRecSimulation"),
    "transformer": ("transformer_simulation", "TransformerSimulation"),
    "two_tower": ("two_tower_simulation", "TwoTowerSimulation"),
    "xgb-fixed": ("xgb_fixed_simulation", "XGBFixedSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
    "TFN-no-fitness": ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation"),
    "TFN-no-physio": ("tfn_no_physio_simulation", "TFNNoPhysioSimulation"),
    "TFN-no-constraint": ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
    "heuristic": ("oracle_simulation", "HeuristicSimulation"),
    "oracle": ("oracle_simulation", "OracleSimulation"),
    "type_blind": ("type_blind_simulation", "TypeBlindSimulation"),
    VARIANT: ("logreg_interaction_simulation", "LogRegInteractionSharedSimulation"),
    "ceiling-open": ("reference_rungs_simulation", "OpenLoopSimulation"),
    "ceiling-closed": ("reference_rungs_simulation", "ClosedLoopSimulation"),
}


def test_type_blind_ll_is_a_configuration_after_every_existing_one():
    from src.simulation import replicate_matrix as M
    assert M.CONFIGS[:len(CONFIGS_BEFORE)] == CONFIGS_BEFORE           # no existing index moves
    assert M.CONFIGS[len(CONFIGS_BEFORE):] == [LL]
    assert len(M.CONFIGS) == len(set(M.CONFIGS))
    assert M.TYPE_BLIND_CONFIGS == ("type_blind", LL)
    assert M.MODULES[LL] == ("type_blind_simulation", "TypeBlindSimulation")


def test_no_other_configuration_changes():
    from src.simulation import replicate_matrix as M
    assert {k: v for k, v in M.MODULES.items() if k != LL} == MODULES_BEFORE
    assert M.SIDE_VARIANTS == {VARIANT: "logreg-interaction"} and M.RUNG_CONFIGS == ("ceiling-open", "ceiling-closed")
    assert LL not in M.KERAS_CONFIGS and LL not in M.TFN_REPLICATES and LL not in M.TFN_LABELS
    assert M.TYPE_BLIND_SCHEDULE_ENVS["type_blind"] == (M.TYPE_BLIND_SCHEDULES_ENV, "--type-blind-schedules")


def test_the_definition_is_the_records_like_for_like():
    from src.simulation import type_blind as TB
    from src.simulation import type_blind_simulation as tbs
    assert tbs.ARMS[LL] == {"objective": "session_adherence", "sense": TB.MAXIMIZE, "directory": "type_blind_ll",
                            "descriptive_only": True}
    assert tbs.ARMS["type_blind"]["objective"] == "race_day_pace"


def test_a_type_blind_ll_cell_runs_its_members_like_for_like_schedule(matrix, tmp_path, monkeypatch):
    M, arms = matrix
    member = E.member_of(WORLD, C)
    ll_dir = str(tmp_path / "ll")
    path = _schedule_file(ll_dir, member, arm=LL, objective="session_adherence")
    monkeypatch.setenv(M.TYPE_BLIND_LL_SCHEDULES_ENV, ll_dir)
    monkeypatch.delenv(M.TYPE_BLIND_SCHEDULES_ENV, raising=False)   # type_blind's directory is not read
    with contextlib.redirect_stdout(io.StringIO()):
        rc = M.run_cell(LL, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C)
    assert rc == 0, open(M.FAILURES_LOG, encoding="utf-8").read() if os.path.exists(M.FAILURES_LOG) else rc
    from src.simulation import type_blind_simulation as tbs
    meta = json.load(open(os.path.join(M._run_dir(LL, T, R, WORLD, C), "meta.json"), encoding="utf-8"))
    assert meta["training"]["schedule"] == {"member": member, "file": f"{member}.json", "file_sha256": _sha(path),
                                            "schedule_sha256": tbs.read_schedule(path).schedule.sha256}
    assert meta["counts"]["log_runners"] == N
    sim = arms[0].sim
    assert sim.schedule_record == tbs.read_schedule(path) and sim.schedule_record.arm == LL
    assert sim.RACE_DAY_ARM == LL and sim.label == LL


def test_each_type_blind_configuration_refuses_the_others_schedule(matrix, tmp_path, monkeypatch):
    M, _ = matrix
    member = E.member_of(WORLD, C)
    d = str(tmp_path / "s")
    monkeypatch.delenv(M.TYPE_BLIND_LL_SCHEDULES_ENV, raising=False)
    with pytest.raises(M.ScheduleRefused, match="--type-blind-ll-schedules"):
        M._Arm(LL, T, WORLD, C).prepare()                            # no like-for-like directory set
    _schedule_file(d, member)                                        # type_blind's record in the like-for-like's file
    monkeypatch.setenv(M.TYPE_BLIND_LL_SCHEDULES_ENV, d)
    with pytest.raises(M.ScheduleRefused, match="type_blind's schedule; the matrix's type_blind-ll runs"):
        M._Arm(LL, T, WORLD, C).prepare()
    monkeypatch.setenv(M.TYPE_BLIND_SCHEDULES_ENV, d)
    _schedule_file(d, member, arm=LL, objective="session_adherence")
    with pytest.raises(M.ScheduleRefused, match="type_blind-ll's schedule; the matrix's type_blind runs"):
        M._Arm("type_blind", T, WORLD, C).prepare()
    assert not os.path.exists(os.path.join("data", "type_blind_ll")), "built before a refusal"
