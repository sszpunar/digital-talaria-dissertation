"""
The orchestrator's real (not stand-in) search path and its plan, without running a search.

The stand-in tests replace the search itself, so these check what they cannot,
the wiring of study_orchestrator.run_unit to the search functions (type_blind_simulation.search_member and
reference_rungs_simulation.search_member, each with the unit's arm and member, a working directory inside the
unit's own, and rung 2's floor by absolute path) and to their write_schedule and read_schedule. The searches are
stubbed: a real search is a study run. Also: the plan's validation, and default_plan's shape.
"""

from __future__ import annotations

import inspect
import json
import os

import pytest

from src.simulation import study_orchestrator as J
from src.simulation import reference_rungs_simulation as RRS
from src.simulation import type_blind_simulation as TBS

M = "C300-turnover"


def _plan(units) -> dict:
    return {"schema": J.PLAN_SCHEMA, "schema_version": J.PLAN_SCHEMA_VERSION, "processes": 8,
            "race_day_dir": "data/race_day", "phases": [{"name": "rungs", "kind": "searches", "after": [],
                                                         "units": units}]}


def _write(tmp_path, plan) -> str:
    path = os.path.join(str(tmp_path), "plan.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    return path


def _stub(monkeypatch, module, calls, search):
    real = {n: inspect.signature(getattr(module, n)) for n in ("search_member", "write_schedule", "read_schedule")}

    def checked(*args, **kwargs):   # the orchestrator's call must bind to the search function's own signature
        real["search_member"].bind(*args, **kwargs)
        return search(*args, **kwargs)

    monkeypatch.setattr(module, "search_member", checked)

    def write(path, record):
        real["write_schedule"].bind(path, record)
        calls.append(("write", path, record))
        with open(path, "w", encoding="utf-8") as f:
            f.write("{}\n")
        return "sha"

    monkeypatch.setattr(module, "write_schedule", write)
    monkeypatch.setattr(module, "read_schedule",
                        lambda path: real["read_schedule"].bind(path) and calls.append(("read", path)))


def test_a_type_blind_unit_calls_the_filed_search(tmp_path, monkeypatch):
    monkeypatch.delenv(J.STAND_IN_ENV, raising=False)
    calls = []
    # the call carries the checkpoint directory inside the unit's own
    _stub(monkeypatch, TBS, calls, lambda arm, member, workdir=None, profiles=None, checkpoint_dir=None:
          calls.append(("search", arm, member, workdir, profiles, checkpoint_dir)) or {"record": arm})
    plan = _write(tmp_path, _plan([{"id": f"type_blind-ll:{M}", "search": "type_blind-ll", "member": M,
                                    "out": f"s/type_blind_ll/{M}.json", "after": []}]))
    work = os.path.join(str(tmp_path), "work")
    os.makedirs(work)
    partial = os.path.join(str(tmp_path), "out.json.partial")
    monkeypatch.chdir(tmp_path)
    assert J.run_unit(plan, f"rungs/type_blind-ll:{M}", work, partial) == 0
    assert calls == [("search", "type_blind-ll", M, os.path.join(work, "search"), None,
                      os.path.join(work, J.CHECKPOINT_DIR)),   # + the checkpoint directory
                     ("write", partial, {"record": "type_blind-ll"}), ("read", partial)]
    assert os.path.normcase(os.getcwd()) == os.path.normcase(work)   # the search ran in the unit's own directory


def test_a_rung_2_unit_calls_the_filed_search_from_its_floor(tmp_path, monkeypatch):
    monkeypatch.delenv(J.STAND_IN_ENV, raising=False)
    calls = []
    # the call carries checkpoint_dir
    _stub(monkeypatch, RRS, calls, lambda member, floor, stores=None, workdir=None, checkpoint_dir=None:
          calls.append(("search", member, floor, stores, workdir, checkpoint_dir)) or {"record": member})
    units = [{"id": f"type_blind:{M}", "search": "type_blind", "member": M, "out": f"s/type_blind/{M}.json",
              "after": []},
             {"id": f"ceiling-open:{M}", "search": "ceiling-open", "member": M, "out": f"s/rungs/{M}.json",
              "floor": f"s/type_blind/{M}.json", "after": [f"type_blind:{M}"]}]
    plan = _write(tmp_path, _plan(units))
    work = os.path.join(str(tmp_path), "work")
    os.makedirs(work)
    partial = os.path.join(str(tmp_path), "rung.json.partial")
    monkeypatch.chdir(tmp_path)
    assert J.run_unit(plan, f"rungs/ceiling-open:{M}", work, partial) == 0
    floor = os.path.join(str(tmp_path), "s", "type_blind", f"{M}.json")
    (_, member, got_floor, stores, workdir, ckpt), *rest = calls   # + ckpt
    assert (member, os.path.normpath(got_floor), stores, workdir) == (M, floor, None, os.path.join(work, "search"))
    assert ckpt == os.path.join(work, J.CHECKPOINT_DIR)
    assert os.path.isabs(got_floor)
    assert rest == [("write", partial, {"record": M}), ("read", partial)]


def test_the_plan_refuses_what_the_study_cannot_run():
    good = [{"id": f"type_blind:{M}", "search": "type_blind", "member": M, "out": "a.json", "after": []}]
    J.validate_plan(_plan(good))
    bad = [
        ("a search that is not a rung search", [dict(good[0], search="sasrec")]),
        ("a member outside the family", [dict(good[0], member="C325-turnover")]),
        ("rung 2 without its floor", [dict(good[0], search="ceiling-open")]),
        ("a dependency on a later unit", [dict(good[0], after=["later"])]),
        ("an output named as a partial", [dict(good[0], out="a.json" + J.PARTIAL_SUFFIX)]),
        ("one output twice", good + [dict(good[0], id="other")]),
    ]
    for why, units in bad:
        with pytest.raises(J.Refused):
            J.validate_plan(_plan(units))
    J.validate_plan(_plan([dict(good[0], search="sasrec")]), stand_in=True)   # the test mode's labels
    with pytest.raises(J.Refused):
        J.validate_plan(dict(_plan(good), processes=9))
    matrix = {"name": "m", "kind": "matrix", "after": [], "member": M, "cohort": "confirmatory",
              "configs": ["logreg"], "training_seeds": [42]}
    with pytest.raises(J.Refused):   # a confirmatory matrix needs its store
        J.validate_plan(dict(_plan(good), phases=[matrix]))
    with pytest.raises(J.Refused):   # an f matrix is study only
        J.validate_plan(dict(_plan(good), phases=[dict(matrix, store="s", f=0.3)]))
    with pytest.raises(J.Refused):   # 'after' names earlier phases only
        J.validate_plan(dict(_plan(good), phases=[dict(matrix, cohort="study", after=["later"])]))


def test_default_plan_has_the_record_shape(tmp_path):
    from src.evaluation import estimand as E
    stores = {m: f"stores/{m}" for m in E.MEMBERS}
    plan = J.default_plan(study_configs=["logreg", "type_blind"], confirmatory_configs=["logreg"], stores=stores,
                          analysis_dir="results/confirmatory", tuning_selection="selection", f_matrices=[(0.3, "turnover")])
    names = [p["name"] for p in plan["phases"]]
    assert names[0] == "rungs" and names[-1] == "analysis"
    rungs = plan["phases"][0]["units"]
    assert len(rungs) == 18
    for m in E.MEMBERS:
        r2 = next(u for u in rungs if u["id"] == f"ceiling-open:{m}")
        assert r2["after"] == [f"type_blind:{m}"] and r2["floor"] == f"data/study_run/schedules/type_blind/{m}.json"
        study = next(p for p in plan["phases"] if p["name"] == f"study:{m}")
        conf = next(p for p in plan["phases"] if p["name"] == f"confirmatory:{m}")
        assert study["after"] == ["rungs"] and conf["after"] == [f"study:{m}"] and conf["store"] == stores[m]
        assert study["rung_schedules"] == "data/study_run/schedules/rungs" and study["tuning_selection"] == "selection"
    f = next(p for p in plan["phases"] if p["name"].startswith("f0.3"))
    assert f["member"] == "C350-turnover" and f["cohort"] == "study" and f["f"] == 0.3
    analysis = plan["phases"][-1]
    assert set(analysis["after"]) == set(names[1:-1])
    assert [u["id"] for u in analysis["units"]] == ["headline", "descriptive"]
    with pytest.raises(ValueError):   # the callers refuse a table under data/
        J.default_plan(study_configs=["logreg"], confirmatory_configs=["logreg"], stores=stores,
                       analysis_dir="data/results")
