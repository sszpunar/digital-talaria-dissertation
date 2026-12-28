"""
The matrix's output check expects the runners a ceiling arm simulates.

replicate_matrix._check_inputs verifies that a ceiling arm (ceiling-open, ceiling-closed) ran exactly the 300-runner
subsample of the split and hands those ids on to _check_outputs, not the split's 2,952. A test that replaces
_check_inputs with a fixture handing on the arm's own ids would not see a fault here.

Here _check_inputs and _check_outputs are the real ones, never replaced. The cells are the matrix's own (run_cell) on
the declared test cohort at stand-in seeds, with the whole subsample simulated. ceiling-closed's
selection stands in (rung 2's own pick, no rollouts: they take hours), as tests/test_race_day_file.py's does; its
stores, exports and checks are its own.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import inspect
import io
import json
import os
import sys
import types

import pytest

from tests.test_matrix_configs import C, R, T, WORLD, matrix   # noqa: F401
from tests.test_matrix_rungs import rung_env                   # noqa: F401
from src.simulation import replicate_matrix as RM

REAL_CHECK_INPUTS, REAL_PREPARE = RM._check_inputs, RM._Arm.prepare   # before any fixture replaces them
RUNGS = ("ceiling-open", "ceiling-closed")
OTHERS = [c for c in RM.CONFIGS if c not in RUNGS]


@pytest.fixture
def real(rung_env, monkeypatch):   # noqa: F811
    """rung_env with the real _check_inputs and the real, uncut _Arm.prepare put back."""
    monkeypatch.setattr(rung_env.M, "_check_inputs", REAL_CHECK_INPUTS)
    monkeypatch.setattr(rung_env.M._Arm, "prepare", REAL_PREPARE)
    return rung_env


def _run(M, config):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rc = M.run_cell(config, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C)
    fails = []
    if os.path.exists(M.FAILURES_LOG):
        with open(M.FAILURES_LOG, encoding="utf-8") as f:
            fails = [json.loads(line) for line in f]
    return rc, fails, os.path.join(M._run_dir(config, T, R, WORLD, C), "meta.json")


def _arm(config, ids, tmp_path=None, store_ids=()):
    """An arm as the checks read it; with tmp_path, a complete store and export of store_ids."""
    arm = types.SimpleNamespace(config=config, simulation_ids=list(ids), sim=None, stores=None)
    if tmp_path is not None:
        arm.log_dir, arm.eval_dir = str(tmp_path / "store_logs"), str(tmp_path / "store_eval")
        os.makedirs(arm.log_dir)
        os.makedirs(arm.eval_dir)
        for rid in store_ids:
            with open(os.path.join(arm.log_dir, f"{rid}.json"), "w", encoding="utf-8") as f:
                json.dump([{"log_id": f"{rid}-{k}"} for k in range(RM.LOG_ENTRIES_PER_RUNNER)], f)
        for name in RM.EVAL_FILES:
            with open(os.path.join(arm.eval_dir, name), "w", newline="", encoding="utf-8") as f:
                if name == "spss_export.csv":
                    w = csv.writer(f)
                    w.writerow(["runner_id"])
                    w.writerows([rid] for rid in store_ids for _ in range(RM.SPSS_ROWS_PER_RUNNER))
    return arm


# --- real ceiling cells through run_cell's whole check path ---------------------------------------------------------

@pytest.mark.parametrize("rung", RUNGS)
def test_a_ceiling_cell_passes_run_cells_whole_check_path(real, rung, monkeypatch):
    if rung == "ceiling-closed":
        from src.simulation import reference_rungs_simulation as rrs
        monkeypatch.setattr(rrs.ClosedLoopSimulation, "_select_plan", rrs.OpenLoopSimulation._select_plan)
    rc, fails, meta_path = _run(real.M, rung)
    assert rc == 0 and fails == [], [f["error"] for f in fails]
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["counts"] == {"log_runners": 300, "log_entries": 42_000, "distinct_log_ids": 42_000,
                              "spss_rows": 6_000, "spss_runners": 300}
    assert meta["split"]["evaluation_runners"] == 2952   # the split's own size


# --- the expected runners, by identity ------------------------------------------------------------------------------

@pytest.mark.parametrize("rung", RUNGS)
def test_a_ceilings_expected_runners_are_the_frozen_subsample(real, rung, tmp_path):
    from src.simulation import reference_rungs as RR
    out = RM._check_inputs(_arm(rung, real.sub))
    assert set(out["sim_ids"]) == set(RR.subsample_ids(real.sim_ids)) and len(out["sim_ids"]) == 300
    swapped = [next(i for i in real.sim_ids if i not in set(real.sub))] + real.sub[1:]
    for bad in (swapped, real.sub[1:], real.sim_ids):    # 300 other runners; 299; the whole split
        with pytest.raises(RuntimeError, match="the study's subsample"):
            RM._check_inputs(_arm(rung, bad))
    arm = _arm(rung, real.sub, tmp_path, store_ids=swapped)   # the right arm, 300 runners' logs, one of them another's
    with pytest.raises(RuntimeError, match="the store holds 300 runners' logs, not the 300 evaluation runners'"):
        RM._check_outputs(arm, RM._check_inputs(arm)["sim_ids"])


# --- every other arm is held to the whole split ---------------------------------------------------------------------

def test_another_arms_cell_with_a_300_runner_store_still_fails(real, monkeypatch):
    M = real.M

    def prepare(self):
        REAL_PREPARE(self)
        keep = set(real.sub)
        self.sim._simulation = [p for p in self.sim._simulation if p.runner_id in keep]   # simulation_ids: the split's
    monkeypatch.setattr(M._Arm, "prepare", prepare)
    _, fails, meta_path = _run(M, "heuristic")
    assert len(fails) == 1 and not os.path.exists(meta_path)
    assert ("the store holds 300 runners' logs, not the 2952 evaluation runners'; 42000 log entries, expected 413280; "
            "6000 SPSS rows, expected 59040") in fails[0]["error"]


def _changed_lines():
    """The line numbers of the ceiling branch's `else` body in _check_inputs."""
    lines, first = inspect.getsourcelines(REAL_CHECK_INPUTS)
    func = ast.parse("".join(lines)).body[0]
    branch = next(n for n in ast.walk(func) if isinstance(n, ast.If) and ast.unparse(n.test) ==
                  "getattr(arm, 'config', None) in RUNG_CONFIGS")
    inner = next(n for n in branch.body if isinstance(n, ast.If))
    return {first - 1 + k for n in inner.orelse for k in range(n.lineno, n.end_lineno + 1)}


def _executed(arm):
    """(the lines of _check_inputs run for `arm`, its result or its refusal)."""
    seen, code = set(), REAL_CHECK_INPUTS.__code__

    def trace(frame, event, _):
        if frame.f_code is not code:
            return None
        seen.add(frame.f_lineno)
        return trace
    before = sys.gettrace()
    sys.settrace(trace)
    try:
        out = REAL_CHECK_INPUTS(arm)
    except RuntimeError as exc:
        out = exc
    finally:
        sys.settrace(before)
    return seen, out


def test_no_other_configuration_executes_a_changed_line(real):
    """_check_inputs's ceiling lines run for the two ceilings and for no other configuration."""
    changed = _changed_lines()
    assert changed
    assert len(OTHERS) == 23
    for config in OTHERS:
        seen, out = _executed(_arm(config, real.sim_ids))
        assert out["sim_ids"] == real.sim_ids and seen and not seen & changed, config
        seen, out = _executed(_arm(config, real.sub))
        assert isinstance(out, RuntimeError) and "other runners than the split's" in str(out), config
        assert not seen & changed, config
    for rung in RUNGS:
        assert _executed(_arm(rung, real.sub))[0] & changed


def test_no_src_file_imports_the_orchestrator():
    """A cell's process cannot load study_orchestrator.py through any file under src/."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(RM.__file__)))
    found, n = [], 0
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            if not name.endswith(".py") or name == "study_orchestrator.py":
                continue
            n += 1
            path = os.path.join(base, name)
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            bodies = [node.body for node in ast.walk(tree) if isinstance(getattr(node, "body", None), list)]
            docs = {id(b.value) for body in bodies for b in body if isinstance(b, ast.Expr)}
            for node in ast.walk(tree):
                names = ([a.name for a in node.names] + [getattr(node, "module", None) or ""]
                         if isinstance(node, (ast.Import, ast.ImportFrom)) else
                         [node.value] if isinstance(node, ast.Constant) and isinstance(node.value, str)
                         and id(node) not in docs else [])
                if any("study_orchestrator" in x for x in names):
                    found.append(f"{os.path.relpath(path, root)}:{node.lineno}")
    assert n > 90
    assert found == []
