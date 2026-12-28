"""
The race day is one generated field with one source.

- Its declared value is the morning after the block, t = 140.0, with three
  conventions enumerated and the +/-1-week alternatives declared.
- Every reader wired to it resolves to the one module, and reads the value when
  called, so a change to the field reaches every reader.
- Only src/simulation/race_day.py assigns it, and only runner_physiology imports it.
- The read: race_day_state reads
  at race_day(offset_weeks) with the runner's intake marathon race speed, computed once at
  construction; it mutates nothing, consumes no draw, and no src/ code calls it.
"""

from __future__ import annotations

import ast
import inspect
import pickle
import random
from pathlib import Path

import numpy as np
import pytest

from src.data_gen.daniels import race_time_from_vdot
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, SIMULATION_WEEKS
from src.data_gen.profile_generator import build_profiles
from src.simulation import ground_truth_physiology as gt
from src.simulation import race_day as rd
from src.simulation import runner_physiology as rp

SRC = Path(__file__).resolve().parents[1] / "src"
FIELD_NAMES = {"RACE_DAY", "RACE_DAY_CONVENTIONS", "RACE_DAY_CONVENTION", "RACE_DAY_SENSITIVITY_WEEKS"}


def test_declared_value_is_the_morning_after_the_block():
    assert SIMULATION_WEEKS == 20
    assert rd.RACE_DAY == 140.0
    assert rd.RACE_DAY == rp.day_index(SIMULATION_WEEKS + 1, 1) == rp.day_index(21, 1)
    assert rd.RACE_DAY_CONVENTION == "day_after_block"
    assert rd.RACE_DAY_CONVENTIONS == {
        "block_last_day": 139.0, "day_after_block": 140.0, "second_day_after_block": 141.0}
    assert rd.RACE_DAY_CONVENTIONS["block_last_day"] == rp.day_index(SIMULATION_WEEKS, 7)
    # The read the field replaces: t = 119 is week 18 day 1, the first taper morning.
    assert rp.day_index(18, 1) == 119.0
    assert MARATHON_PHASE_SCHEDULE[17] != "taper" and MARATHON_PHASE_SCHEDULE[18] == "taper"
    assert max(MARATHON_PHASE_SCHEDULE) == SIMULATION_WEEKS and MARATHON_PHASE_SCHEDULE[SIMULATION_WEEKS] == "taper"


def test_the_one_week_alternatives_are_declared_and_nothing_else_is():
    assert rd.RACE_DAY_SENSITIVITY_WEEKS == (-1, 1)
    assert rd.race_day() == rd.race_day(0) == 140.0
    assert rd.race_day(-1) == 133.0 == rp.day_index(20, 1)
    assert rd.race_day(1) == 147.0 == rp.day_index(22, 1)
    for undeclared in (-2, 2, 3):
        with pytest.raises(ValueError, match="not declared"):
            rd.race_day(undeclared)


def test_every_wired_reader_resolves_to_the_one_field(monkeypatch):
    # The reader holds the module, not a copy of the value.
    assert rp.race_day_field is rd
    runner = build_profiles(1)[0]
    phys = rp.SimulatedPhysiology.for_profile(runner)
    # The read is at the
    # runner's race speed, not state()'s; on this unplayed block the two still agree, since speed reaches the state
    # only through the strength credit, and the played-block test below shows they differ.
    assert phys.race_day_state() == phys._tracker.state_at(rp.day_index(21, 1), phys.race_speed_kmh)

    seen = []
    real = phys._tracker.state_at
    monkeypatch.setattr(phys._tracker, "state_at", lambda t, *a, **k: seen.append(t) or real(t, *a, **k))
    phys.race_day_state()
    phys.race_day_state(1)
    monkeypatch.setattr(rd, "RACE_DAY", 141.0)          # change the field once, at its source
    phys.race_day_state()
    phys.race_day_state(-1)
    assert seen == [140.0, 147.0, 141.0, 134.0]


# ---------------------------------------------------------------- the read
def _played(runner):
    """The runner's physiology after a 20-week block with a run and a strength session each week, so the race
    day's strength window holds sessions and the read's speed reaches the state (through the strength credit)."""
    phys = rp.SimulatedPhysiology.for_profile(runner)
    for w in range(1, SIMULATION_WEEKS + 1):
        phys.record(w, 2, "easy_run", 4.0, 5.0, 50.0, "full")
        phys.record(w, 4, "strength_train", 6.0, 0.0, 40.0, "full")
    return phys


def test_the_race_speed_is_the_intake_marathon_speed_computed_once(monkeypatch):
    runner = build_profiles(1)[0]
    calls = []
    monkeypatch.setattr(rp, "race_time_from_vdot", lambda d, v: calls.append((d, v)) or race_time_from_vdot(d, v))
    phys = rp.SimulatedPhysiology.for_profile(runner)
    assert calls == [(42.195, phys._vdot)]
    assert phys.race_speed_kmh == 60.0 * 42.195 / race_time_from_vdot(42.195, phys._vdot)
    phys.race_day_state()
    phys.race_day_state(1)
    assert phys.fork().race_speed_kmh == phys.race_speed_kmh
    assert len(calls) == 1                                   # once, at construction; the read does not recompute it
    assert list(inspect.signature(rp.SimulatedPhysiology.race_day_state).parameters) == ["self", "offset_weeks"]


def test_the_read_is_at_the_race_day_with_the_race_speed():
    runner = build_profiles(1)[0]
    phys = _played(runner)
    speed = phys.race_speed_kmh
    assert speed != gt.STRENGTH_SPEED_REFERENCE_KMH
    # the precondition that makes the next assertion a test of the speed: the credit differs at the two speeds
    assert gt.strength_economy_credit(phys.params, speed) != gt.strength_economy_credit(
        phys.params, gt.STRENGTH_SPEED_REFERENCE_KMH)
    for k in (0, 1):
        assert phys.race_day_state(k) == phys._tracker.state_at(rd.race_day(k), speed)
    assert phys.race_day_state() != phys.state(21, 1)        # state()'s read is at 12 km/h
    assert phys.race_day_state().economy_factor != phys.state(21, 1).economy_factor


def test_the_read_mutates_nothing_and_consumes_no_draw(monkeypatch):
    runner = build_profiles(1)[0]
    phys = _played(runner)
    before = pickle.dumps(phys)
    np_before, py_before = pickle.dumps(np.random.get_state()), random.getstate()

    def no_draw(*a, **k):
        raise AssertionError("the race-day read reached a random stream")

    monkeypatch.setattr(rp, "pace_rng", no_draw)
    monkeypatch.setattr(gt, "physiology_rng", no_draw)
    monkeypatch.setattr(gt, "observe_performance", no_draw)
    monkeypatch.setattr(np.random, "default_rng", no_draw)
    reads = [phys.race_day_state(k) for k in (0, 1)]
    assert pickle.dumps(phys) == before                      # the runner's physiology is unchanged, byte for byte
    assert pickle.dumps(np.random.get_state()) == np_before and random.getstate() == py_before
    monkeypatch.undo()
    assert reads == [phys.race_day_state(k) for k in (0, 1)]  # and the read repeats


def test_no_src_code_calls_the_race_day_read():
    """The one caller of race_day_state under src/ is
    race_day_record.py, which writes the race-day file, and every driver calls it only after its week loop, so no
    selection or week reads it (tests/test_race_day_file.py, test_writing_the_file_changes_no_other_output).
    """
    callers = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "race_day_state":
                callers.append(path.relative_to(SRC.parent).as_posix())
    assert callers == ["src/simulation/race_day_record.py"]
    # and the drivers reach it only through race_day_record.write, after the week loop
    for path in sorted(SRC.rglob("*_simulation.py")):
        text = path.read_text(encoding="utf-8")
        if "race_day_record.write(" in text:
            call = text.index("race_day_record.write(")
            assert text.rfind("for week in range(1, SIMULATION_WEEKS + 1):", 0, call) != -1, path.name
            assert "metrics = self._run_week(" in text[:call], path.name


def _assigned_names(tree: ast.AST) -> set:
    names = set()
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])
        names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return names


def _imports_race_day(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "src.simulation.race_day" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (
                node.module == "src.simulation.race_day"
                or (node.module == "src.simulation" and any(a.name == "race_day" for a in node.names))):
            return True
    return False


def test_one_definition_and_one_importer_under_src():
    definers, importers = [], []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(SRC.parent).as_posix()
        if _assigned_names(tree) & FIELD_NAMES:
            definers.append(rel)
        if _imports_race_day(tree):
            importers.append(rel)
    assert definers == ["src/simulation/race_day.py"]
    assert importers == ["src/simulation/runner_physiology.py"]
