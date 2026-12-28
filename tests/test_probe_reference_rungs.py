"""
The timing probe `tools/probe_reference_rungs.py`, under
quarantine: probe-range runners only, stand-in seeds only, one kept file holding times,
counts, machine and process details and code hashes, no outcome field. Header: tests/test_reference_rungs.py.
"""
from __future__ import annotations

import json
import os

import pytest

from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as TBS
from src.simulation import reference_rungs as RR
from tests.test_reference_rungs import CLOSED_LOOP_SEEDS, OPEN_LOOP_SEEDS, quiet


def _probe():
    import importlib.util

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("probe_reference_rungs",
                                                  os.path.join(root, "tools", "probe_reference_rungs.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("index", [1_199_999, 1_203_000, 0, 2_999, 1_100_000, 2_000_000, 3_000_000])
def test_the_probe_refuses_runners_outside_its_range(index):
    probe = _probe()
    with pytest.raises(ValueError):
        probe.check_probe_runners([f"r{1_200_000:05d}", f"r{index:05d}"])
    probe.check_probe_runners([f"r{1_200_000:05d}", f"r{1_202_999:05d}"])


@pytest.mark.parametrize("seed", [42, 46, 1042, TBS.TUNING_SEEDS[3], OPEN_LOOP_SEEDS[2], CLOSED_LOOP_SEEDS[5]])
def test_the_probe_refuses_any_filed_seed_as_a_stand_in(seed):
    probe = _probe()
    with pytest.raises(ValueError):
        probe.check_stand_in_seeds([900001, seed])


@pytest.mark.parametrize("bad", [{"pace": 1.0}, {"times_s": {"race_day_value": 1.0}}, {"counts": {"picks": [1]}},
                                 {"times_s": {"probe_a_wall": "x", "objective": 2.0}}, {"unknown": 1}])
def test_the_kept_file_refuses_any_field_but_times_counts_machine_and_code(bad, tmp_path):
    probe = _probe()
    with pytest.raises(ValueError):
        probe.write_kept(str(tmp_path / "probe_timing.json"), bad)
    assert not (tmp_path / "probe_timing.json").exists()


def test_a_probe_run_keeps_one_file_with_no_outcome_field(tmp_path, monkeypatch):
    probe = _probe()
    seen = {}

    def fake_a(profiles, draws, realized):
        seen["a"] = [p.runner_id for p in profiles]
        return {"probe_a_wall_s": 1.0, "probe_a_cpu_s": 1.0}, {"probe_a_runner_weeks": 3, "probe_a_evaluations": 2}, \
            {p.runner_id: RR.start_picks(p, TB.Schedule.start()) for p in profiles}

    def fake_b(profiles, schedule, draws, realized):
        seen["b"] = sorted(schedule.runner_ids)
        return {"probe_b_wall_s": 2.0, "probe_b_cpu_s": 2.0}, {"probe_b_runner_weeks": 4, "probe_b_rollouts": 5}

    monkeypatch.setattr(probe, "probe_a", fake_a)
    monkeypatch.setattr(probe, "probe_b", fake_b)
    out = tmp_path / "probe_timing.json"
    with quiet():
        probe.main(["--runners", "2", "--out", str(out)])
    kept = json.loads(out.read_text())
    assert set(kept) <= set(probe.KEPT_TOP)
    flat = json.dumps(kept).lower()
    for word in ("pace", "performance", "adherence", "objective", "value", "pick", "race_day"):
        assert word not in flat.replace("probe_", "")
    assert seen["a"] == seen["b"] == [f"r{1_200_000 + i:05d}" for i in range(2)]
    assert kept["workdir_removed"] is True and not os.path.exists(kept["machine"]["workdir"])
