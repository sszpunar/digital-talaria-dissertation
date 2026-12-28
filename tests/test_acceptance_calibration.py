"""
The calibration entry, src/evaluation/acceptance_calibration.py.

The entry measures the acceptance limbs (acceptance.py's own measuring functions, unchanged) on the calibration cohort,
the probe range's indices 1,200,000 to 1,202,999, at the study's slope and at slope 0. Each guard clause
has a test here, and each test carries a plant that breaks its clause and is caught:
  (1) it refuses any runner outside the calibration range (study, confirmatory, practice or any other id);
  (2) it imports no src/models module, plan-maker, arm driver, reference rung or estimand (sys.modules allowlist);
  (3) it writes nothing under data/ (a listing hash before and after) and works in a temporary directory;
  (4) it keeps only the limb table per (C, world, slope), the times and machine details;
  (5) it computes no pace, P-bar, delta or arm value (its source names none of the estimand's functions).
Every runner measured here is a calibration runner (two or three of them); no study or confirmatory runner is read.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def cal():
    """The module under test, imported at call time so that a missing module fails each test, not collection."""
    from src.evaluation import acceptance_calibration
    return acceptance_calibration


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, "-X", "utf8", "-B", "-c", code], cwd=ROOT, capture_output=True, text=True,
                          timeout=600)


# (1) the calibration range only -------------------------------------------------------------------------------

@pytest.mark.parametrize("index", [0, 2999, 2_000_000, 2_002_999, 3_000_000, 1_199_999, 1_203_000])
def test_refuses_any_runner_outside_the_calibration_range(index):
    c = cal()
    with pytest.raises(ValueError, match="calibration range"):
        c.check_calibration_ids([SimpleNamespace(runner_id=f"r{index:05d}")])


def test_refuses_a_runner_whose_id_is_not_generated():
    with pytest.raises(ValueError, match="calibration range"):
        cal().check_calibration_ids([SimpleNamespace(runner_id="constructed-1")])


def test_calibration_profiles_are_the_probe_range_and_pass():
    c = cal()
    ps = c.calibration_profiles(3)
    assert [p.runner_id for p in ps] == ["r1200000", "r1200001", "r1200002"]
    c.check_calibration_ids(ps)
    assert (c.CAL_FIRST, c.CAL_LAST) == (1_200_000, 1_202_999)
    with pytest.raises(ValueError):
        c.calibration_profiles(3001)


def test_plant_1_a_study_runner_handed_to_the_member_measurement_is_refused():
    """Plant: a study-cohort profile (index 7) among calibration runners. The measurement refuses before any draw."""
    c = cal()
    from src.data_gen import profile_generator as pg
    study = pg._generate_profile(index=7, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(7), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
    with pytest.raises(ValueError, match="calibration range"):
        c.measure_member(c.calibration_profiles(1) + [study], 350.0, "turnover")


# (2) imports ----------------------------------------------------------------------------------------------------

def test_a_measurement_loads_only_the_allowed_modules_in_a_fresh_process():
    r = _run(
        "import sys\n"
        "from src.evaluation import acceptance_calibration as c\n"
        "c.measure_member(c.calibration_profiles(1), 350.0, 'monotone')\n"
        "c.check_modules()\n"
        "src = sorted(m for m in sys.modules if m == 'src' or m.startswith('src.'))\n"
        "assert set(src) <= set(c.ALLOWED_MODULES), sorted(set(src) - set(c.ALLOWED_MODULES))\n"
        "print('OK', len(src))\n")
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("OK")


@pytest.mark.parametrize("plant", ["src.evaluation.estimand", "src.simulation.type_blind",
                                   "src.simulation.race_day_record", "src.models"])
def test_plant_2_a_forbidden_import_is_caught(plant):
    """Plant: a forbidden module imported into the process. check_modules refuses."""
    r = _run(f"import importlib\nfrom src.evaluation import acceptance_calibration as c\n"
             f"importlib.import_module({plant!r})\nc.check_modules()\n")
    assert r.returncode != 0
    assert "refused" in r.stderr and plant in r.stderr


def test_no_forbidden_name_is_in_the_allowlist():
    c = cal()
    for m in c.ALLOWED_MODULES:
        assert not m.startswith(("src.models", "src.training", "src.tuning")), m
        assert m not in ("src.evaluation.estimand", "src.simulation.race_day_record", "src.simulation.run_world",
                         "src.simulation.reference_rungs", "src.simulation.type_blind"), m
        assert not m.endswith("_simulation"), m


# (3) nothing written under data/ ---------------------------------------------------------------------------------

def test_quarantine_passes_when_nothing_is_written(tmp_path):
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    (data / "sub" / "a.json").write_text("{}")
    out = cal().quarantined(lambda: 42, str(data))
    assert out == 42


def test_plant_3_a_write_under_data_is_caught(tmp_path):
    """Plant: the measured function writes a file under the data directory. The listing differs and it is refused."""
    data = tmp_path / "data"
    data.mkdir()

    def writes():
        (data / "race_day.json").write_text("{}")
        return 1

    with pytest.raises(RuntimeError, match="data"):
        cal().quarantined(writes, str(data))


def test_plant_3b_a_write_in_the_working_directory_lands_in_a_removed_temporary_directory(tmp_path):
    """Plant: a relative write. It lands in the temporary working directory, which is removed after."""
    data = tmp_path / "data"
    data.mkdir()
    seen = {}

    def writes_here():
        seen["cwd"] = os.getcwd()
        Path("runner_file.json").write_text("{}")
        return 1

    cal().quarantined(writes_here, str(data))
    assert seen["cwd"] != str(ROOT) and not os.path.exists(seen["cwd"])


# (4) only the limb table is kept --------------------------------------------------------------------------------

_TABLE: dict = {}


def _table():
    """One member table on 2 calibration runners, measured once per session (each measurement re-derives the
    drift table twice); every caller gets its own deep copy."""
    import copy
    c = cal()
    if "t" not in _TABLE:
        _TABLE["t"] = c.member_table(c.measure_member(c.calibration_profiles(2), 350.0, "turnover"))
    return copy.deepcopy(_TABLE["t"])


def test_a_member_table_passes_the_check_and_holds_every_limb_at_both_slopes():
    c = cal()
    t = _table()
    c.check_table(t)
    assert t["member"] == "C350-turnover" and t["runners"] == 2
    assert set(t["slopes"]) == {"0.001", "0.0"}
    for s in ("0.001", "0.0"):
        assert set(t["slopes"][s]) == {"AT-2 share", "AT-2b", "AT-4"}
    assert set(t["at_study_slope"]["AT-3"]["value"]) == {"runners_at_floor", "runners"}


@pytest.mark.parametrize("bad", ["pace", "p_bar", "delta", "arm", "estimand", "r1200000", "first_floor_day"])
def test_plant_4_a_kept_key_outside_the_limb_table_is_refused(bad):
    """Plant: one forbidden key added anywhere in the table. check_table refuses it."""
    c = cal()
    t = _table()
    t["slopes"]["0.001"]["AT-4"]["value"][bad] = 1
    with pytest.raises(ValueError, match="refused"):
        c.check_table(t)
    t2 = _table()
    t2[bad] = 1
    with pytest.raises(ValueError, match="refused"):
        c.check_table(t2)


# (5) no pace, P-bar, delta or arm value ---------------------------------------------------------------------------

def test_the_module_source_names_no_estimand_function():
    c = cal()
    c.check_source(Path(c.__file__).read_text(encoding="utf-8"))


@pytest.mark.parametrize("plant", ["E.race_day_pace(x)", "arm_means(rows)", "percentile_interval(d)",
                                   "p_bar = 1", "delta = a - b", "from src.evaluation import estimand"])
def test_plant_5_a_computation_of_the_comparison_in_the_source_is_caught(plant):
    c = cal()
    text = Path(c.__file__).read_text(encoding="utf-8") + "\n" + plant + "\n"
    with pytest.raises(ValueError, match="refused"):
        c.check_source(text)


# The measurement is acceptance.py's own ---------------------------------------------------------------------------

def test_units_equal_acceptance_member_units():
    from src.evaluation import acceptance as A
    c = cal()
    ps = c.calibration_profiles(2)
    mine = c.member_units(ps, 300.0, "turnover")
    theirs = A._member_units(ps, 300.0, "turnover", _token=A._ENTRY)
    for a, b in zip(mine, theirs):
        assert a.key == b.key and a.weeks == b.weeks
        assert a.new_physiology().params == b.new_physiology().params


def test_limbs_equal_acceptance_measure_member_at_both_slopes():
    """The values at the study's slope and at slope 0 equal acceptance.measure_member's on the same runners."""
    from src.evaluation import acceptance as A
    c = cal()
    ps = c.calibration_profiles(2)
    for world in ("turnover", "monotone"):
        mine = c.measure_member(ps, 400.0, world)
        ref = A.measure_member(A._member_units(ps, 400.0, world, _token=A._ENTRY), 400.0, world, _token=A._ENTRY)
        for s in (A.STUDY_SLOPE, A.ZERO_SLOPE):
            for limb in A.SLOPE_LIMBS:
                assert mine.by_slope[s][limb] == ref.by_slope[s][limb], (world, s, limb)
        assert mine.limbs["AT-3"] == ref.limbs["AT-3"]
        for limb in A.LIMBS:
            assert mine.counts(limb) == ref.counts(limb)
        assert mine.passes_in_full == ref.passes_in_full


def test_members_and_the_screen():
    c = cal()
    assert c.members() == [(300.0, "turnover"), (300.0, "monotone"), (350.0, "turnover"), (350.0, "monotone"),
                           (400.0, "turnover"), (400.0, "monotone")]
    assert c.members(screen_c=350.0) == [(350.0, "turnover"), (350.0, "monotone")]
    assert c.SCREEN_RUNNERS == 600
    with pytest.raises(ValueError):
        c.members(screen_c=325.0)


def test_cli_keeps_the_table_and_times_only_and_is_reproducible(tmp_path):
    """End to end on 2 calibration runners at one member: two processes write byte-equal tables, the
    times go to their own file, and the data directory's listing is unchanged."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.txt").write_text("x")
    outs = []
    for k in (1, 2):
        out = tmp_path / f"table_{k}.json"
        r = subprocess.run([PY, "-X", "utf8", "-B", "-m", "src.evaluation.acceptance_calibration", "--runners", "2",
                            "--member", "350,turnover", "--out", str(out), "--data-dir", str(data)],
                           cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
        outs.append(out)
    assert outs[0].read_bytes() == outs[1].read_bytes()
    t = json.loads(outs[0].read_text(encoding="utf-8"))
    cal().check_table(t)
    times = json.loads((tmp_path / "table_1.times.json").read_text(encoding="utf-8"))
    assert set(times) == {"wall_s", "cpu_s", "machine", "code_sha256"}
    assert sorted(p.name for p in data.iterdir()) == ["x.txt"]
