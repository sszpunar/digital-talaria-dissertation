"""
The strength aerobic fraction f recorded in the race-day and panel files' manifest
(src/simulation/race_day_record.py), when it is not 0.

The rule:
  - the race-day and panel files' manifest records f when it is not 0 (as k and rho are recorded: absence at the
    default, so main-run manifests are unchanged byte for byte);
  - k and rho: settings_override.manifest_overrides(), {} at the defaults, else
    {settings_override.MANIFEST_KEY: {name: value, ...}}; f's name there is STRENGTH_AEROBIC_FRACTION
    (tests/test_strength_aerobic_fraction.py);
  - the f recorded is the run's own: its PhysiologyCohort's, fixed at the cohort's construction, the f every row of
    the file was played under; not the process's at the moment of writing;
  - its form: {settings_override.MANIFEST_KEY: {"STRENGTH_AEROBIC_FRACTION": f}}, the key and name the log and pretrain
    manifests give it. The drift table those manifests carry beside an override is not copied.

M1  At f = 0.3 and at f = 0.6 both manifests, the race-day file's and the panel file's, record f; the file reads back.
M2  At f = 0, the default, neither manifest carries the key: a main run's manifests are as before.
M3  The f recorded is the cohort's: with the module's f set back to 0 between the run and the write, the manifests
    still record the run's f.

Each run is the per-driver test's (tests/test_race_day_file.py: two runners of the declared test cohort, inside
the study range; selection stubbed; the evaluation removed), on one driver: the writer is shared by every driver.
No outcome figure is asserted or kept.
"""
from __future__ import annotations

import dataclasses
import json
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

from src.evaluation import estimand as E
from src.simulation import ground_truth_physiology as gt
from src.simulation import settings_override as so

F = "STRENGTH_AEROBIC_FRACTION"
DRIVER = "logreg"
T, R = 42, 42                                   # one of the declared seed pairs
MEMBER = "C300-turnover"


def _race_day_file_tests():
    from tests import test_race_day_file as RACE_DAY_FILE_TESTS
    return RACE_DAY_FILE_TESTS


@pytest.fixture(scope="module")
def runners(test_cohort):
    """Two runners of the declared test cohort, re-identified inside the study range, as the per-driver test's."""
    return [dataclasses.replace(p, runner_id=f"r{2_990 + i:05d}") for i, p in enumerate(test_cohort[:2])]


def _run_and_read(f, runners, tmp_path, monkeypatch, reset_before_write=False):
    """One run with the module's f at `f` from the driver's construction on; both manifests, read back."""
    RACE_DAY_FILE_TESTS = _race_day_file_tests()
    from src.simulation import race_day_record
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gt, "STRENGTH_AEROBIC_FRACTION", f)
    if reset_before_write:
        real = race_day_record.write

        def write(*args, **kwargs):
            gt.STRENGTH_AEROBIC_FRACTION = 0.0
            return real(*args, **kwargs)
        monkeypatch.setattr(race_day_record, "write", write)
    _, sim = RACE_DAY_FILE_TESTS.build(DRIVER, T, monkeypatch)
    RACE_DAY_FILE_TESTS.run(DRIVER, sim, runners, R)
    assert sim._physiology.strength_aerobic_fraction == f       # the run's own f (the construction's precondition)
    folder = tmp_path / "data" / "race_day"
    path = folder / f"{DRIVER}__{MEMBER}__study__t{T}_r{R}.json"
    assert sim.race_day_file == os.path.join("data", "race_day", path.name)
    names = sorted(n for n in os.listdir(folder) if n.endswith(".manifest"))
    assert names == [path.stem + ".manifest", path.stem + ".panels.manifest"], names
    E.read_runner_file(path, member=MEMBER, cohort="study", arm=DRIVER, seed_pair=(T, R))   # still reads back
    return {n: json.loads((folder / n).read_bytes()) for n in names}


@pytest.mark.parametrize("f", [0.3, 0.6])
def test_both_manifests_record_f_when_it_is_not_0(f, runners, tmp_path, monkeypatch):
    for name, manifest in _run_and_read(f, runners, tmp_path, monkeypatch).items():
        assert manifest[so.MANIFEST_KEY] == {F: f}, name


def test_at_f_0_neither_manifest_carries_the_key(runners, tmp_path, monkeypatch):
    for name, manifest in _run_and_read(0.0, runners, tmp_path, monkeypatch).items():
        assert so.MANIFEST_KEY not in manifest, name
        assert not any(F in json.dumps(v) for v in manifest.values()), name


def test_the_f_recorded_is_the_runs_own_not_the_modules_at_write_time(runners, tmp_path, monkeypatch):
    read = _run_and_read(0.3, runners, tmp_path, monkeypatch, reset_before_write=True)
    assert gt.STRENGTH_AEROBIC_FRACTION == 0.0                   # the module's f was 0 when the files were written
    for name, manifest in read.items():
        assert manifest[so.MANIFEST_KEY] == {F: 0.3}, name


def test_the_name_is_settings_overrides_registry_name_for_f():
    from src.simulation import race_day_record
    assert race_day_record.F_NAME == F and F in so.REGISTRY
