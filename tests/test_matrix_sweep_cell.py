"""
The settings sweep's cell target in the matrix,
replicate_matrix.sweep_cell_rows, which settings_sweep.FreshProcessCellRunner calls through
settings_sweep_cell as "src.simulation.replicate_matrix:sweep_cell_rows".

Tested here: the cell runs a matrix
configuration at the member's world and C under the installed settings, on the study store reached by path, in its
own working directory, and returns the race-day rows of exactly the 300-runner subsample (settings_sweep.subsample_ids),
writing nothing into the store's directory; it refuses before anything is built (settings not
installed or without a re-derived drift table, another member's world or C, an unknown configuration, a reference
rung, a malformed seed pair, a store not named by absolute path, a store whose runners are not the study cohort's,
the repository as working directory); an EconomyFactorNotPositiveError raised in training or in the run reaches the
cell module uncaught, which voids the cell.

The study cohort is not used: the store is the declared test cohort, and the study range
(race_day_record.COHORT_INDEX_RANGES["study"]) is set to the test cohort's for the subsample's draw. Seeds are
stand-ins.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os

import pytest

from src.evaluation import estimand as E

T, R = 900501, 900502                              # stand-ins
WORLD, C = "turnover", 300.0


def _tree_sha(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


@pytest.fixture
def sweep(test_cohort, tmp_path, monkeypatch):
    from src.data_gen import profile_generator as pg
    from src.evaluation import evaluator
    from src.simulation import race_day_record
    from src.simulation import run_stores
    from src.simulation import settings_override as so
    from src.simulation import settings_sweep as SW
    from src.simulation import replicate_matrix as M
    from src.simulation.training_split import build_training_split
    monkeypatch.setitem(race_day_record.COHORT_INDEX_RANGES, "study", (1_100_000, 1_102_999))
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    store = tmp_path / "study"
    store.mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        pg.save_profiles(list(test_cohort), str(store / "profiles.json"), str(store / "profiles.csv"))
    cell = tmp_path / "cell"
    cell.mkdir()
    monkeypatch.chdir(cell)
    _, simulation = build_training_split(list(test_cohort))
    settings = so.Settings.of(WORLD, central_optimum_au_per_day=C).with_drift_table(None)
    yield type("Sweep", (), dict(M=M, so=so, SW=SW, settings=settings, store=str(store),
                                 path=str(store / "profiles.json"), member=E.member_of(WORLD, C),
                                 sub=SW.subsample_ids([p.runner_id for p in simulation]),
                                 payload={"seed_pair": [T, R], "study_profiles": str(store / "profiles.json")}))
    so.uninstall()


def test_the_stand_in_seeds_are_not_filed():
    assert (T, R) not in E.SEED_PAIRS and T not in [t for t, _ in E.SEED_PAIRS]


def test_a_cell_returns_the_subsamples_race_day_rows_and_writes_nothing_into_the_store(sweep):
    before = _tree_sha(sweep.store)
    with sweep.so.applied(sweep.settings), contextlib.redirect_stdout(io.StringIO()):
        rows = sweep.M.sweep_cell_rows(sweep.settings, sweep.member, "heuristic", dict(sweep.payload))
    assert len(sweep.sub) == 300 and sorted(r for r, _, _ in rows) == list(sweep.sub)
    assert all(isinstance(b, float) and isinstance(c, float) and c > 0 for _, b, c in rows)
    assert _tree_sha(sweep.store) == before, "the cell wrote into the study store's directory"


def test_a_cell_is_refused_before_anything_is_built(sweep, monkeypatch):
    from src.simulation import race_day_record
    M, so = sweep.M, sweep.so

    def refused(match, settings=sweep.settings, member=sweep.member, arm="heuristic", payload=None, install=True):
        with contextlib.ExitStack() as st:
            if install:
                st.enter_context(so.applied(settings))
            with pytest.raises(M.SweepCellRefused, match=match):
                M.sweep_cell_rows(settings, member, arm, dict(sweep.payload) if payload is None else payload)
        assert not os.listdir("."), f"built before the refusal: {os.listdir('.')}"

    refused("installed", install=False)
    other = so.Settings.of(WORLD, central_optimum_au_per_day=C).with_drift_table(None)
    with so.applied(other):
        with pytest.raises(M.SweepCellRefused, match="installed"):
            M.sweep_cell_rows(so.Settings.of("monotone", central_optimum_au_per_day=C).with_drift_table(None),
                              sweep.member, "heuristic", dict(sweep.payload))
    refused("drift table", settings=so.Settings.of(WORLD, central_optimum_au_per_day=C))
    refused("and the cell is", member=next(m for m in E.MEMBERS if m != sweep.member))
    refused("not a matrix configuration", arm="TFN-no-physio")
    for rung in M.RUNG_CONFIGS:
        refused("reference rung", arm=rung)
    for bad in ([T], [T, "x"], (T, R), None):
        refused("seed pair", payload=dict(sweep.payload, seed_pair=bad))
    refused("absolute path", payload=dict(sweep.payload, study_profiles="profiles.json"))
    refused("absolute path", payload=dict(sweep.payload, study_profiles=None))
    monkeypatch.setitem(race_day_record.COHORT_INDEX_RANGES, "study", (0, 2_999))
    refused("store separation")
    repo = os.path.abspath(os.path.join(os.path.dirname(M.__file__), "..", ".."))
    with so.applied(sweep.settings):
        monkeypatch.chdir(repo)
        with pytest.raises(M.SweepCellRefused, match="own working directory"):
            M.sweep_cell_rows(sweep.settings, sweep.member, "heuristic", dict(sweep.payload))


@pytest.mark.parametrize("arm,where", [("heuristic", "the run"), ("logreg", "training")])
def test_the_economy_guard_reaches_the_cell_module_and_voids_the_cell(sweep, arm, where, monkeypatch):
    """A factor <= 0 planted at the guard's own raise site (PhysiologyTracker.state_at): in training (logreg's training
    logs are simulated) and in the run (the heuristic trains nothing). It is not caught between there and the cell
    module, which records a void."""
    from src.simulation import ground_truth_physiology as gt
    from src.simulation import settings_sweep_cell as cellmod

    def state_at(self, *a, **kw):
        raise gt.EconomyFactorNotPositiveError(f"planted: a factor <= 0 in {where} (test only)")
    monkeypatch.setattr(gt.PhysiologyTracker, "state_at", state_at)
    with sweep.so.applied(sweep.settings), contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(gt.EconomyFactorNotPositiveError, match=where):
            sweep.M.sweep_cell_rows(sweep.settings, sweep.member, arm, dict(sweep.payload))
    request = os.path.abspath("request.json")
    with open(request, "w", encoding="utf-8") as f:
        json.dump({"target": "src.simulation.replicate_matrix:sweep_cell_rows", "member": sweep.member, "arm": arm,
                   "payload": dict(sweep.payload)}, f)
    monkeypatch.setenv(sweep.so.ENV_NAME, sweep.settings.to_json())
    with contextlib.redirect_stdout(io.StringIO()):
        assert cellmod.main(request, os.path.abspath("result.json")) == 0
    sweep.so.uninstall()
    result = json.load(open("result.json", encoding="utf-8"))
    assert result["void"] is True and result["rows"] is None and "planted" in result["error"]
    assert not result.get("failed")
