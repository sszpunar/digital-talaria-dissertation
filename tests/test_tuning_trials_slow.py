"""
Equal tuning: the trials themselves, slow.

Each trial is re-run in a fresh process on a fixture and must give a byte-identical
score and model hash. No trial reads race day or any arm value. Per arm, one trial (draw 2, so a setting
other than the default reaches the arm) is run twice, each in a fresh Python process, on the suite's test cohort
(tests/conftest.py, indices 1,100,000 to 1,102,999; the fixture every arm suite trains on). In each process every
reader and writer of a race-day or arm value is replaced, before the trial starts, by one that raises: the race-day
record, the estimand's readers and computations, the race-day pace, and the 20 weeks (replicate_matrix._Arm.simulate).
Both runs must complete, and their scores (float.hex) and model hashes must be equal.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from src.tuning import tuning_harness as H
from src.tuning import tuning_spec as S

pytestmark = pytest.mark.slow

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMBER = "C350-turnover"
DRAW = 2

FORBID = r'''
import sys
sys.path.insert(0, REPO)
def _forbid(module, names):
    import importlib
    mod = importlib.import_module(module)
    for name in names:
        def refuse(*a, _n=f"{module}.{name}", **k):
            raise AssertionError(f"forbidden: a trial called {_n}")
        setattr(mod, name, refuse)
if ARM in ("sasrec", "transformer", "two_tower"):
    from src.models import keras_startup
    keras_startup.require()
import src.simulation.race_day_record as rdr
_forbid("src.simulation.race_day_record", [n for n in dir(rdr) if not n.startswith("_") and callable(getattr(rdr, n))
                                            and getattr(getattr(rdr, n), "__module__", "") == rdr.__name__])
_forbid("src.evaluation.estimand", ["read_runner_file", "load_member", "write_runner_file", "estimate_member",
                                    "bootstrap_member", "pace_table", "arm_means", "per_arm_table", "floor_counts",
                                    "floor_sensitivity"])
_forbid("src.simulation.race_day", ["race_day_pace"])
from src.simulation import replicate_matrix as RM
def _no_weeks(self, *a, **k):
    raise AssertionError("forbidden: a trial ran the 20 weeks")
RM._Arm.simulate = _no_weeks
from src.tuning import tuning_harness as H
H._trial_child(JOB)
print("TRIAL_DONE")
'''


@pytest.fixture(scope="module")
def cohort_dir(tmp_path_factory):
    from tests.conftest import build_test_cohort
    from src.data_gen import profile_generator as pg
    d = tmp_path_factory.mktemp("tuning_cohort")
    pg.save_profiles(build_test_cohort(), str(d / "profiles.json"), str(d / "profiles.csv"))
    return str(d)


def _run(arm, cohort, root, work):
    job = H.trial_job(arm, MEMBER, DRAW, root, cohort, work, repo=REPO)
    script = f"REPO = {REPO!r}\nARM = {arm!r}\nJOB = {json.dumps(job)}\n" + FORBID
    out = subprocess.run([sys.executable, "-X", "utf8", "-c", script], capture_output=True, text=True,
                         cwd=os.path.dirname(work), timeout=3600)
    assert "TRIAL_DONE" in out.stdout, (arm, out.stdout[-3000:], out.stderr[-3000:])
    with open(os.path.join(job["out_dir"], "trial.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("arm", S.ARMS)
def test_one_trial_per_arm_rerun_in_a_fresh_process_is_byte_identical_and_reads_no_outcome(arm, cohort_dir,
                                                                                         tmp_path):
    a = _run(arm, cohort_dir, str(tmp_path / "a"), str(tmp_path / "wa"))
    b = _run(arm, cohort_dir, str(tmp_path / "b"), str(tmp_path / "wb"))
    assert a["setting"] == b["setting"] == H.encode(S.setting(arm, DRAW))
    assert a["seed"] == b["seed"] == S.TRIAL_SEED
    assert a["score"]["hex"] == b["score"]["hex"]
    assert a["detail"]["trial_model_sha256"] == b["detail"]["trial_model_sha256"]
    assert a["detail"]["deployed_model_sha256"] == b["detail"]["deployed_model_sha256"]
    assert os.path.isdir(os.path.join(H.trial_dir(str(tmp_path / "a"), MEMBER, arm, DRAW), "model"))
    if arm == "TFN":   # the trial's model covers graph.npz
        assert a["detail"]["graph_npz_sha256"] == b["detail"]["graph_npz_sha256"] is not None
    if arm in S.TENSORFLOW_ARMS:   # the declared start-up, not intra-op 1
        assert a["threads"]["tensorflow_startup"]["onednn"] is True
        assert a["threads"]["tensorflow_startup"]["intra_op_env"] is None
    if S.ARM_FAMILY[arm] == S.TREES:   # n_jobs 1
        assert a["threads"]["xgb_n_jobs"] == 1
