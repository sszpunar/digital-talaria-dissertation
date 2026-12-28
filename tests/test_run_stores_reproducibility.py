"""
A slow pin: every trained configuration, retrained from the study store in a fresh process, gives the study run's
training fingerprint. Each is trained twice in two fresh processes on S at one t and must give equal training
fingerprints.

The configurations are the matrix's trained ones (replicate_matrix.CONFIGS less heuristic and oracle, which train
nothing: 18) and TFN-no-physio, which is outside CONFIGS and run through its own driver. Each is trained by the
matrix's own code (_Arm(config, 42).prepare(), then _Arm.training_fingerprint(); TFN-no-physio: its prepare(), then
the same two digests of its recommender and training logs) in two processes started together, each in its own
working directory holding a copy of S (the study cohort built at the study's seeds). PYTHONHASHSEED is not set, as
the matrix's cells do not set it.

If a configuration does not reproduce, the check is not loosened: the test fails and names the configuration and the
fields that differ.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from tests import run_stores_harness as H

pytestmark = pytest.mark.slow

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAINED = ["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed", "logreg-interaction",
           "TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B",
           "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate", "TFN-no-physio",
           "logreg-interaction-shared"]   # the side variant trains
T = 42

CHILD = r"""
import json, os, sys
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import contextlib, io
config, t = sys.argv[1], int(sys.argv[2])
from src.simulation import replicate_matrix as M
with contextlib.redirect_stdout(io.StringIO()):
    if config == "TFN-no-physio":
        from src.simulation import tfn_no_physio_simulation as NP
        from src.data_gen.log_store import LogStore
        LogStore(log_dir=NP.TRAINING_LOG_DIR).clear_all()
        sim = NP.TFNNoPhysioSimulation(seed=t)
        sim.prepare()
        fp = {"model_sha256": M._arrays_sha256(sim._recommender),
              "training_logs_sha256": M._dir_sha256(NP.TRAINING_LOG_DIR)}
    else:
        arm = M._Arm(config, t)
        arm.prepare()
        fp = arm.training_fingerprint()
print("FINGERPRINT " + json.dumps(fp, sort_keys=True))
"""


def test_the_configurations_are_the_matrixs_trained_ones_and_tfn_no_physio():
    from src.simulation import replicate_matrix as M
    # type_blind trains nothing either.
    untrained = ("heuristic", "oracle") + M.TYPE_BLIND_CONFIGS + M.RUNG_CONFIGS   # nor do the rungs
    assert sorted(TRAINED) == sorted([c for c in M.CONFIGS if c not in untrained] + ["TFN-no-physio"])


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("t12b_study")
    H.build_study_store(str(root))
    return str(root)


@pytest.mark.parametrize("config", TRAINED)
def test_a_trained_configuration_reproduces_its_fingerprint_in_two_fresh_processes(config, study, tmp_path):
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONHASHSEED", None)
    procs = []
    for k in (1, 2):
        here = tmp_path / f"process_{k}"
        os.makedirs(here / "data" / "profiles")
        for f in ("profiles.json", "profiles.csv"):
            shutil.copyfile(os.path.join(study, "data", "profiles", f), here / "data" / "profiles" / f)
        out = open(here / "child.out", "w", encoding="utf-8")
        procs.append((here, out, subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-c", CHILD, config, str(T)],
                                                  cwd=here, env=env, stdout=out, stderr=subprocess.STDOUT)))
    prints = []
    for here, out, proc in procs:
        rc = proc.wait()
        out.close()
        text = (here / "child.out").read_text(encoding="utf-8", errors="replace")
        assert rc == 0, f"{config}: process {here.name} exited {rc}:\n{text[-3000:]}"
        line = [ln for ln in text.splitlines() if ln.startswith("FINGERPRINT ")]
        assert len(line) == 1, f"{config}: no fingerprint printed:\n{text[-3000:]}"
        prints.append(json.loads(line[0][len("FINGERPRINT "):]))
    a, b = prints
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert not differ, f"{config} at t={T} does not reproduce across two fresh processes: {differ}: {a} vs {b}"
    assert a["training_logs_sha256"]
