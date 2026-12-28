"""
The launch-mode driver for tests/test_keras_startup.py.

Run as a script, in a fresh process, it loads what a launch mode loads before a TensorFlow arm's code, then either
reports the start-up state the arm's code meets (`state`) or runs one cut cell (`cell`) and writes its digests:

    python -B tests/keras_startup_harness.py <state|cell> <mode> <config> <out.json> [--plant]
        cwd: a run root (for `cell`, holding S at data/profiles/); the repository root is put on sys.path

The modes:
  matrix     replicate_matrix and its module-level imports first, then the arm through _Arm, as the matrix's cell
             process (`python -m src.simulation.replicate_matrix --cell ...`) loads it
  direct     the arm's own simulation module first (two_tower: and two_tower_pretrain), as its own CLI loads it
  model      the arm's Keras model module first
  tf_first   tensorflow imported first, before anything of the study's

`state`: after the mode's imports, _Arm(config, ...)._train is entered, and as it imports the arm's module the
module's simulation class (two_tower: and TwoTowerPretrain) is replaced by a stand-in that stops it before anything is
built (so nothing is trained); then the state TensorFlow is in is reported: its oneDNN flag (IsMklEnabled), the
TF_NUM_INTRAOP_THREADS the process holds, or the error the start-up raised.
`cell`: _Arm(config, 3042, "monotone", 350.0).prepare(), then simulate(45) on the first 4 runners of the simulated
half, and the sha256 of every file the run wrote, by path, with the
matrix's training fingerprint. Digests only.

--plant removes the setting: keras_startup's configure and require are replaced by no-ops before anything else
loads, so every module's call to them does nothing (the plant the tests require to fail).
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KIND, MODE, CONFIG, OUT = sys.argv[1:5]
PLANT = "--plant" in sys.argv[5:]
assert KIND in ("state", "cell") and MODE in ("matrix", "direct", "model", "tf_first"), (KIND, MODE)
WORLD, C, T, R = "monotone", 350.0, 3042, 45
N_SIMULATED = 4

if MODE == "tf_first":
    import tensorflow  # noqa: F401  (before anything of the study's)
sys.path.insert(0, ROOT)
if PLANT:
    from src.models import keras_startup
    keras_startup.configure = lambda: None
    keras_startup.require = lambda: None

FIRST = {
    "direct": {"sasrec": ["src.simulation.sasrec_simulation"],
               "transformer": ["src.simulation.transformer_simulation"],
               "two_tower": ["src.simulation.two_tower_simulation", "src.training.two_tower_pretrain"]},
    "model": {"sasrec": ["src.models.sasrec.sasrec_recommender"],
              "transformer": ["src.models.transformer.transformer_recommender"],
              "two_tower": ["src.models.two_tower.runner_tower"]},
}
for name in FIRST.get(MODE, {}).get(CONFIG, []):
    importlib.import_module(name)
from src.simulation import replicate_matrix as M   # noqa: E402


class _Stop(Exception):
    pass


def _onednn():
    if "tensorflow" not in sys.modules:
        return None
    from tensorflow.python.util import _pywrap_util_port
    return bool(_pywrap_util_port.IsMklEnabled())


out = {"kind": KIND, "mode": MODE, "config": CONFIG, "plant": PLANT,
       "env_at_launch": os.environ.get("TF_ENABLE_ONEDNN_OPTS")}
if KIND == "state":
    module, cls = M.MODULES[CONFIG]

    class _StandIn:
        def __init__(self, *a, **k):
            raise _Stop

    _import = importlib.import_module

    def _import_and_stand_in(name, *a, **k):
        # as _Arm._train imports the arm's module, in the matrix's order; its class is then replaced
        m = _import(name, *a, **k)
        if name == f"src.simulation.{module}":
            setattr(m, cls, _StandIn)
            if CONFIG == "two_tower":
                from src.training import two_tower_pretrain
                two_tower_pretrain.TwoTowerPretrain = _StandIn
        return m

    try:
        importlib.import_module = _import_and_stand_in
        with contextlib.redirect_stdout(io.StringIO()):
            M._Arm(CONFIG, T, WORLD, C)._train()
        out["error"] = None
    except _Stop:
        out["error"] = None
    except RuntimeError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        importlib.import_module = _import
    out["onednn"] = _onednn()
    out["intra_op_env"] = os.environ.get("TF_NUM_INTRAOP_THREADS")
else:
    with contextlib.redirect_stdout(io.StringIO()):
        arm = M._Arm(CONFIG, T, WORLD, C)
        arm.prepare()
        fingerprint = arm.training_fingerprint()
        sim = arm.sim
        if getattr(sim, "_split", None):
            training, simulation = sim._split
            sim._split = (training, simulation[:N_SIMULATED])
        sim._simulation = (sim._split[1] if getattr(sim, "_split", None) else sim._simulation[:N_SIMULATED])
        arm.simulate(R)
    files = {}
    for d, _, names in os.walk("."):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), ".").replace("\\", "/")
            if rel.startswith("data/profiles/") or rel == OUT.replace("\\", "/"):
                continue
            with open(os.path.join(d, n), "rb") as f:
                files[rel] = hashlib.sha256(f.read()).hexdigest()
    out.update({"fingerprint": fingerprint, "files": dict(sorted(files.items())), "onednn": _onednn()})
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, sort_keys=True)
