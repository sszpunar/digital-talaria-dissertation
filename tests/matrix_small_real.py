"""
The matrix's REAL arms on the declared test cohort, in a matrix cell
process (replicate_matrix._install_stand_in, which installs a module under tests/ named by REPLICATE_MATRIX_STAND_IN).
Not a test (it is not collected); a hook, as tests/matrix_stand_in.py is, except that nothing of the arm is
replaced: it trains and simulates as a study cell does.

install(M) does in the cell what tests/test_matrix_configs.py's `matrix` fixture does in-process:
  - FROZEN is the working directory's data/profiles (the test cohort, written there by the measurement) and its split;
  - _check_inputs checks the full split, then records the N runners run;
  - _Arm.prepare cuts the simulated runners to the first N after training, by the matrix's own _cut_to,
    never the training runners;
  - run_stores.RECORD_STUDY_STORE_BLOCKS is off (the test cohort is not the study store).

With SMALL_REAL_EVENTS (a directory, absolute) set, every near-zero-variance mask the arm computes and every mask it applies is
appended to <dir>/<pid>.jsonl with the cell's configuration and the calling function:
  - "fit": near_zero_variance.flagged_scaled_columns(X, groups), on the rows the caller passes;
  - "fit-tfn": the TFN scorer's runner_level_near_zero_variance(X, groups), with flagged_scaled_columns on the same
    rows beside it;
  - "apply": near_zero_variance.zero_flagged(Z, mask), the mask applied.
No outcome is recorded: only column indices, shapes and runner counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types

N_ENV = "SMALL_REAL_N"
EVENTS_ENV = "SMALL_REAL_EVENTS"


def _config() -> str:
    argv = sys.argv
    return argv[argv.index("--cell") + 1] if "--cell" in argv else "?"


def _caller(depth: int = 2) -> str:
    f = sys._getframe(depth)
    return f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}"


def _event(kind: str, **fields) -> None:
    d = os.environ.get(EVENTS_ENV)
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    line = json.dumps({"kind": kind, "config": _config(), "pid": os.getpid(), **fields}, sort_keys=True)
    with open(os.path.join(d, f"{os.getpid()}.jsonl"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _idx(mask) -> list:
    import numpy as np
    return [int(j) for j in np.flatnonzero(np.asarray(mask).astype(bool))]


def _record_constant_columns() -> None:
    import numpy as np
    from src.data_gen import near_zero_variance as nzv
    from src.models.tfn import cross_attention_scorer as cas

    real_flagged, real_zero, real_runner = nzv.flagged_scaled_columns, nzv.zero_flagged, \
        cas.runner_level_near_zero_variance

    def flagged(X, groups):
        groups = np.asarray(list(groups) if not isinstance(groups, np.ndarray) else groups)
        out = real_flagged(X, groups)
        X64 = np.asarray(X, dtype=np.float64)
        _event("fit", caller=_caller(), shape=list(X64.shape), runners=int(len(np.unique(groups.astype(str)))),
               flagged=_idx(out), constant=_idx(X64.std(axis=0) == 0.0))
        return out

    def zero(Z, mask):
        _event("apply", caller=_caller(), shape=list(np.shape(Z)), mask=_idx(mask))
        return real_zero(Z, mask)

    def runner(X, groups):
        groups = np.asarray(list(groups) if not isinstance(groups, np.ndarray) else groups)
        out = real_runner(X, groups)
        X64 = np.asarray(X, dtype=np.float64)
        _event("fit-tfn", caller=_caller(), shape=list(X64.shape), runners=int(len(np.unique(groups.astype(str)))),
               runner_level=_idx(out), flagged_scaled=_idx(real_flagged(X64, groups)),
               constant=_idx(X64.std(axis=0) == 0.0))
        return out

    nzv.flagged_scaled_columns, nzv.zero_flagged, cas.runner_level_near_zero_variance = flagged, zero, runner


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def install(M) -> None:
    """Called in a cell process, with the matrix module that runs the cell (__main__ there)."""
    from src.data_gen.profile_loader import load_profiles
    from src.simulation import run_stores
    from src.simulation.training_split import build_training_split

    n = int(os.environ.get(N_ENV, "3"))
    run_stores.RECORD_STUDY_STORE_BLOCKS = False
    training, simulation = build_training_split(load_profiles())
    full_ids = [p.runner_id for p in simulation]
    frozen = {name: _sha(os.path.join("data", "profiles", name)) for name in ("profiles.json", "profiles.csv")}
    frozen["split"] = hashlib.sha256(json.dumps([[p.runner_id for p in training], full_ids]).encode()).hexdigest()
    M.FROZEN = frozen
    real_check = M._check_inputs

    def check(arm):
        out = real_check(types.SimpleNamespace(simulation_ids=full_ids, sim=getattr(arm, "sim", None),
                                               stores=getattr(arm, "stores", None)))
        out["sim_ids"] = list(arm.simulation_ids)
        return out
    M._check_inputs = check
    real_prepare = M._Arm.prepare

    def prepare(self):
        real_prepare(self)
        M._cut_to(self, set(self.simulation_ids[:n]))   # the matrix's own cut, wherever the driver holds them
    M._Arm.prepare = prepare
    _record_constant_columns()
    _event("start", argv=list(sys.argv[1:]), cwd=os.getcwd(), n=n, training=len(training))
