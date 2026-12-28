"""
tuning_harness.py
--------------
Equal tuning: the harness a study run uses mechanically.

Settings come only from the constants in tuning_spec (FILED_DRAWS, DEFAULTS).

The hooks. Every arm's own module exposes TUNING_SETTING. apply(arm, setting) is the one way a setting
reaches an arm: for the trees and logistic arms it sets the module's TUNING_SETTING, which the recommender reads when it
is built; for the neural arms it sets the named constants WIDTH_LIST and DROPOUT_LIST name (read at call time by each
arm's construction sites) and records the setting in TUNING_SETTING. It is applied
in a trial's or a cell's own process only, once; restore() undoes it (tests).

A trial is one (arm, member, draw), run by run_trial in a new process started with the spawn method and
given only its argument dictionary. In that process: a new working directory (every relative data/ path the arm
writes lands there); the cohort's profiles copied in as data/profiles; for the TensorFlow arms the declared start-up
(keras_startup.require(): refused in any other state); the setting applied; the arm trained exactly as a
matrix cell trains it (replicate_matrix._Arm(config, seed, world, C)._train()); then scored:
    trees     fit on the 39 runners outside the shared held-out set, mean squared error on the 9's rows (continuous
              adherence), xgb's own steps (its input range fitted on the 39, applied to both);
    logistic  logreg: fit on the 39 (the near-zero-variance check on those rows first), mean log-loss on the 9's rows
              (binarized label); logreg-interaction: leave-one-runner-out over the 48 at this C, mean
              log-loss over all rows (the near-zero-variance check per fold, in loro_scores), the shared split the
              side figure;
    neural    the arm's own best-epoch validation loss under its early-stopping procedure (the 9 held out).
It writes trial.json and its model into its own folder; selection reads only trial.json files (select()).

After selection: every arm's cell at training seed 42 trains at the chosen setting. For the early-stopping
arms that is the chosen trial's own training, so the cell's model must equal the trial's: check_cell() refuses the
cell otherwise. The trees and logistic arms' trial already did the refit on all 48 (_Arm._train), so the same check
holds for logreg, logreg-interaction, xgb and xgb-fixed. At seeds 1042 to 4042 the chosen setting is reused.

The side variant: the selection also records, for logreg-interaction, the
draw with the lowest side score (ties to the smaller C) and the hash of the rows its trials scored; the variant's cell
(logreg-interaction-shared) trains at that draw's C, and at seed 42 check_side_cell refuses it unless its own
directory's rows hash equal and its refit is that trial's.

The fall-back is "equal at zero" for every arm at once: every arm at draw 1, its default, which is the arm
without tuning. A run with no selection directory is that fall-back for every arm; a run with one requires a
complete selection (all eight arms) for its member, so no arm is ever tuned alone.

Nothing here reads race day, an arm value or the confirmatory cohort: a trial refuses a cohort holding any
evaluation-only runner, and trains only.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.tuning import tuning_spec as S

SCHEMA = "talaria-tuning-trial"
SELECTION_SCHEMA = "talaria-tuning-selection"
VERSION = 1
SELECTION_ENV = "TALARIA_TUNING_SELECTION_DIR"   # set by replicate_matrix --tuning-selection; read in each cell

# The arm's configuration in the replicate matrix
ARM_CONFIG: Dict[str, str] = {a: a for a in S.ARMS}

# Every TFN-derived configuration that trains the scorer trains at TFN's selected setting
TFN_ROWS: Tuple[str, ...] = ("TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B",
                             "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate", "TFN-no-physio")

# Where each arm's hook lives (a test asserts every one exposes TUNING_SETTING)
HOOK_MODULE: Dict[str, str] = {
    "logreg": "src.models.logreg.logreg_recommender",
    "logreg-interaction": "src.models.logreg.logreg_interaction_recommender",
    "xgb": "src.models.xgb.xgb_recommender",
    "xgb-fixed": "src.models.xgb.xgb_fixed_recommender",
    "two_tower": "src.models.two_tower.runner_tower",
    "sasrec": "src.models.sasrec.sasrec_recommender",
    "transformer": "src.models.transformer.transformer_recommender",
    "TFN": "src.models.tfn.tfn_recommender",
}

# The scaled widths, per neural arm: (module, constant, the head count it must stay a multiple of).
WIDTH_LIST: Dict[str, Tuple[Tuple[str, str, int], ...]] = {
    "sasrec": (("src.models.sasrec.sasrec_recommender", "D_MODEL", 2),        # NUM_HEADS = 2
               ("src.models.sasrec.sasrec_recommender", "D_FF", 1),
               ("src.models.sasrec.sasrec_recommender", "HEAD_HIDDEN", 1)),
    "transformer": (("src.models.transformer.transformer_recommender", "D_MODEL", 4),   # NUM_HEADS = 4
                    ("src.models.transformer.transformer_recommender", "D_FF", 1),
                    ("src.models.transformer.transformer_recommender", "HEAD_HIDDEN", 1)),
    # Each tower's own categorical embedding widths are read at call time in RunnerTower.__init__
    # and PlanTower.__init__.
    "two_tower": (("src.models.two_tower.runner_tower", "HIDDEN_LAYER_1", 1),   # both towers (build_plan_tower)
                  ("src.models.two_tower.runner_tower", "HIDDEN_LAYER_2", 1),
                  ("src.models.two_tower.runner_tower", "GENDER_EMBED_DIM", 1),           # runner tower only
                  ("src.models.two_tower.plan_tower", "ACTIVITY_TYPE_EMBED_DIM", 1),      # plan tower only
                  ("src.models.two_tower.plan_tower", "TRAINING_PHASE_EMBED_DIM", 1)),    # plan tower only
    "TFN": (("src.models.tfn.cross_attention_scorer", "ATTN_DIM", 4),         # multihead N_HEADS = 4
            ("src.models.tfn.cross_attention_scorer", "HIDDEN_DIM", 1),
            ("src.models.tfn.multihead_scorer", "ATTN_DIM", 4),               # its import-time copies
            ("src.models.tfn.multihead_scorer", "HIDDEN_DIM", 1),
            ("src.models.tfn.uncertainty", "ATTN_DIM", 4),
            ("src.models.tfn.uncertainty", "HIDDEN_DIM", 1),
            ("src.models.tfn.graph_encoder", "GRAPH_HIDDEN", 1)),
}
# Derived, set with the widths: multihead's HEAD_DIM = ATTN_DIM // N_HEADS
DERIVED: Dict[str, Tuple[Tuple[str, str, str, int], ...]] = {
    "TFN": (("src.models.tfn.multihead_scorer", "HEAD_DIM", "ATTN_DIM", 4),),
}
# The dropout constants a neural setting sets (TFN: the training rate is also the MC inference rate)
DROPOUT_LIST: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "sasrec": (("src.models.sasrec.sasrec_recommender", "DROPOUT_RATE"),),
    "transformer": (("src.models.transformer.transformer_recommender", "DROPOUT_RATE"),),
    "two_tower": (("src.models.two_tower.runner_tower", "DROPOUT_RATE"),),
    "TFN": (("src.models.tfn.cross_attention_scorer", "DROPOUT_RATE"),
            ("src.models.tfn.uncertainty", "DROPOUT_RATE")),
}

_APPLIED: Dict[str, Any] = {}          # arm -> the setting applied in this process
_ORIGINAL: Dict[Tuple[str, str], Any] = {}


class TuningRefused(RuntimeError):
    """A trial, a selection or a cell that does not meet the tuning specification."""


# ---------------------------------------------------------------------------------------------------------------------
# The hooks
# ---------------------------------------------------------------------------------------------------------------------

def scaled(width: int, m: float, multiple_of: int, where: str) -> int:
    """width x m, which must be an integer multiple of multiple_of. No rounding direction is specified;
    every listed width times every filed m is exact, so any other product is refused rather than rounded."""
    product = width * m
    if product != int(product) or int(product) <= 0 or int(product) % multiple_of:
        raise TuningRefused(f"{where}: {width} x {m} = {product} is not a positive integer multiple of {multiple_of}")
    return int(product)


def _check_setting(arm: str, setting: Mapping[str, Any]) -> Dict[str, Any]:
    keys = {name for name, _, _ in S.RANGES[S.ARM_FAMILY[arm]]}
    if set(setting) != keys:
        raise TuningRefused(f"{arm}'s setting names {sorted(setting)}; the arm's family names {sorted(keys)}")
    return dict(setting)


def _set(module: str, name: str, value: Any) -> None:
    mod = importlib.import_module(module)
    if (module, name) not in _ORIGINAL:
        _ORIGINAL[(module, name)] = getattr(mod, name)
    setattr(mod, name, value)


def apply(arm: str, setting: Mapping[str, Any], trial: bool = False) -> None:
    """Put the setting into the arm's hook, in this process (once). trial is kept for the callers: a trial puts
    nothing more into the hook (xgb's n_jobs = 1 is XGB_PARAMS's, everywhere)."""
    if arm not in S.ARM_FAMILY:
        raise TuningRefused(f"the tuning harness tunes {S.ARMS}; not {arm!r}")
    setting = _check_setting(arm, setting)
    if arm in _APPLIED:
        if _APPLIED[arm] == setting:
            return
        raise TuningRefused(f"{arm} already has tuning setting {_APPLIED[arm]} in this process; refused {setting}")
    if arm in S.TENSORFLOW_ARMS:
        from src.models import keras_startup
        keras_startup.require()   # the start-up, before the arm's module loads TensorFlow
    family = S.ARM_FAMILY[arm]
    hook = HOOK_MODULE[arm]
    if family == S.NEURAL:
        m = float(setting["width_multiplier"])
        for module, name, multiple in WIDTH_LIST[arm]:
            base = _ORIGINAL.get((module, name), getattr(importlib.import_module(module), name))
            _set(module, name, scaled(int(base), m, multiple, f"{module}.{name}"))
        for module, name, source, divisor in DERIVED.get(arm, ()):
            _set(module, name, getattr(importlib.import_module(module), source) // divisor)
        for module, name in DROPOUT_LIST[arm]:
            _set(module, name, float(setting["dropout"]))
        _set(hook, "TUNING_SETTING", dict(setting))
    else:
        # No thread count is added here; xgb_recommender.XGB_PARAMS holds n_jobs = 1.
        value = dict(setting)
        _set(hook, "TUNING_SETTING", value)
    _APPLIED[arm] = setting


def restore() -> None:
    """Undo every apply() in this process (tests)."""
    for (module, name), value in _ORIGINAL.items():
        setattr(importlib.import_module(module), name, value)
    _ORIGINAL.clear()
    _APPLIED.clear()


def setting_arm(config: str) -> Optional[str]:
    """The tuned arm whose setting a matrix configuration trains at, or None (the references). The side
    variant trains through logreg-interaction's hook, at the side choice (apply_for_cell)."""
    if config in TFN_ROWS:
        return "TFN"
    if config == SIDE_CONFIG:
        return SIDE_ARM
    return config if config in S.ARM_FAMILY else None


# ---------------------------------------------------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------------------------------------------------

def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return _sha256_bytes(f.read())


def _dir_sha256(path: str) -> str:
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(f"{os.path.relpath(p, path).replace(os.sep, '/')}\t{_file_sha256(p)}\n".encode())
    return h.hexdigest()


def _code_sha256(repo: str) -> str:
    h = hashlib.sha256()
    src = os.path.join(repo, "src")
    paths = []
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        paths += [os.path.join(root, f) for f in files if f.endswith(".py")]
    for p in sorted(paths, key=lambda q: os.path.relpath(q, repo).replace(os.sep, "/")):
        h.update(f"{os.path.relpath(p, repo).replace(os.sep, '/')}\t{_file_sha256(p)}\n".encode())
    return h.hexdigest()


def _head(repo: str) -> str:
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def encode(value: Any) -> Any:
    """A setting or score value written exactly: floats as float.hex beside their repr."""
    if isinstance(value, float):
        return {"hex": value.hex(), "repr": repr(value)}
    if isinstance(value, Mapping):
        return {k: encode(v) for k, v in value.items()}
    return value


def decode(value: Any) -> Any:
    if isinstance(value, Mapping) and set(value) == {"hex", "repr"}:
        return float.fromhex(value["hex"])
    if isinstance(value, Mapping):
        return {k: decode(v) for k, v in value.items()}
    return value


def _threads_record(arm: str) -> Dict[str, Any]:
    rec = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                          "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                                          "TF_ENABLE_ONEDNN_OPTS")}
    if S.ARM_FAMILY[arm] == S.TREES:   # the count the arm builds with
        from src.models.xgb import xgb_recommender as xr
        rec["xgb_n_jobs"] = xr.XGB_PARAMS["n_jobs"]
    if arm in S.TENSORFLOW_ARMS:
        from src.models import keras_startup
        rec["tensorflow_startup"] = {"onednn": keras_startup.onednn_enabled(),
                                     "intra_op_env": os.environ.get(keras_startup.INTRA_OP_ENV),
                                     "declared": "keras_startup.require"}
    return rec


# ---------------------------------------------------------------------------------------------------------------------
# One trial, in its own spawned process
# ---------------------------------------------------------------------------------------------------------------------

def _refuse_evaluation_only(profiles_path: str) -> List:
    from src.data_gen import evaluation_ranges as ER
    from src.data_gen.profile_loader import load_profiles
    profiles = load_profiles(profiles_path)
    ER.refuse_evaluation_only([p.runner_id for p in profiles], "a tuning trial's cohort")
    return profiles


def _held_split(runners) -> Tuple[Any, List[str]]:
    import numpy as np
    from src.data_gen.validation_runners import validation_runners
    runners = np.asarray(runners).astype(str)
    held = sorted(validation_runners(runners.tolist()))
    return np.isin(runners, held), held


def _score_trees(arm: str, arm_obj, profiles) -> Dict[str, Any]:
    import numpy as np
    import xgboost as xgb
    from src.data_gen import parity_features as pf
    from src.models import input_range as ir
    params = dict(arm_obj.sim.recommender._params)   # the setting, n_jobs (XGB_PARAMS's 1) and seed, as built
    if arm == "xgb":
        from src.models.xgb import xgb_recommender as xr
        X, y, runners = xr.build_training_data(profiles, arm_obj.training_dir, return_runners=True)
        cols = range(X.shape[1] - pf.N_PARITY_FEATURES)
    else:
        from src.models.xgb import xgb_fixed_recommender as xf
        X, y, runners = xf.training_rows(profiles, arm_obj.training_dir)
        cols = range(xf.N_FIXED_FEATURES)
    held, held_ids = _held_split(runners)
    rng = ir.fit_range(X[~held], cols)
    model = xgb.XGBRegressor(**params)
    model.fit(ir.clip(X[~held], rng), y[~held])
    err = model.predict(ir.clip(X[held], rng)).astype(np.float64) - y[held].astype(np.float64)
    return {"score": float(np.mean(err ** 2)), "score_kind": "mean squared error, continuous adherence, the 9",
            "held_out_runners": held_ids, "fit_rows": int((~held).sum()), "scored_rows": int(held.sum()),
            "trial_model_sha256": _sha256_bytes(bytes(model.get_booster().save_raw("json"))),
            "_model": ("xgb", model)}


def _score_logreg(arm_obj, profiles) -> Dict[str, Any]:
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from src.data_gen import near_zero_variance as nzv
    from src.data_gen import parity_features as pf
    from src.models import input_range as ir
    from src.models.logreg import logreg_recommender as lr
    from src.simulation.replicate_matrix import _arrays_sha256
    X, y, runners = lr.build_training_data(profiles, arm_obj.training_dir, return_runners=True)
    held, held_ids = _held_split(runners)
    X_fit, y_fit = X[~held], y[~held]
    # The near-zero-variance rule applied on these rows, in logreg's scaler.
    flagged = nzv.flagged_scaled_columns(X_fit, runners[~held])
    rng = ir.fit_range(X_fit, range(X.shape[1] - pf.N_PARITY_FEATURES))
    classes = np.unique(y_fit)
    final = (("constant", DummyClassifier(strategy="constant", constant=int(classes[0]))) if len(classes) < 2
             else ("logreg", LogisticRegression(**arm_obj.sim.recommender._params)))
    pipe = Pipeline([("scaler", lr.FlaggedZeroScaler(flagged=flagged)), final])
    pipe.fit(ir.clip(X_fit, rng), y_fit)
    proba = pipe.predict_proba(ir.clip(X[held], rng))
    pos = list(pipe.classes_).index(1) if 1 in list(pipe.classes_) else None
    p = proba[:, pos] if pos is not None else np.zeros(int(held.sum()))
    return {"score": float(log_loss(y[held], p, labels=[0, 1])),
            "score_kind": "mean log-loss, binarised label, the 9", "held_out_runners": held_ids,
            "fit_rows": int((~held).sum()), "scored_rows": int(held.sum()),
            "trial_model_sha256": _arrays_sha256(pipe), "_model": ("joblib", pipe)}


def rows_sha256(X, y, groups) -> str:
    """The training rows a logistic-interaction fit reads, (X, y, groups), as one hash: each array's
    dtype and shape, then its bytes (groups as the runner ids joined by newlines). The side variant's cell compares
    its own directory's rows with the rows the trials' side scores were computed on."""
    import numpy as np
    h = hashlib.sha256()
    for a in (np.ascontiguousarray(X), np.ascontiguousarray(y)):
        h.update(f"{a.dtype.str}{a.shape}\n".encode())
        h.update(a.tobytes())
    g = [str(x) for x in np.asarray(groups).tolist()]
    h.update(f"groups{len(g)}\n".encode())
    h.update("\n".join(g).encode())
    return h.hexdigest()


def _score_interaction(arm_obj, profiles, seed: int) -> Dict[str, Any]:
    from src.models.logreg import logreg_interaction_recommender as li
    X, y, groups = li.build_training_data(profiles, arm_obj.training_dir)
    C = float(li.TUNING_SETTING["C"])
    loro = li.loro_scores(X, y, groups, [C], seed)[0]            # governing (near-zero-variance check per fold)
    side = li.shared_split_scores(X, y, groups, [C], seed)[0]    # the side figure
    # training_rows_sha256: the rows both scores were computed on
    return {"score": float(loro["mean_log_loss"]),
            "score_kind": "leave-one-runner-out over the 48, mean log-loss over all rows",
            "side_score": float(side["mean_log_loss"]),
            "side_score_kind": "the shared split: fitted on the 39, scored on the 9",
            "held_out_runners": side["held_out_runners"], "fits": int(loro["fits"]),
            "fits_ended_by_iteration_limit": int(loro["fits_ended_by_iteration_limit"]),
            "training_rows_sha256": rows_sha256(X, y, groups),
            "trial_model_sha256": None, "_model": None}


def _score_neural(arm: str, arm_obj) -> Dict[str, Any]:
    if arm in ("sasrec", "transformer"):
        rec = arm_obj.sim.recommender
        stop = dict(rec.stop_record)
        score = float(rec.model.history.history["val_loss"][stop["kept_epoch"] - 1])
    elif arm == "two_tower":
        stop = dict(arm_obj.pretrain.stop_record)
        score = float(arm_obj.pretrain.best_val_loss)
    else:
        scorer = arm_obj.sim.recommender.scorer
        stop = dict(scorer.stop_record)
        score = float(scorer.best_val_loss)
    return {"score": score, "score_kind": "the arm's own best-epoch validation loss, the 9",
            "stop": stop, "trial_model_sha256": None, "_model": None}


def _save_model(arm: str, arm_obj, scored: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """The trial's model into out_dir/model, and its hashes (TFN's covers graph.npz)."""
    import joblib
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    saved = scored.pop("_model")
    if saved is not None:
        kind, model = saved
        if kind == "xgb":
            model.save_model(os.path.join(model_dir, "trial_fit.json"))
        else:
            joblib.dump(model, os.path.join(model_dir, "trial_fit.pkl"))
    if arm == "TFN":
        arm_obj.sim.recommender.save(model_dir=os.path.join(model_dir, "TFN"))
        graph = os.path.join(model_dir, "TFN", "graph.npz")
        scored["graph_npz_sha256"] = _file_sha256(graph) if os.path.exists(graph) else None
    fp = arm_obj.training_fingerprint()
    scored["deployed_model_sha256"] = fp["model_sha256"]
    scored["training_logs_sha256"] = fp["training_logs_sha256"]
    if scored.get("trial_model_sha256") is None:
        scored["trial_model_sha256"] = fp["model_sha256"]   # early-stopping arms and the interaction arm
    return scored


def _trial_child(args: Dict[str, Any]) -> None:
    """The trial's whole life, in its own spawned process. Writes trial.json last (its presence means complete); on
    an error, trial_error.json (the error's type and text and the times) beside it, and the error is raised."""
    wall0, cpu0 = time.perf_counter(), time.process_time()
    try:
        _trial_body(args, wall0, cpu0)
    except BaseException as exc:
        if os.path.isdir(args["out_dir"]) or os.path.isdir(os.path.dirname(args["out_dir"])):
            os.makedirs(args["out_dir"], exist_ok=True)
            write_json(os.path.join(args["out_dir"], "trial_error.json"), {
                "schema": SCHEMA + "-error", "arm": args["arm"], "member": args["member"], "draw": args["draw"],
                "error_type": type(exc).__name__, "error": str(exc)[:2000],
                "times_s": {"wall": round(time.perf_counter() - wall0, 3),
                            "cpu": round(time.process_time() - cpu0, 3)}})
        raise


def _trial_body(args: Dict[str, Any], wall0: float, cpu0: float) -> None:
    arm, member, draw, seed = args["arm"], args["member"], int(args["draw"]), int(args["seed"])
    repo, out_dir, workdir = args["repo"], args["out_dir"], args["workdir"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if arm in S.TENSORFLOW_ARMS:
        from src.models import keras_startup
        keras_startup.require()   # the declared start-up, first, before anything; refused in any other state
    if os.path.commonpath([os.path.abspath(workdir), os.path.abspath(args["profiles_dir"])]) == \
            os.path.abspath(args["profiles_dir"]):
        raise TuningRefused(f"the trial's working directory {workdir} is inside its profiles directory")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(workdir, exist_ok=False)
    os.chdir(workdir)
    shutil.copytree(args["profiles_dir"], os.path.join("data", "profiles"))
    profiles_path = os.path.join("data", "profiles", "profiles.json")
    setting = S.setting(arm, draw)
    apply(arm, setting, trial=True)
    profiles = _refuse_evaluation_only(profiles_path)
    from src.evaluation import estimand
    from src.simulation import replicate_matrix as RM
    world, c = estimand.member_world_and_c(member)
    arm_obj = RM._Arm(ARM_CONFIG[arm], seed, world=world, central_optimum_au_per_day=c)
    arm_obj._train()
    if S.ARM_FAMILY[arm] == S.TREES:
        scored = _score_trees(arm, arm_obj, profiles)
    elif arm == "logreg":
        scored = _score_logreg(arm_obj, profiles)
    elif arm == "logreg-interaction":
        scored = _score_interaction(arm_obj, profiles, seed)
    else:
        scored = _score_neural(arm, arm_obj)
    scored = _save_model(arm, arm_obj, scored, out_dir)
    record = {
        "schema": SCHEMA, "version": VERSION,
        "arm": arm, "member": member, "draw": draw, "setting": encode(setting), "seed": seed,
        "score": encode(scored.pop("score")),
        "stop": scored.pop("stop", None),
        "head": _head(repo),
        "input_sha256": {"profiles.json": _file_sha256(profiles_path), "src": _code_sha256(repo),
                         "training_logs": scored.get("training_logs_sha256")},
        "threads": _threads_record(arm),
        "detail": {k: encode(v) for k, v in scored.items()},
        "times_s": {"wall": round(time.perf_counter() - wall0, 3), "cpu": round(time.process_time() - cpu0, 3)},
    }
    tmp = os.path.join(out_dir, "trial.json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, os.path.join(out_dir, "trial.json"))


def trial_dir(root: str, member: str, arm: str, draw: int) -> str:
    return os.path.join(root, member, arm, f"d{int(draw)}")


def run_trials(jobs: Sequence[Mapping[str, Any]], workers: int) -> List[int]:
    """Each job (a trial's argument dictionary) in a new spawn process, at most `workers` at once. Returns exit
    codes in job order. The parent passes nothing but each job's dictionary.

    At most sequence_cap.SEQUENCE_CAP of the running trials
    (src/simulation/sequence_cap.py) are a sasrec or transformer trial; while that many run, the next lighter trial in
    job order takes the free slot (sequence_cap.first_startable), so trials may start out of job order. Each trial is
    still its own spawned process given only its dictionary, so what it writes does not depend on when it starts
    (tests/test_sequence_cap.py, S3 and S5)."""
    from src.simulation import sequence_cap
    ctx = multiprocessing.get_context("spawn")
    pending = list(range(len(jobs)))          # job positions not yet started, in job order
    running: List[Tuple[int, Any]] = []
    codes: Dict[int, int] = {}

    def arm_of(i: int) -> str:
        return str(jobs[i].get("arm", ""))

    while pending or running:
        while pending and len(running) < max(1, int(workers)):
            sequence_running = sum(1 for j, _ in running if sequence_cap.is_sequence_arm(arm_of(j)))
            i = sequence_cap.first_startable(pending, arm_of, sequence_running)
            if i is None:
                break
            pending.remove(i)
            p = ctx.Process(target=_trial_child, args=(dict(jobs[i]),))
            p.start()
            running.append((i, p))
        for i, p in list(running):
            p.join(timeout=0.5)
            if p.exitcode is not None:
                codes[i] = p.exitcode
                running.remove((i, p))
    return [codes[i] for i in range(len(jobs))]


def trial_job(arm: str, member: str, draw: int, root: str, profiles_dir: str, work_root: str,
              seed: int = S.TRIAL_SEED, repo: Optional[str] = None) -> Dict[str, Any]:
    """The argument dictionary of one trial: all it receives."""
    repo = repo or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return {"arm": arm, "member": member, "draw": int(draw), "seed": int(seed), "repo": os.path.abspath(repo),
            "profiles_dir": os.path.abspath(profiles_dir), "out_dir": os.path.abspath(trial_dir(root, member, arm, draw)),
            "workdir": os.path.abspath(os.path.join(work_root, f"{member}_{arm}_d{int(draw)}"))}


# ---------------------------------------------------------------------------------------------------------------------
# Selection: reads only trial.json files
# ---------------------------------------------------------------------------------------------------------------------

def read_trial(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("schema") != SCHEMA or rec.get("version") != VERSION:
        raise TuningRefused(f"{path} is not a tuning trial record")
    return rec


def choose(arm: str, trials: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The lowest score; exact ties to the smaller C (logistic), else the lower draw."""
    if S.ARM_FAMILY[arm] == S.LOGISTIC:
        key = lambda t: (decode(t["score"]), decode(t["setting"])["C"], t["draw"])
    else:
        key = lambda t: (decode(t["score"]), t["draw"])
    return min(trials, key=key)


# The side variant's C in a tuned run: the shared-split choice over the
# same eight filed C values, read from logreg-interaction's eight trials' side scores (each fitted on the 39 and scored
# by mean log-loss on the 9's rows at that trial's C), the lowest winning and an exact tie going to the smaller C; the
# variant's cell applies it and refits on all 48; chosen at seed 42 (the trials' seed) and reused at 1042 to 4042;
# under the fall-back, draw 1.
SIDE_ARM = "logreg-interaction"                 # the tuned arm whose trials carry the side score
SIDE_CONFIG = "logreg-interaction-shared"       # the matrix configuration that trains at the side choice
SIDE_CHOSEN_BY = "shared_split"


def choose_side(trials: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The side choice: the lowest side score; an exact tie to the smaller C, then the lower draw."""
    return min(trials, key=lambda t: (decode(t["detail"]["side_score"]), decode(t["setting"])["C"], t["draw"]))


def _side_entry(trials: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The side choice's record in the selection, from logreg-interaction's trials. Refused unless every trial holds a
    side score and all eight were scored on the same rows (one rows hash), so their scores are comparable."""
    missing = [t["draw"] for t in trials if "side_score" not in t.get("detail", {})]
    if missing:
        raise TuningRefused(f"{SIDE_ARM}'s trials at draws {missing} hold no side score (the shared split)")
    rows = {t["detail"].get("training_rows_sha256") for t in trials}
    if len(rows) != 1 or None in rows:
        raise TuningRefused(f"{SIDE_ARM}'s trials' side scores are not on one set of training rows (rows hashes "
                         f"{sorted(map(str, rows))}); the side choice compares scores on the same rows only")
    best = choose_side(trials)
    return {"config": SIDE_CONFIG, "chosen_by": SIDE_CHOSEN_BY, "draw": best["draw"], "setting": best["setting"],
            "side_score": best["detail"]["side_score"], "trial_json_sha256": best["_sha256"],
            "deployed_model_sha256": best["detail"]["deployed_model_sha256"],
            "training_rows_sha256": rows.pop(), "side_scores": [t["detail"]["side_score"] for t in trials]}


def select(root: str, member: str, out_path: str) -> Dict[str, Any]:
    """Read the member's 64 trial.json files (8 arms x 8 draws), refuse any gap or mismatch, choose per arm, and write
    the member's selection. Nothing but the trial files is read."""
    arms: Dict[str, Any] = {}
    heads, inputs = set(), set()
    for arm in S.ARMS:
        trials = []
        for draw in range(1, S.N_SETTINGS + 1):
            path = os.path.join(trial_dir(root, member, arm, draw), "trial.json")
            if not os.path.exists(path):
                raise TuningRefused(f"missing trial: {path}")
            rec = read_trial(path)
            if (rec["arm"], rec["member"], rec["draw"], rec["seed"]) != (arm, member, draw, S.TRIAL_SEED):
                raise TuningRefused(f"{path} names {(rec['arm'], rec['member'], rec['draw'], rec['seed'])}")
            if decode(rec["setting"]) != S.setting(arm, draw):
                raise TuningRefused(f"{path}'s setting is not the filed draw {draw}")
            heads.add(rec["head"])
            inputs.add((rec["input_sha256"]["profiles.json"], rec["input_sha256"]["src"]))
            rec["_sha256"] = _file_sha256(path)
            trials.append(rec)
        best = choose(arm, trials)
        arms[arm] = {"draw": best["draw"], "setting": best["setting"], "score": best["score"],
                     "trial_json_sha256": best["_sha256"],
                     "deployed_model_sha256": best["detail"]["deployed_model_sha256"],
                     "scores": [t["score"] for t in trials]}
        if arm == SIDE_ARM:   # the side variant's choice, beside the governing one
            arms[arm]["side"] = _side_entry(trials)
    if len(heads) != 1 or len(inputs) != 1:
        raise TuningRefused(f"the member's trials ran on {len(heads)} HEADs and {len(inputs)} input sets; one each")
    doc = {"schema": SELECTION_SCHEMA, "version": VERSION, "mode": "tuned", "member": member,
           "head": heads.pop(), "arms": arms}
    write_json(out_path, doc)
    return doc


def equal_at_zero(member: str, out_path: str) -> Dict[str, Any]:
    """The fall-back, for every arm at once: draw 1 (the default) everywhere, no trial read."""
    doc = {"schema": SELECTION_SCHEMA, "version": VERSION, "mode": "equal_at_zero", "member": member,
           "arms": {arm: {"draw": 1, "setting": encode(S.setting(arm, 1))} for arm in S.ARMS}}
    write_json(out_path, doc)
    return doc


def write_json(path: str, doc: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def read_selection(directory: str, member: str) -> Dict[str, Any]:
    """The member's selection, complete for all eight arms (never some arms only), or refused."""
    path = os.path.join(directory, f"{member}.json")
    if not os.path.exists(path):
        raise TuningRefused(f"no tuning selection for {member} in {directory}")
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != SELECTION_SCHEMA or doc.get("member") != member:
        raise TuningRefused(f"{path} is not {member}'s tuning selection")
    if set(doc.get("arms", {})) != set(S.ARMS) or doc.get("mode") not in ("tuned", "equal_at_zero"):
        raise TuningRefused(f"{path} does not hold every arm ({sorted(doc.get('arms', {}))}); never some arms only")
    for arm, entry in doc["arms"].items():
        if decode(entry["setting"]) != S.setting(arm, entry["draw"]):
            raise TuningRefused(f"{path}: {arm}'s setting is not its filed draw {entry['draw']}")
        if doc["mode"] == "equal_at_zero" and entry["draw"] != 1:
            raise TuningRefused(f"{path}: equal at zero is draw 1 for every arm")
        side = entry.get("side")   # the side choice, where recorded, is a filed draw too
        if side is not None and (arm != SIDE_ARM or decode(side["setting"]) != S.setting(SIDE_ARM, side["draw"])):
            raise TuningRefused(f"{path}: {arm}'s side choice is not {SIDE_ARM}'s filed draw {side.get('draw')}")
    return doc


# ---------------------------------------------------------------------------------------------------------------------
# A matrix cell
# ---------------------------------------------------------------------------------------------------------------------

def apply_for_cell(config: str, world: str, central_optimum_au_per_day: float) -> Optional[Dict[str, Any]]:
    """In a matrix cell's process, before anything is built: the member's selected setting for the configuration's
    arm, applied, and its record; None when no selection directory is set (equal at zero for every arm)
    or the configuration is a reference."""
    directory = os.environ.get(SELECTION_ENV)
    arm = setting_arm(config)
    if not directory or arm is None:
        return None
    from src.evaluation import estimand
    member = estimand.member_of(str(world), float(central_optimum_au_per_day))
    if member is None:
        raise TuningRefused(f"world {world}, C {central_optimum_au_per_day} is none of the six members")
    doc = read_selection(directory, member)
    entry = doc["arms"][arm]
    if config == SIDE_CONFIG:
        # the side variant at the side choice (tuned), or at draw 1 with every arm
        if doc["mode"] == "equal_at_zero":
            side = {"draw": 1, "setting": entry["setting"], "deployed_model_sha256": None,
                    "training_rows_sha256": None, "chosen_by": "the fall-back: draw 1"}
        elif "side" not in entry:
            raise TuningRefused(f"{member}'s tuned selection holds no side choice for {SIDE_CONFIG} ({SIDE_ARM}'s "
                             f"'side'); the variant does not train at the governing choice")
        else:
            side = entry["side"]
        apply(arm, decode(side["setting"]))
        return {"arm": arm, "config": config, "member": member, "mode": doc["mode"], "draw": side["draw"],
                "deployed_model_sha256": side.get("deployed_model_sha256"),
                "side": {"chosen_by": side.get("chosen_by", SIDE_CHOSEN_BY),
                         "training_rows_sha256": side.get("training_rows_sha256")}}
    apply(arm, decode(entry["setting"]))
    return {"arm": arm, "member": member, "mode": doc["mode"], "draw": entry["draw"],
            "deployed_model_sha256": entry.get("deployed_model_sha256")}


# The cell check is asserted for these arms.
CELL_CHECKED_ARMS: Tuple[str, ...] = ("logreg", "logreg-interaction", "two_tower", "sasrec", "transformer", "TFN",
                                      "xgb", "xgb-fixed")


def check_cell(record: Optional[Mapping[str, Any]], config: str, t: int, model_sha256: Optional[str]) -> None:
    """At training seed 42 in a tuned run, the cell's model must be the chosen trial's."""
    if record is None or record["mode"] != "tuned" or int(t) != S.TRIAL_SEED:
        return
    if config != ARM_CONFIG.get(record["arm"]):
        return   # a TFN-derived row: trained at TFN's setting, not TFN's own trial
    if record["arm"] in CELL_CHECKED_ARMS and model_sha256 != record["deployed_model_sha256"]:
        raise TuningRefused(f"{config} at t {t}: the cell's model {model_sha256} is not the chosen trial's "
                         f"{record['deployed_model_sha256']}")


def check_side_cell(record: Optional[Mapping[str, Any]], config: str, t: int, model_sha256: Optional[str],
                    rows: Callable[[], str]) -> None:
    """At training seed 42 in a tuned run, the side variant's cell
    must have trained on rows equal to those the trials' side scores were computed on (rows() hashes the variant's own
    training directory's rows; read only here), and its refit at the side choice must be that trial's refit on all 48
    (the build's own check, beside check_cell's). At 1042 to 4042 the choice is reused; under the fall-back, nothing
    to match."""
    if record is None or config != SIDE_CONFIG or record["mode"] != "tuned" or int(t) != S.TRIAL_SEED:
        return
    own = rows()
    if own != record["side"]["training_rows_sha256"]:
        raise TuningRefused(f"{config} at t {t}: its own training rows {own} are not the rows the trials' side scores "
                         f"were computed on, {record['side']['training_rows_sha256']}")
    if model_sha256 != record["deployed_model_sha256"]:
        raise TuningRefused(f"{config} at t {t}: the cell's model {model_sha256} is not the side choice's trial refit "
                         f"{record['deployed_model_sha256']}")
