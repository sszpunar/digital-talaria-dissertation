"""
history_invariance_check.py
---------------------
A property check of history invariance for `xgb` and `two_tower`, on trained arms. Does a runner's
history move the arm's pick? Fixed means baseline-personalized, a selection that reads no history; the
criterion is the one used for `logreg` ("leaves the argmax runner-invariant"), and the method is: the same trained
model, the same runner and pool, histories equal but for the log, count the picks that move. `logreg` is run as the
control.

    <venv python> -X utf8 -B tools/history_invariance_check.py --member C300-turnover --arm xgb --out <result.json>

One arm and one member per process (a TensorFlow arm gets the declared start-up first, as the tuning trials do). In a new
temporary working directory: the probe cohort (the declared probe range's 3,000 runners, indices 1,200,000 to
1,202,999, built and range-checked by `tools/probe_reference_rungs.probe_runners`, as `tools/probe_tuning.py` builds it;
never the study or confirmatory cohort) is written as the run's profiles; the arm is built and
trained by the replicate matrix's own code (`replicate_matrix._Arm._train`) at the member's world and C, training
seed 42, as the tuning trials train it (`src/tuning/tuning_harness.py`, `_trial_body`). Nothing is simulated through the 20
weeks and no outcome is read. (The practice cohort, 300 runners, is refused by the study loader,
which requires 3,000 profiles.)

`--stub-constant-columns`, as `tools/probe_tuning.py` has it: the fail-closed near-zero-variance check
(`near_zero_variance.assert_rule_does_not_fire`) is replaced in this process by one that records nothing and raises
nothing, because on the probe cohort's 48 training runners it refuses xgb, logreg and two_tower.
It changes no fitted value: the check only raises. Not for any study run; the kept file records whether it was used.

The check, on the arm's training runners (their own training logs, which the arm's training-log generator wrote at
this member, under the behavior pick): for each runner and each pool week 2 to 20, the pool is the week's
catalogue with rest withheld, as `_run_week` builds it; the base history is the runner's logged entries before the
pool week, in the plan-makers' view (`parity_features.observed`). Three alternative histories:
none; another training runner's (the runner seven places on in split order, the same weeks); the first half of the
base history. A selection "moves" if any alternative changes the pick. Kept: the counts, the model's sha256 and the
inputs' hashes. No pick, score, state or outcome value is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ARMS = ("xgb", "two_tower", "logreg")
TRAINING_SEED = 42
OTHER_OFFSET = 7


def _key(c: dict) -> tuple:
    """A candidate's identity, as the check keys it."""
    return (c["prescribed_activity_type"], c.get("plan_id"), c.get("prescribed_rpe_target"),
            c.get("prescribed_distance_mi"), c.get("day_number"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def selector(arm: str, arm_obj):
    """The arm's own selection call, as its _run_week makes it."""
    if arm == "two_tower":
        return arm_obj.sim._select_plan
    return arm_obj.sim.recommender.select_plan


def history_before(entries: Sequence, week: int) -> list:
    """The plan-makers' view of a runner's entries dated before the pool week, in day order."""
    from src.data_gen import parity_features as pf
    view = pf.observed(sorted(entries, key=lambda e: (e.week_number, e.day_number)))
    return [e for e in view if e.week_number < week]


def check(arm: str, arm_obj, training: Sequence, logs: Dict[str, list]) -> Dict[str, int]:
    """Count the selections each alternative history moves (see the module docstring)."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    select = selector(arm, arm_obj)
    out = {"selections": 0, "moved_any": 0, "moved_by_none": 0, "moved_by_other_runner": 0,
           "moved_by_first_half": 0, "pools_of_one": 0}
    runners = list(training)
    for i, p in enumerate(runners):
        other = runners[(i + OTHER_OFFSET) % len(runners)]
        for week in range(2, 21):
            candidates = build_plan_catalog(week, MARATHON_PHASE_SCHEDULE[week], p)
            active = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
            pool = active if active else candidates
            if len(pool) < 2:
                out["pools_of_one"] += 1
            hist = history_before(logs[p.runner_id], week)
            base = _key(select(p, pool, hist))
            alts = {"moved_by_none": [],
                    "moved_by_other_runner": history_before(logs[other.runner_id], week),
                    "moved_by_first_half": hist[: len(hist) // 2]}
            moved = False
            for name, h in alts.items():
                if _key(select(p, pool, h)) != base:
                    out[name] += 1
                    moved = True
            out["selections"] += 1
            out["moved_any"] += int(moved)
    return out


def run(member: str, arm: str, stub_constant_columns: bool = False) -> dict:
    if arm == "two_tower":
        from src.models import keras_startup
        keras_startup.require()   # first, before TensorFlow loads, as the tuning trials do
    from src.data_gen import profile_generator as pg
    from src.data_gen.log_store import LogStore
    from src.evaluation import estimand
    from src.simulation import replicate_matrix as RM
    from tools import probe_reference_rungs as PR
    if stub_constant_columns:
        from src.data_gen import near_zero_variance as nzv
        nzv.assert_rule_does_not_fire = lambda X, groups, arm: None

    world, c = estimand.member_world_and_c(member)
    work = tempfile.mkdtemp(prefix="history_invariance_")
    cwd = os.getcwd()
    t0 = time.perf_counter()
    try:
        os.chdir(work)
        os.makedirs(os.path.join("data", "profiles"))
        profiles = PR.probe_runners(3000)            # checks every runner is in the probe range
        pg.save_profiles(profiles, os.path.join("data", "profiles", "profiles.json"),
                         os.path.join("data", "profiles", "profiles.csv"))
        profiles_sha = _sha(open(os.path.join("data", "profiles", "profiles.json"), "rb").read())
        arm_obj = RM._Arm(arm, TRAINING_SEED, world=world, central_optimum_au_per_day=c)
        arm_obj._train()
        t_train = time.perf_counter() - t0
        from src.simulation.training_split import build_training_split
        training, _ = build_training_split(profiles)
        logs = LogStore(log_dir=arm_obj.training_dir).load_all_runners()
        missing = [p.runner_id for p in training if p.runner_id not in logs]
        if missing:
            raise ValueError(f"no training log for {len(missing)} training runners")
        logs_sha = _sha(json.dumps({rid: [repr(sorted(vars(e).items())) for e in logs[rid]]
                                    for rid in sorted(logs)}, sort_keys=True).encode())
        model_sha = getattr(arm_obj, "model_sha256", None)
        if model_sha is None and arm == "logreg":
            import pickle
            model_sha = _sha(pickle.dumps(arm_obj.sim.recommender.pipeline))
        counts = check(arm, arm_obj, training, logs)
        t_check = time.perf_counter() - t0 - t_train
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    print(f"{member} {arm}: trained in {t_train:.1f} s, checked in {t_check:.1f} s", flush=True)
    return {"member": member, "arm": arm, "training_seed": TRAINING_SEED, "cohort": "probe 1,200,000 to 1,202,999", "stub_constant_columns": bool(stub_constant_columns),
            "training_runners": len(training), "profiles_sha256": profiles_sha, "training_logs_sha256": logs_sha,
            "model_sha256": model_sha, "counts": counts}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stub-constant-columns", action="store_true")
    args = ap.parse_args(argv)
    out = run(args.member, args.arm, args.stub_constant_columns)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
