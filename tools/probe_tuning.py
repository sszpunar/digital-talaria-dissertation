"""
probe_tuning.py
------------
The tuning harness's timing probe, under a quarantine, as tools/probe_reference_rungs.py keeps it.

    <venv python> -X utf8 -B tools/probe_tuning.py --out <probe_timing.json> --section <name>
                                                [--arms ...] [--draw 1] [--workers 1] [--data-dir data]

One trial per arm (tuning_harness.run_trials, each in its own spawn process) on a probe cohort: the 3,000 runners at the
declared probe range's indices 1,200,000 to 1,202,999,
generated into a temporary directory, never the study cohort; at a stand-in training seed (STAND_IN_SEED), refused if
it is any declared seed; member C350-turnover.

The quarantine, as enforced here:
- the probe cohort only: every runner is checked to lie in the probe range;
- a stand-in seed only (check_stand_in_seeds, also refusing the tuning harness's own trial seed, 42);
- every trial's working directory, its trial.json (which holds a held-out loss) and its model are in a temporary
  directory created and deleted in this process; nothing from a trial but its wall and CPU seconds is read;
- one kept file, written by tools/probe_reference_rungs.write_kept (times, integer counts, machine details and code
  hashes only; any outcome word refused);
- `--data-dir` is hashed before and after; the tool exits non-zero if the listings differ.

`--stub-constant-columns` (the kept file records it): in each trial's own process, before anything else,
the fail-closed near-zero-variance check (`near_zero_variance.assert_rule_does_not_fire`) is replaced by one that records nothing and
raises nothing. On the probe cohort's 48 training runners the check refuses five arms (xgb's and logreg's column 20,
two_tower's column 8), so without it those arms' trials
cannot be timed. The check's own cost is not timed; nothing else changes. Not for any study run. The trials are then
run by this tool's own spawn loop (the same as tuning_harness.run_trials, with _probe_child as the target).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.tuning import tuning_harness as H                               # noqa: E402
from src.tuning import tuning_spec as S                                  # noqa: E402
from tools import probe_reference_rungs as PR                         # noqa: E402

MEMBER = "C350-turnover"
STAND_IN_SEED = 900200
COHORT = 3000
CODE = ("src/tuning/tuning_harness.py", "src/tuning/tuning_spec.py", "src/simulation/replicate_matrix.py",
        "tools/probe_tuning.py")


def check_stand_in_seed(seed: int) -> None:
    PR.check_stand_in_seeds([seed])
    if seed == S.TRIAL_SEED:
        raise ValueError(f"refused: {seed} is the declared trial seed")


def write_probe_cohort(directory: str) -> None:
    from src.data_gen import profile_generator as pg
    profiles = PR.probe_runners(COHORT)            # checks every runner is in the probe range
    pg.save_profiles(profiles, os.path.join(directory, "profiles.json"), os.path.join(directory, "profiles.csv"))


def _probe_child(job: Dict, stub_constant_columns: bool) -> None:
    """A trial's process: the near-zero-variance check stubbed first when asked (see the module's docstring), then the harness's
    own trial (tuning_harness._trial_child, which runs the declared start-up first for a TensorFlow arm)."""
    if stub_constant_columns:
        from src.data_gen import near_zero_variance as nzv
        nzv.assert_rule_does_not_fire = lambda X, groups, arm: None
    H._trial_child(job)


def _run(jobs: List[Dict], workers: int, stub_constant_columns: bool) -> List[int]:
    import multiprocessing
    if not stub_constant_columns:
        return H.run_trials(jobs, workers)
    ctx = multiprocessing.get_context("spawn")
    pending, running, codes = list(enumerate(jobs)), [], {}
    while pending or running:
        while pending and len(running) < max(1, int(workers)):
            i, job = pending.pop(0)
            p = ctx.Process(target=_probe_child, args=(dict(job), True))
            p.start()
            running.append((i, p))
        for i, p in list(running):
            p.join(timeout=0.5)
            if p.exitcode is not None:
                codes[i] = p.exitcode
                running.remove((i, p))
    return [codes[i] for i in range(len(jobs))]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--section", required=True)
    ap.add_argument("--arms", nargs="+", default=list(S.ARMS), choices=list(S.ARMS))
    ap.add_argument("--draw", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--stub-constant-columns", action="store_true")
    args = ap.parse_args(argv)
    if args.workers > 3:
        ap.error("at most 3 worker processes")
    check_stand_in_seed(STAND_IN_SEED)
    data_before = PR._hash_dir(args.data_dir)
    work = tempfile.mkdtemp(prefix="tuning_probe_")
    times: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    failures: Dict[str, str] = {}
    try:
        cohort = os.path.join(work, "cohort")
        os.makedirs(cohort)
        write_probe_cohort(cohort)
        jobs = [H.trial_job(arm, MEMBER, args.draw, os.path.join(work, "trials"), cohort, os.path.join(work, "w"),
                            seed=STAND_IN_SEED, repo=ROOT) for arm in args.arms]
        w0, c0 = time.perf_counter(), time.process_time()
        codes = _run(jobs, args.workers, args.stub_constant_columns)
        times[f"probe_{args.section}_all_wall_s"] = round(time.perf_counter() - w0, 3)
        for arm, job, code in zip(args.arms, jobs, codes):
            key = arm.replace("-", "_").lower()
            path = os.path.join(job["out_dir"], "trial.json")
            counts[f"probe_{args.section}_{key}_exit"] = int(code)
            err = os.path.join(job["out_dir"], "trial_error.json")
            if code == 0 and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    t = json.load(f)["times_s"]           # the times only
                times[f"probe_{args.section}_{key}_wall_s"] = float(t["wall"])
                times[f"probe_{args.section}_{key}_cpu_s"] = float(t["cpu"])
            elif os.path.exists(err):
                with open(err, encoding="utf-8") as f:
                    e = json.load(f)                      # the times, and where it stopped (printed, not kept)
                times[f"probe_{args.section}_{key}_failed_wall_s"] = float(e["times_s"]["wall"])
                failures[arm] = f"{e['error_type']}: {e['error'][:300]}"
        counts[f"probe_{args.section}_trials"] = len(jobs)
        counts[f"probe_{args.section}_cohort_runners"] = COHORT
        counts[f"probe_{args.section}_workers"] = int(args.workers)
        counts[f"probe_{args.section}_draw"] = int(args.draw)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    removed = not os.path.exists(work)
    data_after = PR._hash_dir(args.data_dir)
    doc = {"times_s": {}, "counts": {}, "machine": {}, "code_sha256": {}, "workdir_removed": True}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            doc = json.load(f)
    doc["times_s"].update(times)
    doc["counts"].update(counts)
    doc["machine"].update({f"{args.section}_pid": os.getpid(), f"{args.section}_python": sys.version.split()[0],
                           f"{args.section}_platform": platform.platform(),
                           f"{args.section}_cpus": os.cpu_count(),
                           f"{args.section}_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                           f"{args.section}_data_dir_unchanged": data_before == data_after,
                           f"{args.section}_member": MEMBER, f"{args.section}_stand_in_seed": STAND_IN_SEED,
                           f"{args.section}_constant_columns_stubbed": bool(args.stub_constant_columns)})
    doc["code_sha256"].update({f"{args.section}:{p}": H._file_sha256(os.path.join(ROOT, p)) for p in CODE})
    doc["workdir_removed"] = bool(doc.get("workdir_removed", True) and removed)
    PR.write_kept(args.out, doc)
    print(json.dumps({"section": args.section, "codes": counts, "times": times, "failures": failures,
                      "data_dir_unchanged": data_before == data_after, "workdir_removed": removed}, indent=1))
    return 0 if data_before == data_after and removed and all(v == 0 for k, v in counts.items()
                                                              if k.endswith("_exit")) else 1


if __name__ == "__main__":
    sys.exit(main())
