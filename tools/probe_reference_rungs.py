"""
probe_reference_rungs.py
------------------------
The reference rungs' timing probe, under a quarantine on outcomes.

    <venv python> -X utf8 -B tools/probe_reference_rungs.py --out <probe_timing.json> [--runners 3] [--probe ab]
                                                              [--data-dir data]

Probe A: rung 2's whole search (2 sweeps) on the probe runners at K = 8, wall and CPU; and one type_blind block of 30
probe runners with its log store (rung 1's unit on the code it runs). Probe B: rung 3 on the same runners at one
realisation. Probe C (8 concurrent processes on a quiet machine, each one probe runner's rung-2 search) is this tool
run 8 times at once with `--runners 1 --first <index>`.

The quarantine, as enforced here:
- runners from the declared probe range only, 1,200,000 to 1,202,999: `check_probe_runners` refuses any other;
- stand-in replicate seeds only (900000 to 900018 by default): `check_stand_in_seeds` refuses any filed seed;
- every simulation output goes to a temporary directory created and deleted in the same process; the action audit is
  off;
- one kept file, written by `write_kept`, which refuses any top-level field but KEPT_TOP, any time that is not a float
  under a `probe_..._wall_s` or `probe_..._cpu_s` name, any count that is not an integer under a `probe_...` name, and
  any key or text holding an outcome word (OUTCOME_WORDS);
- `--data-dir`: that directory is hashed (every file's sha256) before and after; `machine["data_dir_unchanged"]`
  records whether the two listings are identical, and the tool exits non-zero if they are not.
Rung 2's start is each runner's picks under type_blind's start schedule: a stand-in for the member's searched
schedule, which does not exist before the study run. Probe B's base is rung 2's searched picks when Probe A runs in
the same process (`--probe ab`), else the same stand-in start picks. No race-day read is printed or kept.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_gen import log_provenance                               # noqa: E402
from src.data_gen import profile_generator as pg                      # noqa: E402
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE      # noqa: E402
from src.evaluation import estimand as E                              # noqa: E402
from src.simulation import reference_rungs as RR                      # noqa: E402
from src.simulation import runner_physiology as rp                    # noqa: E402
from src.simulation import type_blind as TB                           # noqa: E402
from src.simulation import type_blind_simulation as TBS               # noqa: E402
from src.simulation.harness_action_space import BEHAVIOR_PICK_SEED          # noqa: E402

PROBE_FIRST, PROBE_LAST = 1_200_000, 1_202_999
MEMBER = "C350-turnover"
REALISED = 900000
OPEN_STAND_IN = tuple(range(900001, 900009))
CLOSED_STAND_IN = tuple(range(900011, 900019))
WEEKS = 20
TB_BLOCK_RUNNERS = 30
KEPT_TOP = ("times_s", "counts", "machine", "code_sha256", "workdir_removed")
OUTCOME_WORDS = ("pace", "performance", "adherence", "objective", "value", "pick", "race_day", "score", "vdot")
_TIME_KEY = re.compile(r"probe_[a-z0-9_]+_(wall|cpu)_s")
_COUNT_KEY = re.compile(r"probe_[a-z0-9_]+")
CODE = ("src/simulation/reference_rungs.py", "src/simulation/reference_rungs_simulation.py",
        "src/simulation/oracle_simulation.py", "src/simulation/type_blind.py", "src/simulation/type_blind_simulation.py",
        "src/simulation/runner_physiology.py", "src/simulation/seeding.py", "tools/probe_reference_rungs.py")


def check_probe_runners(runner_ids: Sequence[str]) -> None:
    """Refuse any runner outside the declared probe range."""
    outside = [rid for rid in runner_ids
               if pg.runner_index(rid) is None or not PROBE_FIRST <= pg.runner_index(rid) <= PROBE_LAST]
    if outside:
        raise ValueError(f"refused: the probe reads the probe range {PROBE_FIRST} to {PROBE_LAST} only, not {outside}")


def filed_seeds() -> set:
    return ({s for pair in E.SEED_PAIRS for s in pair} | set(TBS.TUNING_SEEDS) | set(RR.OPEN_LOOP_SEEDS)
            | set(RR.CLOSED_LOOP_SEEDS) | {pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED, BEHAVIOR_PICK_SEED})


def check_stand_in_seeds(seeds: Sequence[int]) -> None:
    """Refuse any declared seed as a stand-in: the realized seeds, type_blind's tuning draws, the rungs' 16, the cohort streams', the behavior pick's."""
    clash = sorted(set(seeds) & filed_seeds())
    if clash:
        raise ValueError(f"refused: {clash} are filed seeds; the probe runs on stand-in seeds only")


def _clean(obj, where: str) -> None:
    text = json.dumps(obj).lower().replace("probe_", "")
    bad = [w for w in OUTCOME_WORDS if w in text]
    if bad:
        raise ValueError(f"refused: {where} would hold {bad}")


def check_kept(doc: Mapping[str, object]) -> None:
    """Refuse anything but times, counts, machine and process details and code hashes."""
    if not isinstance(doc, Mapping) or set(doc) - set(KEPT_TOP):
        raise ValueError(f"refused: the kept file holds {sorted(doc) if isinstance(doc, Mapping) else doc!r}, "
                         f"only {KEPT_TOP}")
    for key, v in dict(doc.get("times_s", {})).items():
        if not _TIME_KEY.fullmatch(str(key)) or not isinstance(v, float):
            raise ValueError(f"refused: times_s[{key!r}] = {v!r} is not a float under a probe_..._wall_s/_cpu_s name")
    for key, v in dict(doc.get("counts", {})).items():
        if not _COUNT_KEY.fullmatch(str(key)) or not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"refused: counts[{key!r}] = {v!r} is not an integer under a probe_... name")
    for key, v in dict(doc.get("machine", {})).items():
        if not isinstance(v, (str, int, float, bool, type(None))):
            raise ValueError(f"refused: machine[{key!r}] is not a plain detail")
    for key, v in dict(doc.get("code_sha256", {})).items():
        if not (isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)):
            raise ValueError(f"refused: code_sha256[{key!r}] is not a sha256")
    if "workdir_removed" in doc and not isinstance(doc["workdir_removed"], bool):
        raise ValueError("refused: workdir_removed is a bool")
    machine = {k: v for k, v in dict(doc.get("machine", {})).items() if k != "workdir"}   # a random temp name
    _clean({**{k: v for k, v in doc.items() if k != "machine"}, "machine": machine}, "the kept file")


def write_kept(path: str, doc: Mapping[str, object]) -> None:
    """Write the one kept file, after check_kept; nothing is written if it refuses."""
    check_kept(doc)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")


def probe_runners(n: int, first: int = PROBE_FIRST) -> list:
    out = [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
           for i in range(first, first + n)]
    check_probe_runners([p.runner_id for p in out])
    return out


def _clock() -> Tuple[float, float]:
    return time.perf_counter(), time.process_time()


def _since(t0: Tuple[float, float]) -> Tuple[float, float]:
    w, c = _clock()
    return round(w - t0[0], 3), round(c - t0[1], 3)


def probe_a(profiles: Sequence, draws: Sequence[int], realised: int):
    """Rung 2's whole search per runner (wall and CPU, runner-weeks), and one type_blind block of 30 probe runners,
    in the working directory (main's temporary one). Returns (times, counts, picks); the picks stay in memory (Probe
    B's base) and are never kept."""
    from src.simulation import reference_rungs_simulation as RS

    workdir = os.getcwd()
    T: Dict[str, float] = {}
    C: Dict[str, int] = {}
    picks: Dict[str, Tuple[str, ...]] = {}
    rw = alts = 0
    t_all = _clock()
    for k, p in enumerate(profiles):
        start = RR.start_picks(p, TB.Schedule.start())
        pools = [RR.pool_types(p, w) for w in range(1, WEEKS + 1)]
        obj = RS.OpenLoopObjective(p, MEMBER, draws, workdir=os.path.join(workdir, f"a{k}"))
        t0 = _clock()
        res = RR.search_open_loop(pools, start, obj)
        T[f"probe_a_runner{k}_wall_s"], T[f"probe_a_runner{k}_cpu_s"] = _since(t0)
        C[f"probe_a_runner{k}_runner_weeks"] = obj.runner_weeks
        C[f"probe_a_runner{k}_alternatives_listed"] = sum(len(s.alternatives) for s in res.steps)
        rw += obj.runner_weeks
        alts += C[f"probe_a_runner{k}_alternatives_listed"]
        picks[p.runner_id] = res.picks
        del res, obj
    T["probe_a_wall_s"], T["probe_a_cpu_s"] = _since(t_all)
    C["probe_a_runners"], C["probe_a_runner_weeks"], C["probe_a_alternatives_listed"] = len(profiles), rw, alts
    tb = probe_runners(TB_BLOCK_RUNNERS)
    world, c = E.member_world_and_c(MEMBER)
    sim = TBS.TypeBlindSimulation(TBS.ScheduleRecord.start(MEMBER), world, c,
                                  log_dir=os.path.join(workdir, "tb", "logs"),
                                  eval_dir=os.path.join(workdir, "tb", "evaluation"))
    sim._simulation = list(tb)
    t0 = _clock()
    sim.play(realised, quiet=True)
    T["probe_tb_block_n30_wall_s"], T["probe_tb_block_n30_cpu_s"] = _since(t0)
    C["probe_tb_block_n30_runner_weeks"] = len(tb) * WEEKS
    return T, C, picks


def probe_b(profiles: Sequence, schedule: RR.RungSchedule, draws: Sequence[int], realised: int):
    """Rung 3 on the runners at one realisation, in the working directory (wall and CPU, rollouts and runner-weeks).
    Returns (times, counts)."""
    from src.simulation import reference_rungs_simulation as RS
    from src.simulation.seeding import replicate_seed

    workdir = os.getcwd()
    world, c = E.member_world_and_c(MEMBER)
    sim = RS.ClosedLoopSimulation(schedule, draws, world, c, log_dir=os.path.join(workdir, "b", "logs"),
                                  eval_dir=os.path.join(workdir, "b", "evaluation"))
    RS.begin(sim, profiles)
    t0 = _clock()
    with replicate_seed(realised), sim.store.buffered():
        for week in range(1, WEEKS + 1):
            sim._run_week(list(profiles), week, MARATHON_PHASE_SCHEDULE[week])
    T = dict(zip(("probe_b_wall_s", "probe_b_cpu_s"), _since(t0)))
    C = {"probe_b_runners": len(profiles), "probe_b_rollouts": sim.rollouts,
         "probe_b_rollout_runner_weeks": sim.rollout_runner_weeks,
         "probe_b_realised_runner_weeks": len(profiles) * WEEKS}
    sim.decisions.clear()
    return T, C


def _hash_dir(directory: str) -> str:
    rows: List[str] = []
    for d, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(d, name)
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            rows.append(f"{h.hexdigest()}  {os.path.relpath(path, directory).replace(os.sep, '/')}")
    return hashlib.sha256("\n".join(sorted(rows, key=lambda r: r[66:])).encode()).hexdigest()


def _code_hashes() -> Dict[str, str]:
    from src.simulation import reference_rungs_simulation as RS

    out = {s: hashlib.sha256(open(os.path.join(ROOT, s), "rb").read()).hexdigest() for s in CODE}
    out["closure_of_reference_rungs_simulation"] = log_provenance.generator_sha256(RS.__file__)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runners", type=int, default=3)
    ap.add_argument("--first", type=int, default=PROBE_FIRST)
    ap.add_argument("--probe", choices=("a", "b", "ab"), default="ab")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    out = os.path.abspath(args.out)
    check_stand_in_seeds(OPEN_STAND_IN + CLOSED_STAND_IN + (REALISED,))
    data_dir = os.path.abspath(args.data_dir) if args.data_dir else None
    before = _hash_dir(data_dir) if data_dir else None
    saved_audit = os.environ.pop("TALARIA_ACTION_AUDIT", None)
    cwd = os.getcwd()
    work = tempfile.mkdtemp(prefix="probe_reference_rungs_")
    times: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    try:
        os.chdir(work)                   # any relative write lands in the temporary directory
        profiles = probe_runners(args.runners, args.first)
        picks = {p.runner_id: RR.start_picks(p, TB.Schedule.start()) for p in profiles}
        if "a" in args.probe:
            t, c, picks = probe_a(profiles, OPEN_STAND_IN, REALISED)
            times.update(t)
            counts.update(c)
        if "b" in args.probe:
            t, c = probe_b(profiles, RR.RungSchedule.of(MEMBER, picks), CLOSED_STAND_IN, REALISED)
            times.update(t)
            counts.update(c)
        picks = {}
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
        if saved_audit is not None:
            os.environ["TALARIA_ACTION_AUDIT"] = saved_audit
    unchanged = None if data_dir is None else (_hash_dir(data_dir) == before)
    doc = {
        "times_s": times, "counts": counts, "workdir_removed": not os.path.exists(work),
        "code_sha256": _code_hashes(),
        "machine": {"python": sys.version.split()[0], "platform": platform.platform(),
                    "processor": platform.processor(), "cpu_count": os.cpu_count(), "pid": os.getpid(),
                    "workdir": work, "utc_end": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "member": MEMBER,
                    "first_index": args.first, "runners": args.runners, "k": len(OPEN_STAND_IN),
                    "data_dir_unchanged": unchanged},
    }
    write_kept(out, doc)
    print(f"kept {out}; wall {', '.join(f'{k} {v}' for k, v in sorted(times.items()) if k.endswith('_wall_s'))}")
    return 0 if unchanged in (None, True) else 1


if __name__ == "__main__":
    sys.exit(main())
