"""Post hoc paired contrasts for the dissertation's exploratory analyses.

Reads the existing per-runner files in data/race_day only; retrains nothing and reruns no simulation.
For each generator configuration it draws the declared resampling stream, default_rng([9312, member index]),
and reports paired percentile intervals with the pair fixed (no re-selection):

  confirmatory cohort: type_blind-ll - type_blind; xgb - type_blind-ll; xgb - xgb-fixed; logreg - xgb
  study subsample:     oracle - type_blind; each adaptive arm - oracle; type_blind - ceiling-open;
                       type_blind-ll - type_blind; whether the open ceiling beat the floor in every resample

Usage, from the repository root:  python3 posthoc_paired_contrasts.py data/race_day OUT.json [MEMBER ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.evaluation import estimand as E
from src.evaluation import headroom as HR
from src.simulation import reference_rungs as RR

MEMBERS = ("C300-turnover", "C300-monotone", "C350-turnover", "C350-monotone", "C400-turnover", "C400-monotone")
CONF_ARMS = ("type_blind", "type_blind-ll", "xgb", "xgb-fixed", "logreg")
CONF_PAIRS = (("type_blind-ll", "type_blind"), ("xgb", "type_blind-ll"), ("xgb", "xgb-fixed"), ("logreg", "xgb"))
SUB_ARMS = ("oracle", "xgb", "TFN", "two_tower", "sasrec", "transformer", "type_blind-ll")
SUB_PAIRS = (("oracle", RR.FLOOR), ("xgb", "oracle"), ("TFN", "oracle"), ("two_tower", "oracle"),
             ("sasrec", "oracle"), ("transformer", "oracle"), (RR.FLOOR, RR.OPEN), ("type_blind-ll", RR.FLOOR))


def bootstrap(pace: np.ndarray, member: str, b_count: int = E.BOOTSTRAP_B) -> np.ndarray:
    """Every label's mean in each resample: five seed pairs and the runners drawn with replacement, paired."""
    n_seed, n = pace.shape[1], pace.shape[2]
    rng = np.random.default_rng([E.BOOTSTRAP_ROOT, E.member_index(member)])
    reps = np.empty((b_count, pace.shape[0]))
    for b in range(b_count):
        s = rng.integers(0, n_seed, size=n_seed)
        r = rng.integers(0, n, size=n)
        reps[b] = E.arm_means(pace, E.counts(s, n_seed), E.counts(r, n))
    return reps


def contrasts(pace: np.ndarray, labels, pairs, member: str) -> dict:
    idx = {label: i for i, label in enumerate(labels)}
    point = E.arm_means(pace, np.ones(pace.shape[1]), np.ones(pace.shape[2]))
    reps = bootstrap(pace, member)
    out = {}
    for a, c in pairs:
        d = reps[:, idx[a]] - reps[:, idx[c]]
        lo, hi = E.percentile_interval(d)
        out[f"{a} - {c}"] = {"point": float(point[idx[a]] - point[idx[c]]), "interval": [lo, hi]}
    return out, reps, idx


def main(race_day_dir: str, out_path: str, members) -> None:
    results = {"script": "posthoc_paired_contrasts.py", "note": "post hoc, exploratory; pair fixed, no re-selection",
               "B": E.BOOTSTRAP_B, "members": {}}
    for member in members:
        t0 = time.time()
        rec = E.load_member(race_day_dir, member=member, arms=CONF_ARMS)
        cp = E.pace_table(rec.confirmatory)
        conf, _, _ = contrasts(cp, rec.confirmatory.arms, CONF_PAIRS, member)
        hr = HR.load_headroom(race_day_dir, member=member, arms=SUB_ARMS)
        sub, reps, idx = contrasts(hr.pace, hr.labels, SUB_PAIRS, member)
        open_beats_floor = bool(np.all(reps[:, idx[RR.OPEN]] < reps[:, idx[RR.FLOOR]]))
        results["members"][member] = {"confirmatory": conf, "subsample": sub,
                                      "open_ceiling_faster_than_floor_in_every_resample": open_beats_floor,
                                      "n_confirmatory": rec.confirmatory.n_runners, "n_subsample": len(hr.runner_ids),
                                      "seconds": round(time.time() - t0, 1)}
        Path(out_path).write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(member, "done in", results["members"][member]["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or MEMBERS)
