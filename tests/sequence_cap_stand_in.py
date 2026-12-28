"""
Stand-ins for tests/test_sequence_cap.py: no simulation and no training. Each draws its output
from its own seeds only, so a cell's bytes cannot depend on when it was started.

rows_by_seed: a sweep cell's target (settings_sweep.FreshProcessCellRunner calls it in the cell's fresh process).
trial_child: a tuning trial's stand-in (tuning_harness.run_trials starts it in a spawned process in _trial_child's place).
"""
from __future__ import annotations


def _seed(*parts) -> list:
    import zlib
    return [int(p) if isinstance(p, int) else zlib.crc32(str(p).encode("utf-8")) for p in parts]


def rows_by_seed(settings, member, arm, payload):
    import time

    import numpy as np

    from src.simulation import adherence_model as am
    time.sleep(float(payload.get("hold_s", 0.0)))
    sp = payload["seed_pair"]
    rng = np.random.default_rng(_seed(int(sp[0]), int(sp[1]), arm, member))
    return [(f"r{i}", float(rng.random()) + float(am.SKIP_RATE), 40.0 + float(rng.random())) for i in range(4)]


def trial_child(job):
    import os
    import time

    import numpy as np
    t0 = time.time()
    time.sleep(float(job.get("hold_s", 0.0)))
    rng = np.random.default_rng(_seed(int(job["seed"]), int(job["draw"]), job["arm"], job["member"]))
    os.makedirs(job["out_dir"], exist_ok=True)
    with open(os.path.join(job["out_dir"], "out.bin"), "wb") as f:
        f.write(rng.bytes(512))
    with open(os.path.join(job["out_dir"], "times.txt"), "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()} {t0!r} {time.time()!r}\n")
