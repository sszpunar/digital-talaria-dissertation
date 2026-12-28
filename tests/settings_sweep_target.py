"""
A sweep cell's target for tests/test_settings_sweep.py: no simulation. It reads, inside the fresh
process, the constants the draw installed, so the test can see that the settings reached the child.

With payload["pid_dir"], the child also writes one file there holding its process id, the SKIP_RATE
it reads, and the wall-clock times it held the cell from and to (after payload["hold_s"] seconds), so
tests/test_settings_sweep_parallel.py can see one fresh process per cell and the cells running together.
"""
from __future__ import annotations


def rows_from_settings(settings, member, arm, payload):
    from src.simulation import adherence_model as am
    from src.simulation import ground_truth_physiology as gt
    if payload.get("pid_dir"):                            # which process ran the cell, and when
        import os
        import time
        import uuid
        t0 = time.time()
        time.sleep(float(payload.get("hold_s", 0.0)))
        t1 = time.time()
        with open(os.path.join(payload["pid_dir"], f"cell_{uuid.uuid4().hex}.txt"), "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {am.SKIP_RATE!r} {t0!r} {t1!r}\n")
    if payload.get("raise") == "economy" and arm == payload.get("arm"):
        raise gt.EconomyFactorNotPositiveError("planted: a factor <= 0 (test only)")
    if payload.get("raise") == "other" and arm == payload.get("arm"):
        raise RuntimeError("planted: another error (test only)")
    if payload.get("echo_seed_pair"):                     # the cell's seed pair reached the child
        return [("seed_pair=" + ",".join(str(x) for x in payload["seed_pair"]), 1.0, 45.0)]
    perf = 1.0 - 10.0 * am.SKIP_RATE - (0.01 if arm == payload.get("faster") else 0.0)
    return [(f"r{i}", perf, 40.0 + i + 100.0 * am.RPE_DRIFT_REFERENCE_MIN["easy_run"] / 1000.0) for i in range(3)]
