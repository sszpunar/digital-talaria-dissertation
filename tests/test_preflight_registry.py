"""
Every profile-type table preflight.py registers can be read and covers every canonical profile type.

The two cohort checks read data/profiles/profiles.json and .csv, which this tree does not hold until the cohort is
generated. They are not run here; tests/test_runner_id_readers.py checks check_cohort.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _preflight():
    spec = importlib.util.spec_from_file_location("preflight_registry_under_test", ROOT / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # its dataclasses look their module up by name (test_runner_id_readers.py)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def test_every_registered_table_reads_and_covers_every_type():
    pf = _preflight()
    checks = pf.NAMED_CHECKS + pf.SWEEP_CHECKS
    failed = {r.label: r.failures for r in map(pf._run, checks) if r.failures}
    assert not failed, f"{len(failed)} of {len(checks)} registry checks fail: {failed}"


def test_the_cohort_checks_are_kept():
    pf = _preflight()
    assert [c.args for c in pf.COHORT_CHECKS] == [(pf.COHORT_JSON,), (pf.COHORT_CSV,)]
