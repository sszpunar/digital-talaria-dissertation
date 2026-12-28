"""
The two readers outside src/ and tests/ that took profile_type off
the runner_id ('21-F-PA-01' -> 'PA'). A live id ('r00042') carries no type.

preflight.check_cohort: its type-segment guard failed for every live runner. It
now guards what a lookup by runner_id relies on, that the id is unique.

notebooks/chapter4_analysis.ipynb, cell "fig15b": the per-type crosstab was NaN
on live ids. Its type now comes from the profiles. The cell's lines before the
plotting are executed here on stubs (load_profiles patched); the notebook itself
is never executed.

"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _preflight():
    spec = importlib.util.spec_from_file_location("preflight_under_test", ROOT / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # its dataclasses look their module up by name
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def _cohort_file(tmp_path, rows):
    f = tmp_path / "profiles.json"
    f.write_text(json.dumps(rows), encoding="utf-8")
    return str(f)


@pytest.fixture(scope="module")
def live_rows(test_cohort):
    return [{"runner_id": p.runner_id, "profile_type": p.profile_type} for p in test_cohort[:60]]


def test_preflight_passes_a_live_cohort(tmp_path, live_rows):
    r = _preflight().check_cohort(_cohort_file(tmp_path, live_rows))
    assert r.failures == [], r.failures


def test_preflight_no_longer_reads_a_type_off_the_id(tmp_path, live_rows):
    rows = live_rows + [{"runner_id": "21-F-PA-01", "profile_type": "HS"}]
    assert _preflight().check_cohort(_cohort_file(tmp_path, rows)).failures == []


def test_preflight_fails_a_duplicated_runner_id(tmp_path, live_rows):
    rows = live_rows + [dict(live_rows[3]), dict(live_rows[3]), dict(live_rows[7])]
    f = _preflight().check_cohort(_cohort_file(tmp_path, rows)).failures
    assert len(f) == 1 and f[0].startswith("2 runner_ids are not unique"), f
