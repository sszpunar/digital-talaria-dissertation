"""
The frozen measurement's runner: the acceptance test on the frozen generator.

It reads the authorization record (a JSON object with acceptance.AUTHORIZATION_FIELDS) and calls
acceptance.run_single_remeasurement, the one route to the registered cohort, which refuses unless the record is in the
form, the code marker is present and true of the files on disk and is the one the record names, the process holds
no src module outside acceptance.FROZEN_MODULES and no learning library, and the cohort is the registered one. The
call runs in a temporary working directory, removed after; the run is refused if it leaves any file there or if the
data directory's listing (every file's path and sha256) moved. Then the runner checks the process's modules again,
builds the limb table (acceptance.limb_table, checked by acceptance.check_table) and writes the table to
--out, created exclusively, so an existing table is refused (the measurement is spent once).

The runner also writes the result to the fixed file FROZEN_ACCEPTANCE_RESULT, after the table: the verdict (PASS or
FAIL), C, both worlds' limb tables and the code marker's sha256 (frozen_acceptance_result). It is written to a
temporary name in the same directory and renamed when complete, and refused if it exists (spent once, checked before
anything is measured). `headline.py` reads it after the code marker to form the headline family.
check_frozen_acceptance_result refuses a record whose verdict is not the selection rule read on its own limb tables.

usage: python -X utf8 -B -m src.evaluation.acceptance_frozen --authorisation <record.json> --out <table.json>
       [--data-dir data]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from src.evaluation import acceptance as A

# The acceptance result, at a fixed path, read by headline.py after the code marker.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FROZEN_ACCEPTANCE_RESULT = os.path.join(ROOT, "data", "study_inputs", "acceptance_result.json")
FROZEN_ACCEPTANCE_RESULT_SCHEMA = "talaria-acceptance-result"
FROZEN_ACCEPTANCE_RESULT_VERSION = 1
FROZEN_ACCEPTANCE_RESULT_KEYS = frozenset({"schema", "schema_version", "verdict", "c", "carried", "code_marker_sha256",
                             "reading", "limb_tables"})


def data_listing(d: str) -> str:
    """sha256 over every file's relative path and content hash under d (empty if d does not exist)."""
    h = hashlib.sha256()
    for base, dirs, files in os.walk(d):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            with open(p, "rb") as fh:
                h.update(f"{os.path.relpath(p, d)}\0{hashlib.sha256(fh.read()).hexdigest()}\n".encode())
    return h.hexdigest()


def quarantined(fn: Callable[[], Any], data_dir: str) -> Any:
    """fn() in a temporary working directory, removed after; refused if it left any file there or if the data
    directory's listing moved."""
    before = data_listing(data_dir)
    work = tempfile.mkdtemp(prefix="frozen_measurement_")
    here = os.getcwd()
    os.chdir(work)
    try:
        out = fn()
        left = [os.path.join(b, f) for b, _, fs in os.walk(work) for f in fs]
    finally:
        os.chdir(here)
        shutil.rmtree(work, ignore_errors=True)
    if left:
        raise A.RemeasurementRefused(f"the measurement wrote files in its working directory: {left[:5]}")
    if data_listing(data_dir) != before:
        raise A.RemeasurementRefused(f"the data directory {data_dir} changed during the measurement")
    return out


def frozen_acceptance_result(table: Mapping[str, Any]) -> Dict[str, Any]:
    """The result record from the limb table: the verdict, C, both worlds' limb tables (each member's entry, in C
    order) and the code marker's sha256; checked by check_frozen_acceptance_result."""
    s = table["selection"]
    doc = {"schema": FROZEN_ACCEPTANCE_RESULT_SCHEMA, "schema_version": FROZEN_ACCEPTANCE_RESULT_VERSION,
           "verdict": s["verdict"], "c": s["c"], "carried": list(s["carried"]),
           "code_marker_sha256": table["code_marker_sha256"], "reading": A.REPORTED_NOT_GATING,
           "limb_tables": {w: [m for m in table["members"] if m["world"] == w] for w in A.WORLDS}}
    check_frozen_acceptance_result(doc)
    return doc


def check_frozen_acceptance_result(doc: Any) -> None:
    """Refuse a record not in frozen_acceptance_result's form, or whose verdict and C are not the selection rule (the smallest
    selectable C passing in full in both worlds, else FAIL with C carried at all three) read on its own limb tables."""
    if not isinstance(doc, Mapping) or set(doc) != FROZEN_ACCEPTANCE_RESULT_KEYS:
        raise A.RemeasurementRefused(f"the frozen acceptance result is not a record with exactly the keys {sorted(FROZEN_ACCEPTANCE_RESULT_KEYS)}")
    if doc["schema"] != FROZEN_ACCEPTANCE_RESULT_SCHEMA or doc["schema_version"] != FROZEN_ACCEPTANCE_RESULT_VERSION:
        raise A.RemeasurementRefused(f"the frozen acceptance result is not a {FROZEN_ACCEPTANCE_RESULT_SCHEMA!r} record, version "
                                     f"{FROZEN_ACCEPTANCE_RESULT_VERSION}")
    sha = doc["code_marker_sha256"]
    if not (isinstance(sha, str) and len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)):
        raise A.RemeasurementRefused("the frozen acceptance result names no code marker (a lower-case sha256)")
    tables = doc["limb_tables"]
    if not isinstance(tables, Mapping) or set(tables) != set(A.WORLDS):
        raise A.RemeasurementRefused(f"the frozen acceptance result's limb tables are not both worlds' {list(A.WORLDS)}")
    passes: Dict[tuple, bool] = {}
    for w in A.WORLDS:
        entries = tables[w]
        if not isinstance(entries, list) or len(entries) != len(A.SELECTABLE_C):
            raise A.RemeasurementRefused(f"the frozen acceptance result's {w} limb table is not one entry per C")
        for c, m in zip(A.SELECTABLE_C, entries):
            if not isinstance(m, Mapping) or (m.get("member"), m.get("c"), m.get("world")) != (f"C{int(c)}-{w}", c, w):
                raise A.RemeasurementRefused(f"the frozen acceptance result's {w} limb table is not C {list(A.SELECTABLE_C)} in "
                                             "order")
            if not isinstance(m.get("passes_in_full"), bool):
                raise A.RemeasurementRefused(f"the frozen acceptance result's C{int(c)}-{w} carries no passes_in_full verdict")
            try:
                A.check_table(m, f"frozen_acceptance_result[{w!r}][C{int(c)}]")
            except ValueError as exc:
                raise A.RemeasurementRefused(str(exc)) from None
            passes[(c, w)] = m["passes_in_full"]
    want = ("FAIL", None, list(A.SELECTABLE_C))
    for c in A.SELECTABLE_C:
        if all(passes[(c, w)] for w in A.WORLDS):
            want = ("PASS", c, [c])
            break
    if (doc["verdict"], doc["c"], list(doc["carried"]) if isinstance(doc["carried"], list) else None) != want:
        raise A.RemeasurementRefused(f"the frozen acceptance result's verdict {(doc['verdict'], doc['c'], doc['carried'])} is not "
                                     f"the selection rule on its own limb tables {want}")


def write_frozen_acceptance_result(doc: Mapping[str, Any], path: Optional[str] = None) -> str:
    """The checked record to `path` (FROZEN_ACCEPTANCE_RESULT by default): written to a temporary name in the same directory and
    renamed when complete; refused if the file exists. A failed write leaves neither file."""
    check_frozen_acceptance_result(doc)
    path = os.path.abspath(FROZEN_ACCEPTANCE_RESULT if path is None else path)
    if os.path.exists(path):
        raise A.RemeasurementRefused(f"{path} exists: the measurement is spent once")
    fd, tmp = tempfile.mkstemp(prefix=".acceptance_result_", suffix=".partial", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        if os.path.exists(path):
            raise A.RemeasurementRefused(f"{path} exists: the measurement is spent once")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    root = ROOT
    ap = argparse.ArgumentParser(description="the acceptance measurement on the frozen generator")
    ap.add_argument("--authorisation", dest="authorization", required=True, help="the authorization record, a JSON file")
    ap.add_argument("--out", required=True, help="the limb table, a JSON file that must not exist")
    ap.add_argument("--data-dir", default=os.path.join(root, "data"))
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    data = os.path.abspath(a.data_dir)
    try:
        if os.path.commonpath([out, data]) == data:
            raise A.RemeasurementRefused("the table may not be written under the data directory")
        if os.path.exists(out):
            raise A.RemeasurementRefused(f"{out} exists: the measurement is spent once")
        result_path = os.path.abspath(FROZEN_ACCEPTANCE_RESULT)          # the fixed file, read at call time
        if os.path.exists(result_path):
            raise A.RemeasurementRefused(f"{result_path} exists: the measurement is spent once")
        with open(a.authorization, encoding="utf-8") as fh:
            record = json.load(fh)
        result = quarantined(lambda: A.run_single_remeasurement(record), data)
        A.check_entry_modules()
        table = A.limb_table(result)
        A.check_table(table)
        doc = frozen_acceptance_result(json.loads(json.dumps(table)))   # checked before either file is written
    except A.RemeasurementRefused as exc:
        raise SystemExit(f"refused: {exc}") from None
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(table, fh, indent=1, sort_keys=True)
        fh.write("\n")
    try:
        write_frozen_acceptance_result(doc, result_path)
    except A.RemeasurementRefused as exc:
        raise SystemExit(f"refused: {exc}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
