"""
preflight.py
------------
Digital Talaria – Profile-Type Coverage Guard

Run from the repository root before any simulation:

    python preflight.py

Several models encode profile type through a vocabulary lookup whose
_encode(value, vocab) returns 0 for an unknown value instead of raising,
and several data-generation and simulation tables fall back to a default
for an unknown key. A profile type missing from any one of those tables
does not error: those runners silently take another type's encoding or
parameters and the simulation completes with quietly wrong results.

This script defines the canonical profile-type list once and asserts that
every hardcoded profile-type table in the codebase contains all of it.
Module-level tables are read from the imported module, so the check sees
their runtime values. Tables that cannot be imported (function-local
literals, inline loop lists, test modules, notebook cells) are read
statically from source with ast and never executed. A table that cannot
be located counts as a failure, so a moved table is never silently skipped.

Exit status:
    0  every table covers every canonical type
    1  at least one table is missing a type or could not be read
"""

from __future__ import annotations

import ast
import csv
import functools
import importlib
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Canonical profile types -- the single source of truth for this guard.
# Add a new type here first; preflight then fails until every table has it.
# ---------------------------------------------------------------------------

CANONICAL_PROFILE_TYPES: Tuple[str, ...] = ("PA", "UW", "OW", "HS", "SD", "NM")

COHORT_JSON = "data/profiles/profiles.json"
COHORT_CSV  = "data/profiles/profiles.csv"


# ---------------------------------------------------------------------------
# Table extraction helpers
# ---------------------------------------------------------------------------

def _members(table: Any) -> List[str]:
    """Profile types a table covers: dict keys, or list/tuple/set elements."""
    if isinstance(table, dict):
        return list(table.keys())
    if isinstance(table, (list, tuple, set, frozenset)):
        return list(table)
    raise TypeError(f"expected dict/list/tuple/set, got {type(table).__name__}")


def _dense_codes(table: Dict[str, int]) -> List[str]:
    """An ordinal vocabulary dict must map types to distinct codes 0..n-1."""
    if sorted(table.values()) != list(range(len(table))):
        return [f"encoded values are not distinct 0..{len(table) - 1}: {table}"]
    return []


def _import_attr(module: str, attr: str) -> Callable[[], Any]:
    def load() -> Any:
        obj: Any = importlib.import_module(module)
        for part in attr.split("."):
            obj = getattr(obj, part)
        return obj
    return load


@functools.lru_cache(maxsize=None)
def _parse(rel_path: str) -> Tuple[ast.Module, ...]:
    """Parse a .py file, or each code cell of a .ipynb, into AST modules."""
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
        text = f.read()
    if not rel_path.endswith(".ipynb"):
        return (ast.parse(text, filename=rel_path),)
    trees = []
    for cell in json.loads(text)["cells"]:
        if cell["cell_type"] != "code":
            continue
        # Blank out IPython magics and shell escapes so the cell parses
        lines = "".join(cell["source"]).splitlines()
        src = "\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in lines)
        trees.append(ast.parse(src, filename=rel_path))
    return tuple(trees)


def _scoped(node: ast.AST, scope: str = "") -> Iterator[Tuple[str, ast.AST]]:
    """Yield (enclosing def/class qualname, node) for every node under `node`."""
    for child in ast.iter_child_nodes(node):
        yield scope, child
        inner = scope
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inner = f"{scope}.{child.name}" if scope else child.name
        yield from _scoped(child, inner)


def _source_literal(
    rel_path: str,
    scope:    str,
    name:     Optional[str] = None,
    loop_var: Optional[str] = None,
) -> Callable[[], Any]:
    """
    Read a literal table from source without executing it: the value assigned
    to `name`, or the literal iterated by `for <loop_var> in [...]`, inside
    `scope` ("" = module level). Exactly one match is required.
    """
    def load() -> Any:
        hits: List[ast.expr] = []
        for tree in _parse(rel_path):
            for s, node in _scoped(tree):
                if s != scope:
                    continue
                if name and isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if node.value is not None and any(
                        isinstance(t, ast.Name) and t.id == name for t in targets
                    ):
                        hits.append(node.value)
                elif loop_var and isinstance(node, ast.For):
                    if (isinstance(node.target, ast.Name) and node.target.id == loop_var
                            and isinstance(node.iter, (ast.List, ast.Tuple, ast.Set))):
                        hits.append(node.iter)
        if len(hits) != 1:
            what = f"assignment to '{name}'" if name else f"'for {loop_var} in <literal>' loop"
            raise LookupError(
                f"expected exactly 1 {what} in {scope or '<module>'}, found {len(hits)}"
                f" -- table moved or duplicated; update preflight.py"
            )
        return ast.literal_eval(hits[0])
    return load


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class Table:
    file:  str
    label: str
    load:  Callable[[], Any]
    keys:  Callable[[Any], List[str]] = _members
    extra: Optional[Callable[[Any], List[str]]] = None   # integrity errors


def runtime(file: str, attr: str, label: Optional[str] = None, **kw: Any) -> Table:
    module = file[:-3].replace("/", ".")
    return Table(file, label or attr, _import_attr(module, attr), **kw)


def static(file: str, scope: str, name: Optional[str] = None,
           loop_var: Optional[str] = None, **kw: Any) -> Table:
    if name:
        label = f"{scope}.{name}" if scope else name
    else:
        label = f"{scope}: for {loop_var} in [...]"
    return Table(file, label, _source_literal(file, scope, name, loop_var), **kw)


@dataclass
class Result:
    label:    str
    summary:  str = ""
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_table(t: Table) -> Result:
    r = Result(f"{t.file} :: {t.label}")
    try:
        value   = t.load()
        covered = t.keys(value)
    except Exception as e:  # noqa: BLE001 -- any read failure is a guard failure
        r.failures.append(f"could not read table: {type(e).__name__}: {e}")
        return r

    n       = len(CANONICAL_PROFILE_TYPES)
    missing = [pt for pt in CANONICAL_PROFILE_TYPES if pt not in covered]
    dups    = sorted(k for k, c in Counter(covered).items() if c > 1)
    extras  = sorted(set(covered) - set(CANONICAL_PROFILE_TYPES))
    if missing:
        r.failures.append(f"missing types: {', '.join(missing)}")
    if dups:
        r.failures.append(f"duplicate entries: {', '.join(dups)}")
    if t.extra:
        r.failures.extend(t.extra(value))
    if extras:
        r.warnings.append(f"types not in canonical list: {', '.join(extras)}")
    r.summary = f"{n - len(missing)}/{n} types"
    return r


def check_cohort(rel_path: str) -> Result:
    """Cohort profile types must be a subset of the canonical list."""
    r = Result(f"{rel_path} :: profile_type (generated cohort)")
    try:
        with open(os.path.join(ROOT, rel_path), encoding="utf-8", newline="") as f:
            runners = json.load(f) if rel_path.endswith(".json") else list(csv.DictReader(f))
    except Exception as e:  # noqa: BLE001
        r.failures.append(f"could not read cohort: {type(e).__name__}: {e}")
        return r

    counts  = Counter(row["profile_type"] for row in runners)
    unknown = {pt: c for pt, c in counts.items() if pt not in CANONICAL_PROFILE_TYPES}
    if unknown:
        r.failures.append(
            "types not in canonical list: "
            + ", ".join(f"{pt} ({c} runners)" for pt, c in sorted(unknown.items()))
        )

    # The type lookups rely on runner_id being a unique key into the profiles: a duplicate
    # makes {p.runner_id: p} keep one of the two silently.
    duplicated = sorted(rid for rid, n in Counter(row["runner_id"] for row in runners).items() if n > 1)
    if duplicated:
        r.failures.append(
            f"{len(duplicated)} runner_ids are not unique, so a lookup by runner_id is ambiguous, "
            f"e.g. {', '.join(duplicated[:3])}"
        )

    absent = [pt for pt in CANONICAL_PROFILE_TYPES if pt not in counts]
    if absent:
        r.warnings.append(f"canonical types with no runners in cohort: {', '.join(absent)}")

    per_type = " ".join(f"{pt}={counts[pt]}" for pt in CANONICAL_PROFILE_TYPES if pt in counts)
    r.summary = f"{len(runners)} runners, {len(counts)} types, all canonical ({per_type})"
    return r


# ---------------------------------------------------------------------------
# Registry -- a Table is checked by check_table(); a callable runs as-is
# ---------------------------------------------------------------------------

Check = Union[Table, Callable[[], Result]]

PG = "src/data_gen/profile_generator.py"
CE = "src/evaluation/comparison_evaluator.py"

# Named tables
NAMED_CHECKS: List[Check] = [
    runtime("src/models/xgb/xgb_recommender.py",            "PROFILE_TYPE_VOCAB"),
    runtime("src/models/transformer/sequence_encoder.py",   "PROFILE_TYPE_VOCAB"),
    runtime("src/models/logreg/logreg_recommender.py",      "PROFILE_TYPE_VOCAB"),
    runtime("src/models/tfn/graph_encoder.py",              "PROFILE_TYPE_VOCAB",
            extra=_dense_codes),
    runtime("src/models/tfn/input_validator.py",            "VALID_PROFILE_TYPES"),
    runtime("src/evaluation/repeated_measures_analysis.py", "PROFILE_TYPES"),
    runtime("src/data_gen/wearable_data.py",                "WearableSimulator._PROFILE_PARAMS"),
    runtime(PG, "_TERRAIN_OPTIONS"),
    runtime(PG, "_DEVICE_OPTIONS"),
]

# Tables found by a codebase sweep for literal collections of profile types
SWEEP_CHECKS: List[Check] = [
    runtime(PG, "_WEARABLE_OPTIONS"),
    runtime(PG, "PROFILE_TYPES"),                               # drives build_profiles()
    static("src/data_gen/profile_loader.py", "get_profiles_by_type", name="valid"),
    static(CE, "ComparisonEvaluator.run",             loop_var="pt"),
    static(CE, "ComparisonEvaluator._export_by_type", loop_var="pt"),
    static(CE, "ComparisonEvaluator._write_report",   loop_var="pt"),
    runtime(CE, "_PROFILE_TYPES"),                              # the evaluator's buckets
    static("tests/logreg/test_logreg.py",           "", name="PROFILE_TYPES"),
    static("tests/sasrec/test_sasrec.py",           "", name="PROFILE_TYPES"),
    static("tests/transformer/test_transformer.py", "", name="PROFILE_TYPES"),
    static("tests/two_tower/test_two_tower.py",     "", name="PROFILE_TYPES"),
    static("tests/xgb/test_xgb.py",                 "", name="PROFILE_TYPES"),
]

COHORT_CHECKS: List[Check] = [
    functools.partial(check_cohort, COHORT_JSON),
    functools.partial(check_cohort, COHORT_CSV),
]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _run(check: Check) -> Result:
    return check_table(check) if isinstance(check, Table) else check()


def main() -> int:
    sections: List[Tuple[str, List[Result]]] = [
        ("Tables named in the brief",      [_run(c) for c in NAMED_CHECKS]),
        ("Tables found by codebase sweep", [_run(c) for c in SWEEP_CHECKS]),
        ("Generated cohort",               [_run(c) for c in COHORT_CHECKS]),
    ]
    results = [r for _, rs in sections for r in rs]
    width   = max(len(r.label) for r in results)

    print(f"Profile-type preflight -- canonical list ({len(CANONICAL_PROFILE_TYPES)}): "
          f"{', '.join(CANONICAL_PROFILE_TYPES)}")
    for title, rs in sections:
        print(f"\n{title} ({len(rs)})")
        for r in rs:
            status = "FAIL" if r.failures else "OK"
            print(f"  [{status:<4}] {r.label:<{width}}  {r.summary}")
            for msg in r.failures:
                print(f"         -> {msg}")
            for msg in r.warnings:
                print(f"         WARN {msg}")

    failed = [r for r in results if r.failures]
    print()
    if failed:
        print(f"PREFLIGHT FAILED -- {len(failed)} of {len(results)} checks failed:", file=sys.stderr)
        for r in failed:
            for msg in r.failures:
                print(f"  {r.label} -- {msg}", file=sys.stderr)
        return 1
    print(f"PREFLIGHT PASSED -- {len(results)} of {len(results)} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
