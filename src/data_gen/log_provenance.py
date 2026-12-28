"""
log_provenance.py
-----------------
Digital Talaria – provenance of reused training logs and artifacts

Runner ids are
index-based, so a directory holding the training split's ids at full count
may still hold the logs of another cohort, or of another generator. A
directory is reused only if it carries a manifest that matches, on every
field, the manifest this run would write:

  profiles_sha256   provenance.json's outputs_sha256["profiles.json"], from the
                    provenance file beside the profiles file the loader reads
                    -- the hash profile_generator already records; no second
                    scheme. It counts only when it is BOUND to the profiles
                    the logs are generated from: the recorded hash is the
                    file's, and every training profile is that file's record
                    for its id. Otherwise None.
  generator_sha256  a hash of the source the generator can reach: the
                    transitive closure of src imports (module-level and
                    function-local, by a static parse) of the file defining
                    the generator, with each package __init__.py on the way,
                    CRLF normalized to LF as profile_generator._source_sha256
                    does, and the Python and NumPy versions. None if any
                    file in the closure cannot be resolved, read or parsed, or
                    imports dynamically.
  runner_ids, entries  the identity check and count, restated.

When provenance cannot be established the field is None, and a manifest with
a None in it matches nothing, itself included: unresolvable is a mismatch,
never a pass.

The manifest is named provenance.manifest -- not *.json, so LogStore never
reads it as a runner log and clear_all never deletes it. A generator removes
it BEFORE clearing a directory and writes it only AFTER every log is written,
so an interrupted generation leaves no manifest and regenerates.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import platform
from typing import Dict, Iterable, Optional

import numpy as np

MANIFEST_NAME = "provenance.manifest"
# A swallowed read is logged, not silent. Returns unchanged.
_LOG = logging.getLogger(__name__)
SCHEMA        = 1

# src/data_gen/log_provenance.py -> the repository root
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Calls through which a module can import what a static parse cannot see
_DYNAMIC_IMPORTS = {"import_module", "__import__", "spec_from_file_location", "exec_module"}


# ---------------------------------------------------------------------------
# Which profiles
# ---------------------------------------------------------------------------

def _canonical(profile_dict: dict) -> str:
    """A profile dict after one pass through the loader, as sorted JSON."""
    from src.data_gen.profile_loader import _dict_to_profile
    return json.dumps(_dict_to_profile(json.loads(json.dumps(profile_dict))).to_dict(), sort_keys=True)


def profiles_sha256(training: Iterable) -> Optional[str]:
    """
    provenance.json's recorded hash of the profiles file the loader reads,
    if it is established that the training profiles ARE that file's;
    otherwise None.
    """
    from src.data_gen import profile_loader
    path      = profile_loader._DEFAULT_PROFILES_PATH            # read at call time
    prov_path = os.path.join(os.path.dirname(path), "provenance.json")
    try:
        with open(prov_path, encoding="utf-8") as f:
            recorded = json.load(f)["outputs_sha256"]["profiles.json"]
        with open(path, "rb") as f:
            raw = f.read()
        records = {d["runner_id"]: d for d in json.loads(raw.decode("utf-8"))}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(recorded, str) or hashlib.sha256(raw).hexdigest() != recorded:
        return None
    for p in training:
        d = records.get(p.runner_id)
        if d is None or _canonical(d) != _canonical(p.to_dict()):
            return None
    return recorded


# ---------------------------------------------------------------------------
# Which generator
# ---------------------------------------------------------------------------

def _module_file(module: str, repo_root: str) -> Optional[str]:
    """The file a src module is, its package's __init__.py, '' for a namespace package, or None."""
    base = os.path.join(repo_root, *module.split("."))
    if os.path.isfile(base + ".py"):
        return base + ".py"
    if os.path.isfile(os.path.join(base, "__init__.py")):
        return os.path.join(base, "__init__.py")
    if os.path.isdir(base):
        return ""
    return None


def _package_inits(module: str, repo_root: str):
    """Every package __init__.py that importing the module runs."""
    parts = module.split(".")
    for i in range(1, len(parts)):
        init = os.path.join(repo_root, *parts[:i], "__init__.py")
        if os.path.isfile(init):
            yield init


def _module_name(path: str, repo_root: str) -> str:
    rel = os.path.relpath(path, repo_root)[:-3].replace(os.sep, ".")
    return rel[: -len(".__init__")] if rel.endswith(".__init__") else rel


def _imports(path: str, repo_root: str):
    """
    The files a module's src imports reach, from a parse of its source:
    yields file paths, or raises ValueError if one cannot be resolved or the
    module imports dynamically.
    """
    with open(path, "rb") as f:
        tree = ast.parse(f.read(), filename=path)
    this = _module_name(path, repo_root)
    package = this if path.endswith("__init__.py") else this.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if name in _DYNAMIC_IMPORTS:
                raise ValueError(f"dynamic import in {path}")
        if isinstance(node, ast.Import):
            mods = [(a.name, []) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            mods = [(mod, [a.name for a in node.names])]
        else:
            continue
        for mod, names in mods:
            if mod != "src" and not mod.startswith("src."):
                continue
            target = _module_file(mod, repo_root)
            if target is None:
                raise ValueError(f"{path}: cannot resolve {mod}")
            yield from _package_inits(mod, repo_root)
            if target:
                yield target
            for n in names:                       # from pkg import submodule
                sub = _module_file(f"{mod}.{n}", repo_root)
                if sub:
                    yield sub
                    yield from _package_inits(f"{mod}.{n}", repo_root)


def _source_sha256(path: str) -> str:
    """As profile_generator._source_sha256: SHA-256 with CRLF normalized to LF."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def source_closure(root_file: str, repo_root: Optional[str] = None) -> Optional[Dict[str, str]]:
    """
    {repo-relative path: source sha256} for every file root_file's src imports
    reach, transitively, root_file and package __init__.py files included;
    None if it cannot be established.
    """
    repo_root = os.path.abspath(repo_root or _REPO_ROOT)
    root = os.path.abspath(root_file)
    if os.path.commonpath([root, repo_root]) != repo_root:
        return None
    seen, todo = set(), [root] + list(_package_inits(_module_name(root, repo_root), repo_root))
    try:
        while todo:
            path = os.path.abspath(todo.pop())
            if path in seen:
                continue
            seen.add(path)
            todo.extend(_imports(path, repo_root))
        return {os.path.relpath(p, repo_root).replace(os.sep, "/"): _source_sha256(p)
                for p in sorted(seen)}
    except (OSError, ValueError, SyntaxError) as e:
        _LOG.warning("source closure of %s unresolvable, read as None: %s: %r", root_file,
                     type(e).__name__, e)
        return None


def runtime_versions() -> Dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__}


def generator_sha256(root_file: str, repo_root: Optional[str] = None) -> Optional[str]:
    """One hash of the source closure and the runtime versions; None if the closure is."""
    sources = source_closure(root_file, repo_root)
    if sources is None:
        return None
    blob = json.dumps({"sources": sources, **runtime_versions()}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------

def expected_manifest(root_file: str, training: Iterable, entries: int) -> dict:
    """The manifest a generation of these training runners' logs by root_file writes."""
    training = list(training)
    sources  = source_closure(root_file)
    return {
        "schema":            SCHEMA,
        "profiles_sha256":   profiles_sha256(training),
        "generator_sha256":  generator_sha256(root_file),
        "generator_sources": sources,
        **runtime_versions(),
        "runner_ids":        sorted(p.runner_id for p in training),
        "entries":           int(entries),
    }


def read_manifest(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        _LOG.warning("manifest unreadable, read as None: %s: %s: %r", path, type(e).__name__, e)
        return None


def write_json_atomic(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def remove_file(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def manifest_matches(log_dir: str, expected: dict) -> bool:
    """True only if log_dir's manifest equals expected on every field and no field is None."""
    if any(v is None for v in expected.values()):
        return False
    return read_manifest(os.path.join(log_dir, MANIFEST_NAME)) == expected


def write_manifest(log_dir: str, manifest: dict) -> None:
    write_json_atomic(os.path.join(log_dir, MANIFEST_NAME), manifest)


def remove_manifest(log_dir: str) -> None:
    remove_file(os.path.join(log_dir, MANIFEST_NAME))
