"""
test_log_provenance.py
----------------------
The provenance manifest's own rules. When provenance cannot be established the result is None, and
None is a mismatch, never a pass.

  1. Profile provenance is None whenever it cannot be established: no
     profiles file, no provenance.json, a recorded hash that is not the
     file's, or training profiles that are not the file's -- and a manifest
     carrying a None never matches, not even itself.
  2. Every site's source closure holds the physiology, the adherence model,
     the plan catalog and the site's own file.
  3. The generator hash tracks source text (and not line endings); a closure
     with a dynamic import, or an import that cannot be resolved, is None.
  4. The manifest is never read as a runner log and survives no regeneration
     unwritten.
"""

import json
import os

import pytest

from src.data_gen import log_provenance as lp

SITE_FILES = [
    "src/simulation/sasrec_simulation.py",
    "src/simulation/transformer_simulation.py",
    "src/simulation/logreg_simulation.py",
    "src/simulation/xgb_simulation.py",
    "src/training/two_tower_pretrain.py",
    "src/simulation/tfn_simulation.py",
    "src/simulation/tfn_no_constraint_simulation.py",
    "src/simulation/tfn_no_fitness_simulation.py",
    "src/simulation/tfn_no_physio_simulation.py",
    "src/simulation/xgb_fixed_simulation.py",
    "src/simulation/logreg_interaction_simulation.py",
]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _store(profiles, store_dir):
    from src.data_gen import profile_generator as pg
    os.makedirs(store_dir, exist_ok=True)
    json_path = os.path.join(store_dir, "profiles.json")
    csv_path = os.path.join(store_dir, "profiles.csv")
    pg.save_profiles(list(profiles), json_path, csv_path)
    record = pg.provenance_record(len(profiles), pg.NON_VO2_PERFORMANCE_SD, {
        "profiles.json": pg._file_sha256(json_path), "profiles.csv": pg._file_sha256(csv_path)})
    with open(os.path.join(store_dir, "provenance.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    return json_path, record["outputs_sha256"]["profiles.json"]


def test_profile_provenance_none_unless_established(test_cohort, tmp_path, monkeypatch):
    import dataclasses
    from src.data_gen import profile_loader
    profiles = test_cohort[:20]
    training = profiles[:4]

    path, recorded = _store(profiles, str(tmp_path / "ok"))
    monkeypatch.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", path)
    baseline = lp.profiles_sha256(training)

    monkeypatch.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", str(tmp_path / "absent" / "profiles.json"))
    no_file = lp.profiles_sha256(training)

    path2, _ = _store(profiles, str(tmp_path / "noprov"))
    os.remove(os.path.join(str(tmp_path / "noprov"), "provenance.json"))
    monkeypatch.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", path2)
    no_prov = lp.profiles_sha256(training)

    path3, _ = _store(profiles, str(tmp_path / "badhash"))
    with open(path3, "ab") as f:
        f.write(b"\n")                                  # file no longer the one recorded
    monkeypatch.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", path3)
    bad_hash = lp.profiles_sha256(training)

    monkeypatch.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", path)
    other = [dataclasses.replace(training[0], weekly_mileage_baseline_mi=training[0].weekly_mileage_baseline_mi + 5.0)]
    not_these = lp.profiles_sha256(other + training[1:])

    print(f"profile provenance: established {baseline == recorded}; no file {no_file}; no provenance.json "
          f"{no_prov}; recorded hash not the file's {bad_hash}; training profiles not the file's {not_these}")
    assert baseline == recorded
    assert no_file is None and no_prov is None and bad_hash is None and not_these is None

    d = str(tmp_path / "logs")
    os.makedirs(d)
    m = {"schema": lp.SCHEMA, "profiles_sha256": None, "generator_sha256": "x"}
    lp.write_manifest(d, m)
    assert not lp.manifest_matches(d, m), "a manifest carrying None matched itself"


@pytest.mark.parametrize("site_file", SITE_FILES, ids=[os.path.basename(s)[:-3] for s in SITE_FILES])
def test_closure_holds_the_generation_code(site_file):
    closure = lp.source_closure(os.path.join(REPO, site_file))
    assert closure is not None, f"{site_file}: closure unresolvable"
    need = {site_file, "src/simulation/adherence_model.py", "src/simulation/runner_physiology.py",
            "src/simulation/ground_truth_physiology.py", "src/data_gen/plan_catalog.py",
            "src/constraints/constraint_layer.py", "src/data_gen/log_store.py"}
    missing = need - set(closure)
    print(f"{site_file}: {len(closure)} files in the closure; missing {sorted(missing)}")
    assert not missing


def test_generator_hash_tracks_source_and_refuses_dynamic_imports(tmp_path):
    root = tmp_path / "repo"
    pkg = root / "src" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_bytes(b"")
    (pkg / "a.py").write_bytes(b"from src.pkg import b\n\ndef f():\n    from src.pkg.c import g\n    return g\n")
    (pkg / "b.py").write_bytes(b"X = 1\n")
    (pkg / "c.py").write_bytes(b"def g():\n    return 2\n")
    a = str(pkg / "a.py")

    closure = lp.source_closure(a, repo_root=str(root))
    h0 = lp.generator_sha256(a, repo_root=str(root))
    (pkg / "c.py").write_bytes(b"def g():\n    return 3\n")          # a function-local import's target
    h1 = lp.generator_sha256(a, repo_root=str(root))
    (pkg / "c.py").write_bytes(b"def g():\r\n    return 3\r\n")      # line endings only
    h2 = lp.generator_sha256(a, repo_root=str(root))
    (pkg / "b.py").write_bytes(b"import importlib\nM = importlib.import_module('src.pkg.c')\n")
    h3 = lp.generator_sha256(a, repo_root=str(root))
    (pkg / "b.py").write_bytes(b"from src.pkg.missing import y\n")
    h4 = lp.generator_sha256(a, repo_root=str(root))
    print(f"closure {sorted(closure)}; edit changes hash {h0 != h1}; CRLF only changes hash {h1 != h2}; "
          f"dynamic import {h3}; unresolvable import {h4}")
    assert set(closure) == {"src/pkg/__init__.py", "src/pkg/a.py", "src/pkg/b.py", "src/pkg/c.py"}
    assert h0 and h0 != h1 and h1 == h2
    assert h3 is None and h4 is None


def test_manifest_is_not_a_runner_log(tmp_path):
    from src.data_gen.log_store import LogStore
    d = str(tmp_path / "logs")
    os.makedirs(d)
    with open(os.path.join(d, "r0000001.json"), "w", encoding="utf-8") as f:
        json.dump([], f)
    lp.write_manifest(d, {"schema": lp.SCHEMA, "profiles_sha256": "p", "generator_sha256": "g"})
    runners = set(LogStore(log_dir=d).load_all_runners())
    assert lp.MANIFEST_NAME == "provenance.manifest" and not lp.MANIFEST_NAME.endswith(".json")
    assert runners == {"r0000001"}
    lp.remove_manifest(d)
    assert not os.path.exists(os.path.join(d, lp.MANIFEST_NAME))
    lp.remove_manifest(d)                                       # absent: no error
