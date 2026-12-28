"""
test_training_log_reuse.py
--------------------------
Every arm's training-log generator may reuse a directory it finds already written. Reuse keyed on the
ENTRY COUNT alone would take a directory of the right size holding other runners -- simulation-half runners
included -- and every trainer takes every runner in the directory who is in the (whole-cohort) profiles it is
given.

Built explicitly at each of the nine generator sites, with the site's own
generator writing into a temporary directory:
  Case 1  a directory holding training runner A and SIMULATION runner C, at
          exactly the entry count of the split [A, B]: generating [A, B] must
          regenerate (clear_all is called) and leave exactly {A, B}.
  Case 2  a directory holding exactly [A, B] at full count: generating [A, B]
          again must reuse it (clear_all not called) with its bytes unchanged.

Identity is not enough -- runner ids are index-based, so a regenerated cohort or a changed generator passes it.
Reuse also needs a provenance manifest that matches on the profiles (provenance.json's hash, bound to the training
profiles), the generator's source, and the runners. Constructed at each of the nine sites, against a temporary
profile store:
  Case 4  identity and count match, the PROFILE HASH differs -> regenerated;
  Case 5  identity and profile hash match, the GENERATOR VERSION differs ->
          regenerated;
  Case 6  no manifest at all -> regenerated;
  Case 7  the manifest matches on every field -> reused, bytes unchanged
          (test_reuse_kept_when_directory_holds_the_split, given a store).
They use the manifest's file name as a literal.
"""

import hashlib
import importlib
import os
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

# (site, module, directory constant, generator: class name or None for a module function)
SITES = [
    ("sasrec",            "src.simulation.sasrec_simulation",            "TRAINING_DIR",     "SASRecSimulation"),
    ("transformer",       "src.simulation.transformer_simulation",       "TRAINING_DIR",     "TransformerSimulation"),
    ("logreg",            "src.simulation.logreg_simulation",            "TRAINING_DIR",     "LogRegSimulation"),
    ("xgb",               "src.simulation.xgb_simulation",               "TRAINING_DIR",     "XGBSimulation"),
    ("two_tower",         "src.training.two_tower_pretrain",             "TRAINING_DIR",     None),
    ("tfn",               "src.simulation.tfn_simulation",               "TRAINING_LOG_DIR", "TFNSimulation"),
    ("tfn_no_constraint", "src.simulation.tfn_no_constraint_simulation", "TRAINING_LOG_DIR", "TFNNoConstraintSimulation"),
    ("tfn_no_fitness",    "src.simulation.tfn_no_fitness_simulation",    "TRAINING_LOG_DIR", "TFNNoFitnessSimulation"),
    ("tfn_no_physio",     "src.simulation.tfn_no_physio_simulation",     "TRAINING_LOG_DIR", "TFNNoPhysioSimulation"),
    ("xgb_fixed",         "src.simulation.xgb_fixed_simulation",         "TRAINING_DIR",     "XGBFixedSimulation"),
    ("logreg_interaction", "src.simulation.logreg_interaction_simulation", "TRAINING_DIR",   "LogRegInteractionSimulation"),
]
sites = pytest.mark.parametrize("site", SITES, ids=[s[0] for s in SITES])


@pytest.fixture(scope="module")
def runners(test_cohort):
    """Training runners A, B and a simulation-half runner C of the test cohort."""
    from src.simulation.training_split import build_training_split
    training, simulation = build_training_split(test_cohort)
    a, b = training[0], training[1]
    c = simulation[0]
    assert c.runner_id not in {p.runner_id for p in training}
    return a, b, c


def generator(site, monkeypatch, log_dir):
    """The site's own _generate_training_logs, writing into log_dir."""
    _, mod_name, const, cls_name = site
    mod = importlib.import_module(mod_name)
    monkeypatch.setattr(mod, const, log_dir)
    if cls_name is None:
        return mod._generate_training_logs
    from src.constraints.constraint_layer import ConstraintLayer
    fake_self = types.SimpleNamespace(constraint=ConstraintLayer())
    method = getattr(mod, cls_name)._generate_training_logs
    return lambda training: method(fake_self, training)


@pytest.fixture
def clear_calls(monkeypatch):
    """Counts LogStore.clear_all calls: a regeneration is a clear, then a write."""
    from src.data_gen.log_store import LogStore
    calls = []
    orig = LogStore.clear_all

    def spy(self):
        calls.append(self.log_dir)
        return orig(self)
    monkeypatch.setattr(LogStore, "clear_all", spy)
    return calls


def runner_set(log_dir):
    from src.data_gen.log_store import LogStore
    return set(LogStore(log_dir=log_dir).load_all_runners())


def entry_count(log_dir):
    from src.data_gen.log_store import LogStore
    return sum(len(v) for v in LogStore(log_dir=log_dir).load_all_runners().values())


def dir_bytes(log_dir):
    h = hashlib.sha256()
    for name in sorted(os.listdir(log_dir)):
        h.update(name.encode())
        with open(os.path.join(log_dir, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


@sites
def test_reuse_refused_when_runner_set_differs(site, runners, monkeypatch, tmp_path, clear_calls):
    """Case 1: count matches, runner set differs -> regenerated."""
    a, b, c = runners
    d = str(tmp_path / "training_logs")
    gen = generator(site, monkeypatch, d)
    gen([a, c])                                       # the stale directory, by the site's own generator
    stale_count = entry_count(d)
    assert runner_set(d) == {a.runner_id, c.runner_id}
    gen([a, b])
    fresh_count = entry_count(d)
    print(f"[{site[0]}] stale dir {{A, C}} at {stale_count} entries; after generating [A, B]: "
          f"runners {sorted(runner_set(d))}, {fresh_count} entries; clear_all calls {len(clear_calls)}")
    assert stale_count == fresh_count, "the constructed case must match in count"
    assert runner_set(d) == {a.runner_id, b.runner_id}, \
        f"{site[0]}: a directory holding a simulation-half runner was reused"
    assert len(clear_calls) == 2                      # once per generation: no reuse


@sites
def test_reuse_kept_when_directory_holds_the_split(site, runners, monkeypatch, tmp_path, clear_calls):
    """Case 2 and Case 7: the directory holds exactly the split at full
    count under a manifest matching on every field -> reused, bytes unchanged.

    Without a profile store the profile provenance is unresolvable, so the test is given
    the store a cohort is generated with."""
    a, b, _ = runners
    d = str(tmp_path / "training_logs")
    gen = generator(site, monkeypatch, d)
    write_store([a, b], str(tmp_path / "store"), monkeypatch)
    gen([a, b])
    before = dir_bytes(d)
    n_clear = len(clear_calls)
    gen([a, b])
    print(f"[{site[0]}] second generation of [A, B]: clear_all calls {len(clear_calls) - n_clear}, "
          f"bytes {'unchanged' if dir_bytes(d) == before else 'CHANGED'}")
    assert len(clear_calls) == n_clear, f"{site[0]}: the training split's own directory was regenerated"
    assert dir_bytes(d) == before
    assert runner_set(d) == {a.runner_id, b.runner_id}


# ---------------------------------------------------------------------------
# The provenance manifest
# ---------------------------------------------------------------------------

MANIFEST_NAME = "provenance.manifest"      # literal


def write_store(profiles, store_dir, monkeypatch):
    """A profile store as generate_cohort writes one -- profiles.json, profiles.csv
    and provenance.json beside them -- made the store prepare() loads."""
    from src.data_gen import profile_generator as pg
    from src.data_gen import profile_loader
    os.makedirs(store_dir, exist_ok=True)
    json_path = os.path.join(store_dir, "profiles.json")
    csv_path = os.path.join(store_dir, "profiles.csv")
    pg.save_profiles(list(profiles), json_path, csv_path)
    record = pg.provenance_record(len(profiles), pg.NON_VO2_PERFORMANCE_SD, {
        "profiles.json": pg._file_sha256(json_path), "profiles.csv": pg._file_sha256(csv_path)})
    with open(os.path.join(store_dir, "provenance.json"), "w", encoding="utf-8", newline="\n") as f:
        import json
        json.dump(record, f, indent=2, sort_keys=True)
    monkeypatch.setattr(profile_loader, "_DEFAULT_PROFILES_PATH", json_path)
    return record["outputs_sha256"]["profiles.json"]


def changed(profile):
    """The same runner id with a different profile: what a regenerated cohort at the same index is."""
    import dataclasses
    return dataclasses.replace(profile, weekly_mileage_baseline_mi=profile.weekly_mileage_baseline_mi + 5.0)


@sites
def test_regenerates_when_profile_hash_differs(site, runners, monkeypatch, tmp_path, clear_calls):
    """Case 4: runner identity and count match, the profiles behind them differ -> regenerated."""
    a, b, _ = runners
    d = str(tmp_path / "training_logs")
    gen = generator(site, monkeypatch, d)
    h1 = write_store([a, b], str(tmp_path / "store1"), monkeypatch)
    gen([a, b])
    n = len(clear_calls)
    a2 = changed(a)
    h2 = write_store([a2, b], str(tmp_path / "store2"), monkeypatch)
    assert h1 != h2 and a2.runner_id == a.runner_id
    gen([a2, b])
    print(f"[{site[0]}] profile hash {h1[:12]} -> {h2[:12]}, same ids: regenerated "
          f"{len(clear_calls) - n} time(s)")
    assert len(clear_calls) == n + 1, f"{site[0]}: logs of other profiles under the same ids were reused"
    assert runner_set(d) == {a.runner_id, b.runner_id}


@sites
def test_regenerates_when_generator_version_differs(site, runners, monkeypatch, tmp_path, clear_calls):
    """Case 5: identity and profile hash match, the generator version in the manifest differs -> regenerated."""
    import json
    a, b, _ = runners
    d = str(tmp_path / "training_logs")
    gen = generator(site, monkeypatch, d)
    h = write_store([a, b], str(tmp_path / "store"), monkeypatch)
    gen([a, b])
    path = os.path.join(d, MANIFEST_NAME)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
    else:                                     # a site that writes none
        m = {"schema": 1, "profiles_sha256": h, "runner_ids": sorted([a.runner_id, b.runner_id]),
             "entries": entry_count(d)}
    m["generator_sha256"] = "0" * 64          # as written by another generator
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f)
    n = len(clear_calls)
    gen([a, b])
    print(f"[{site[0]}] stale generator version in the manifest: regenerated {len(clear_calls) - n} time(s)")
    assert len(clear_calls) == n + 1, f"{site[0]}: logs of another generator version were reused"


@sites
def test_regenerates_when_manifest_missing(site, runners, monkeypatch, tmp_path, clear_calls):
    """Case 6: a legacy directory with no manifest -> regenerated, never reused."""
    a, b, _ = runners
    d = str(tmp_path / "training_logs")
    gen = generator(site, monkeypatch, d)
    write_store([a, b], str(tmp_path / "store"), monkeypatch)
    gen([a, b])
    path = os.path.join(d, MANIFEST_NAME)
    if os.path.exists(path):
        os.remove(path)
    n = len(clear_calls)
    gen([a, b])
    print(f"[{site[0]}] no manifest: regenerated {len(clear_calls) - n} time(s); "
          f"manifest now {'present' if os.path.exists(path) else 'absent'}")
    assert len(clear_calls) == n + 1, f"{site[0]}: a directory with no manifest was reused"
    assert os.path.exists(path), f"{site[0]}: regeneration wrote no manifest"
