"""
The confirmatory cohort's generation entry point and its seeded-stream list.

What is specified, and typed here independently of the code:
    the range, indices 2,000,000 to 2,002,999 (n = 3,000);
    the root seed 5987885685824728703, shared by all six members and used as it is;
    the members, numbered 0 to 5 and never renumbered.
The streams the confirmatory seed replaces are GENERATION_SEED's six streams (main, non_vo2_performance, latent,
demographic, measurement, prior_injury), PHYSIOLOGY_SEED's physiology stream and PACE_SEED's pace stream. The seed
pairs (seeding.replicate_seed) set adherence, wearable, week context and the global generators, and the cohort seed
does not touch them.

THE RANGE IS NEVER READ. No test here generates, draws or reads anything at indices 2,000,000 to 2,002,999, and
none draws under the confirmatory seed. Generation runs on a stand-in range under a stand-in seed, through the
explicit test-only override. Every refusal test first replaces the per-runner builder and the physiology hash
stream with a function that fails the test if reached, so a removed check fails the test without a draw.

(a) the study cohort's output at the default is byte-identical to the pinned START values, before and after a
    cohort-seed block;
(b) under a different cohort seed every listed stream changes, and no stream the seed pairs set does;
(c) the entry point refuses any range but the specified one and any seed but the root, without the override;
(d) the generation records the commit SHA and n in its provenance;
(e) the six members are generated under one shared seed, named and numbered as specified;
(f) confirmatory generation refuses when any tracked file differs from the recorded commit, and runs when the tree is
    clean. Untracked files do not count here: `git status` calls a file tracked when it is in the index, which at a
    clean checkout holds the commit's tree, so only a tracked file can differ from what the commit records. The status
    reader is tested on a stand-in repository; the entry point is tested with the reader replaced, so no test depends
    on the state of this repository's own tree. (d) and (e) read a clean tree through the `clean_tree` fixture for
    the same reason;
(g) an untracked file can still make importable code differ from the commit: an untracked package under src/
    replaces a tracked module of the same name at import, and an ignored compiled extension (.pyd) is found before a
    .py. Generation also refuses on any untracked or ignored path under src/ other than __pycache__/ bytecode.
    Untracked files outside src/ (the generator's outputs, the job folders) do not count. (g) is tested on a
    stand-in repository with this repository's .gitignore; (d), (e) and (f) replace both readers, so they do not
    depend on this repository's tree.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from src.data_gen import latent_population
from src.data_gen import profile_generator as pg
from src.data_gen.wearable_data import WearableSimulator
from src.simulation import adherence_model, seeding, week_context
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# The specified values.
FILED_FIRST_INDEX = 2_000_000
FILED_SIZE = 3_000
FILED_SEED = 5987885685824728703
FILED_MEMBERS = ("C300-turnover", "C300-monotone", "C350-turnover", "C350-monotone",
                 "C400-turnover", "C400-monotone")

# The study cohort's module seeds (profile_generator.py:1145, runner_physiology.py:45, :54).
STUDY_SEEDS = (20261027, 20261104, 5559606655155964395)

# Stand-ins: clear of every reserved range (tests/conftest.py _RESERVED) and of the test cohort.
STAND_IN_FIRST_INDEX = 3_100_000
STAND_IN_SIZE = 12
STAND_IN_SEED = 6_100_000_000_000_000_001

# START: the study cohort's output at the default, digests only, taken on the reference platform.
START = {
    "profiles.json": "8b6ba7af45b406762bb4aea4b5988caf2c2968ff6abfab047f5030d9d45e5ad8",
    "profiles.csv": "1f64521965f40a62e5f61b3d7aad2b31055ca8605a35c7238c40bab93153fdbc",
    "provenance_without_source": "9fb1b9f24f221ae78cdda0ca80a605696f1587f62cbdae92697b174c3c4b6b1f",
    "physiology": "db565a49ab399e6bd23be300e073476914e859a4fd741eba38c4bdaf4e9fc2ff",
    "pace": "4675f52e0f26ffea8cefdffc112e4fe99530b79c0ef2a61ac8e0cf895195ca88",
}


def _no_draw(*_a, **_k):
    raise AssertionError("a draw was attempted: a refusal check is missing")


def _study_digests() -> dict:
    """The digests (the study cohort, indices 0 to 2,999, at the module seeds)."""
    profiles = pg.build_profiles(pg.COHORT_SIZE)
    assert [p.runner_id for p in profiles] == [f"r{i:05d}" for i in range(3000)]
    with tempfile.TemporaryDirectory() as d:
        j, c = os.path.join(d, "profiles.json"), os.path.join(d, "profiles.csv")
        pg.save_profiles(profiles, j, c)
        with open(j, "rb") as f:
            hj = hashlib.sha256(f.read()).hexdigest()
        with open(c, "rb") as f:
            hc = hashlib.sha256(f.read()).hexdigest()
    rec = pg.provenance_record(pg.COHORT_SIZE, pg.NON_VO2_PERFORMANCE_SD, {"profiles.json": hj, "profiles.csv": hc})
    rec.pop("source_sha256")
    hp = hashlib.sha256(json.dumps(rec, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    cohort = rp.PhysiologyCohort()
    h = hashlib.sha256()
    for p in profiles:
        h.update(repr(dataclasses.astuple(cohort.of(p).params)).encode("utf-8"))
    hphys = h.hexdigest()
    h = hashlib.sha256()
    for p in profiles[:50]:
        for w in range(1, 21):
            for dd in range(1, 8):
                h.update(repr(rp.pace_rng(p.runner_id, w, dd).random()).encode("utf-8"))
    return {"profiles.json": hj, "profiles.csv": hc, "provenance_without_source": hp,
            "physiology": hphys, "pace": h.hexdigest()}


def _stand_in_profiles():
    """Stand-in runners at the module's current GENERATION_SEED, built as build_profiles builds a runner."""
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(STAND_IN_FIRST_INDEX, STAND_IN_FIRST_INDEX + STAND_IN_SIZE)]


def _module_seeds():
    return (pg.GENERATION_SEED, rp.PHYSIOLOGY_SEED, rp.PACE_SEED)


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def _stand_in_member(out_dir, member: str) -> dict:
    return pg.generate_confirmatory_member(str(out_dir), member, first_index=STAND_IN_FIRST_INDEX,
                                           size=STAND_IN_SIZE, seed=STAND_IN_SEED,
                                           test_only_override=pg.TEST_ONLY_OVERRIDE)


# ---------------------------------------------------------------------------
# (a) the study cohort at the default
# ---------------------------------------------------------------------------

def test_a_study_cohort_is_byte_identical_at_the_default_before_and_after_a_cohort_seed_block():
    assert _module_seeds() == STUDY_SEEDS
    assert _study_digests() == START
    with rp.cohort_streams(STAND_IN_SEED):
        assert _module_seeds() == (STAND_IN_SEED,) * 3
        p = _stand_in_profiles()[0]
        rp.PhysiologyCohort().of(p)
        rp.pace_rng(p.runner_id, 1, 1).random()
    assert _module_seeds() == STUDY_SEEDS
    assert _study_digests() == START


def test_a_a_block_that_raises_still_restores_every_seed():
    with pytest.raises(RuntimeError, match="inside"):
        with rp.cohort_streams(STAND_IN_SEED):
            raise RuntimeError("inside")
    assert _module_seeds() == STUDY_SEEDS


def test_a_the_study_entry_point_records_no_confirmatory_field():
    """generate_cohort's provenance keys are unchanged: the commit and the member are the confirmatory record's."""
    params = inspect.signature(pg.generate_cohort).parameters
    assert list(params) == ["output_dir", "size", "non_vo2_sd", "overwrite"]
    rec = pg.provenance_record(4, pg.NON_VO2_PERFORMANCE_SD, {})
    assert "commit" not in rec and "confirmatory" not in rec
    assert pg.generate_confirmatory_member is not pg.generate_cohort


# ---------------------------------------------------------------------------
# (b) The listed streams change under another cohort seed; the seed pairs' do not
# ---------------------------------------------------------------------------

def _listed_stream_draws(profiles) -> dict:
    """One draw per listed stream, through the call each stream's generation makes, at the seeds in force."""
    idx = range(STAND_IN_FIRST_INDEX, STAND_IN_FIRST_INDEX + STAND_IN_SIZE)
    s = pg.GENERATION_SEED
    return {
        "main": tuple(pg._runner_rng(i).random() for i in idx),
        "non_vo2_performance": tuple(pg._non_vo2_performance_factor(f"r{i:05d}") for i in idx),
        "latent": tuple(tuple(sorted(latent_population.draw(i, seed=s).latents.items())) for i in idx),
        "demographic": tuple((latent_population.draw(i, seed=s).age_years,
                              latent_population.draw(i, seed=s).is_female) for i in idx),
        "measurement": tuple(tuple(latent_population._uniforms(f"{latent_population.MEASUREMENT_STREAM}|{s}|{i}", 3))
                             for i in idx),
        "prior_injury": tuple(tuple(latent_population._uniforms(f"{latent_population.PRIOR_INJURY_STREAM}|{s}|{i}", 2))
                              for i in idx),
        "physiology": tuple(dataclasses.astuple(rp.PhysiologyCohort().of(p).params) for p in profiles),
        "pace": tuple(rp.pace_rng(p.runner_id, w, 3).random() for p in profiles for w in (1, 7, 20)),
        "profiles_end_to_end": tuple(json.dumps(p.to_dict(), sort_keys=True) for p in _stand_in_profiles()),
    }


def _e3_stream_draws(profiles) -> dict:
    """One draw per stream the seed pairs set (seeding.replicate_seed), at the seeds in force."""
    return {
        "adherence": tuple((adherence_model.execution_traits(p.runner_id),
                            adherence_model._execution_uniform("any_stream", p.runner_id, 2, 3)) for p in profiles),
        "week_context": tuple(week_context.week_context(p.runner_id, w) for p in profiles for w in (1, 9)),
        "wearable": tuple(dataclasses.astuple(WearableSimulator.generate(p, week_number=2, day_number=3))
                          for p in profiles),
        "replicate_seeds": (adherence_model.ADHERENCE_SEED, seeding.wearable_data.WEARABLE_SEED,
                            week_context.WEEK_CONTEXT_SEED),
    }


STREAMS = ("main", "non_vo2_performance", "latent", "demographic", "measurement", "prior_injury",
           "physiology", "pace", "profiles_end_to_end")


@pytest.fixture(scope="module")
def draws():
    profiles = _stand_in_profiles()             # one set of runner objects, so only the seeds differ
    out = {"listed": _listed_stream_draws(profiles), "e3": _e3_stream_draws(profiles)}
    py_state, np_state = random.getstate(), np.random.get_state()
    with rp.cohort_streams(STAND_IN_SEED):
        out["listed_in"] = _listed_stream_draws(profiles)
        out["e3_in"] = _e3_stream_draws(profiles)
    # Only the cohort-seed block lies between the two reads; replicate_seed below reseeds the globals by design.
    out["globals_untouched"] = (random.getstate() == py_state
                                and all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
                                        for a, b in zip(np.random.get_state(), np_state)))
    with rp.cohort_streams(STAND_IN_SEED):
        with seeding.replicate_seed(43):
            out["e3_pair_in"] = _e3_stream_draws(profiles)
    with seeding.replicate_seed(43):
        out["e3_pair"] = _e3_stream_draws(profiles)
    return out


@pytest.mark.parametrize("stream", STREAMS)
def test_b_every_listed_stream_changes_under_another_cohort_seed(draws, stream):
    assert draws["listed"][stream] != draws["listed_in"][stream], f"{stream} did not take the cohort seed"


@pytest.mark.parametrize("stream", ("adherence", "week_context", "wearable", "replicate_seeds"))
def test_b_no_stream_e3s_pairs_set_changes_under_another_cohort_seed(draws, stream):
    assert draws["e3"][stream] == draws["e3_in"][stream]
    assert draws["e3_pair"][stream] == draws["e3_pair_in"][stream]


def test_b_the_cohort_seed_reseeds_no_global_generator(draws):
    assert draws["globals_untouched"]


# ---------------------------------------------------------------------------
# (c) refusals, in production use (no override)
# ---------------------------------------------------------------------------

@pytest.fixture
def no_draw(monkeypatch):
    """Any draw now fails the test: the per-runner builder, its stream and the physiology hash stream."""
    monkeypatch.setattr(pg, "_generate_profile", _no_draw)
    monkeypatch.setattr(pg, "_runner_rng", _no_draw)
    monkeypatch.setattr(gt, "physiology_rng", _no_draw)


@pytest.mark.parametrize("first_index,size", [
    (FILED_FIRST_INDEX + 1, FILED_SIZE), (FILED_FIRST_INDEX - 1, FILED_SIZE), (FILED_FIRST_INDEX, FILED_SIZE - 1),
    (FILED_FIRST_INDEX, FILED_SIZE + 1), (0, 3_000), (STAND_IN_FIRST_INDEX, STAND_IN_SIZE)])
def test_c_refuses_any_range_but_the_filed_one(no_draw, tmp_path, first_index, size):
    with pytest.raises(ValueError, match="refused"):
        pg.generate_confirmatory_member(str(tmp_path), "C350-turnover", first_index=first_index, size=size)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("seed", [STAND_IN_SEED, STUDY_SEEDS[0], STUDY_SEEDS[1], STUDY_SEEDS[2], 0, 42])
def test_c_refuses_any_seed_but_the_filed_root(no_draw, tmp_path, seed):
    with pytest.raises(ValueError, match="refused"):
        pg.generate_confirmatory_member(str(tmp_path), "C350-turnover", seed=seed)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("first_index,size,seed", [
    (STAND_IN_FIRST_INDEX, STAND_IN_SIZE, FILED_SEED),          # the specified seed on a stand-in range
    (FILED_FIRST_INDEX + 2_999, 2, STAND_IN_SEED),               # a range touching the specified one
    (FILED_FIRST_INDEX - 1, 2, STAND_IN_SEED)])
def test_c_the_override_is_for_stand_ins_only(no_draw, tmp_path, first_index, size, seed):
    with pytest.raises(ValueError, match="refused"):
        pg.generate_confirmatory_member(str(tmp_path), "C350-turnover", first_index=first_index, size=size,
                                        seed=seed, test_only_override=pg.TEST_ONLY_OVERRIDE)
    assert list(tmp_path.iterdir()) == []


def test_c_only_the_override_object_overrides(no_draw, tmp_path):
    with pytest.raises(TypeError):
        pg.generate_confirmatory_member(str(tmp_path), "C350-turnover", first_index=STAND_IN_FIRST_INDEX,
                                        size=STAND_IN_SIZE, seed=STAND_IN_SEED, test_only_override=True)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("index,seed,refused", [
    (FILED_FIRST_INDEX, STUDY_SEEDS[0], True), (FILED_FIRST_INDEX + FILED_SIZE - 1, STUDY_SEEDS[1], True),
    (FILED_FIRST_INDEX, STAND_IN_SEED, True), (STAND_IN_FIRST_INDEX, FILED_SEED, True), (None, FILED_SEED, True),
    (0, FILED_SEED, True), (FILED_FIRST_INDEX + FILED_SIZE, STUDY_SEEDS[0], False),
    (FILED_FIRST_INDEX - 1, STUDY_SEEDS[2], False), (STAND_IN_FIRST_INDEX, STAND_IN_SEED, False), (None, 42, False)])
def test_c_a_draw_mixing_the_filed_range_and_seed_with_anything_else_is_refused(index, seed, refused):
    """The draw-level check every listed stream passes through: in the specified range if and only if the specified seed."""
    if refused:
        with pytest.raises(ValueError, match="refused"):
            pg.check_cohort_draw(index, seed, "any stream")
    else:
        pg.check_cohort_draw(index, seed, "any stream")


def test_c_the_runner_index_is_read_from_a_generated_id_only():
    assert pg.runner_index("r00000") == 0
    assert pg.runner_index("r2000000") == FILED_FIRST_INDEX
    assert pg.runner_index("guard-runner") is None and pg.runner_index("r12") is None


def test_c_the_physiology_and_pace_streams_refuse_the_filed_range_under_the_study_seeds(no_draw, monkeypatch):
    """Checked before any draw: the physiology stream and NumPy's generator constructor are replaced by a function
    that fails if reached, so a missing check fails here without a generator ever being keyed on a specified index."""
    p = dataclasses.replace(_stand_in_profiles_unpatched()[0], runner_id=f"r{FILED_FIRST_INDEX:05d}")
    monkeypatch.setattr(np.random, "default_rng", _no_draw)
    with pytest.raises(ValueError, match="refused"):
        rp.SimulatedPhysiology.for_profile(p)
    with pytest.raises(ValueError, match="refused"):
        rp.PhysiologyCohort().of(p)
    with pytest.raises(ValueError, match="refused"):
        rp.pace_rng(p.runner_id, 1, 1)


_UNPATCHED = []


def _stand_in_profiles_unpatched():
    """Built before any monkeypatch in this module (the no_draw fixture replaces the builder)."""
    return _UNPATCHED


@pytest.fixture(scope="module", autouse=True)
def _build_unpatched():
    if not _UNPATCHED:
        _UNPATCHED.extend(_stand_in_profiles())


def test_c_an_unknown_member_is_refused(no_draw, tmp_path):
    for name in ("C350-as built", "c350-turnover", "C350-misspecified", "6"):
        with pytest.raises(ValueError, match="refused"):
            pg.generate_confirmatory_member(str(tmp_path), name)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# (d) the commit and n
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_tree(monkeypatch):
    """The status reader reports a clean tree, so (d) and (e) do not depend on this repository's state."""
    monkeypatch.setattr(pg, "_tracked_changes", lambda root=None: [])
    monkeypatch.setattr(pg, "_untracked_code", lambda root=None: [])       # the second reader, (g)


def test_d_the_generation_records_the_commit_and_n(clean_tree, tmp_path):
    record = _stand_in_member(tmp_path, "C350-monotone")
    with open(tmp_path / pg.PROVENANCE_FILENAME, encoding="utf-8") as f:
        on_disk = json.load(f)
    assert on_disk == json.loads(json.dumps(record))
    head = _git_head()
    assert len(head) == 40
    assert on_disk["commit"] == head
    assert on_disk["cohort_size"] == STAND_IN_SIZE
    assert on_disk["confirmatory"]["n"] == STAND_IN_SIZE
    assert on_disk["confirmatory"]["first_index"] == STAND_IN_FIRST_INDEX
    assert on_disk["confirmatory"]["study_cohort_n"] == pg.COHORT_SIZE == 3_000


def test_d_nothing_is_generated_without_the_commit(monkeypatch, tmp_path):
    class _Failed:
        returncode, stdout, stderr = 128, "", "fatal: not a git repository"

    monkeypatch.setattr(pg.subprocess, "run", lambda *a, **k: _Failed())
    with pytest.raises(RuntimeError, match="commit"):
        _stand_in_member(tmp_path, "C350-monotone")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# (e) the six members: one shared seed, named and numbered as specified
# ---------------------------------------------------------------------------

def test_e_the_filed_values_are_the_code_s():
    assert pg.CONFIRMATORY_MEMBERS == FILED_MEMBERS
    assert (pg.CONFIRMATORY_FIRST_INDEX, pg.CONFIRMATORY_SIZE, pg.CONFIRMATORY_SEED) == (
        FILED_FIRST_INDEX, FILED_SIZE, FILED_SEED)
    params = inspect.signature(pg.generate_confirmatory_member).parameters
    assert params["seed"].default == FILED_SEED          # one seed for every member: no member enters it
    assert params["first_index"].default == FILED_FIRST_INDEX and params["size"].default == FILED_SIZE


def test_e_each_member_is_generated_under_the_one_shared_seed_named_and_numbered_as_filed(clean_tree, tmp_path):
    profiles_bytes = set()
    for number, member in enumerate(FILED_MEMBERS):
        out = tmp_path / member
        out.mkdir()
        record = _stand_in_member(out, member)
        assert record["confirmatory"]["member"] == member
        assert record["confirmatory"]["member_number"] == number
        assert record["confirmatory"]["members_filed"] == list(FILED_MEMBERS)
        assert record["generation_seed"] == STAND_IN_SEED
        assert record["confirmatory"]["seed"] == STAND_IN_SEED
        assert set(record["confirmatory"]["stream_seeds"].values()) == {STAND_IN_SEED}
        assert record["confirmatory"]["test_only_override"] is True
        with open(out / "profiles.json", "rb") as f:
            profiles_bytes.add(f.read())
        ids = [p["runner_id"] for p in json.loads(next(iter(profiles_bytes)))]
        assert ids == [f"r{i:05d}" for i in range(STAND_IN_FIRST_INDEX, STAND_IN_FIRST_INDEX + STAND_IN_SIZE)]
    assert len(profiles_bytes) == 1, "the six members are not the same runners"
    assert _module_seeds() == STUDY_SEEDS


# ---------------------------------------------------------------------------
# (f) the tree is the recorded commit, or nothing is generated
# ---------------------------------------------------------------------------

def _git(root, *args) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", *args], capture_output=True,
                          text=True, check=True).stdout


@pytest.fixture
def stand_in_repo(tmp_path):
    """A throwaway repository: two committed files, `tracked.py` and `other.py`, and a clean tree."""
    root = tmp_path / "stand_in_repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "tracked.py").write_bytes(b"X = 1\n")
    (root / "other.py").write_bytes(b"Y = 2\n")
    _git(root, "add", "tracked.py", "other.py")
    _git(root, "-c", "user.name=stand-in", "-c", "user.email=stand-in@invalid", "commit", "-q", "-m", "stand-in")
    return root


def test_f_the_status_reader_reads_a_clean_tree_as_clean(stand_in_repo):
    assert pg._tracked_changes(str(stand_in_repo)) == []


def test_f_the_status_reader_lists_a_tracked_file_changed_in_the_tree(stand_in_repo):
    (stand_in_repo / "tracked.py").write_bytes(b"X = 2\n")
    assert pg._tracked_changes(str(stand_in_repo)) == ["tracked.py"]


def test_f_the_status_reader_lists_a_staged_change_and_a_deletion(stand_in_repo):
    (stand_in_repo / "tracked.py").write_bytes(b"X = 2\n")
    _git(stand_in_repo, "add", "tracked.py")
    (stand_in_repo / "other.py").unlink()
    assert sorted(pg._tracked_changes(str(stand_in_repo))) == ["other.py", "tracked.py"]


def test_f_untracked_files_do_not_count(stand_in_repo):
    """An untracked file is in no commit, so it cannot make the tree differ from the one the commit records."""
    (stand_in_repo / "new.py").write_bytes(b"Z = 3\n")
    (stand_in_repo / "data").mkdir()
    (stand_in_repo / "data" / "profiles.json").write_bytes(b"[]\n")
    shown = _git(stand_in_repo, "status", "--porcelain", "--untracked-files=all")
    assert "?? new.py" in shown and "?? data/profiles.json" in shown     # present, and untracked
    assert pg._tracked_changes(str(stand_in_repo)) == []


def test_f_the_status_reader_refuses_when_the_status_cannot_be_read(monkeypatch, stand_in_repo):
    class _Failed:
        returncode, stdout, stderr = 128, "", "fatal: not a git repository"

    monkeypatch.setattr(pg.subprocess, "run", lambda *a, **k: _Failed())
    with pytest.raises(RuntimeError, match="status"):
        pg._tracked_changes(str(stand_in_repo))


@pytest.mark.parametrize("use", ["filed", "stand-in"])
def test_f_generation_refuses_when_a_tracked_file_differs_from_the_commit(no_draw, monkeypatch, tmp_path, use):
    """Refused before anything is drawn or written; `no_draw` fails the test if the check is missing."""
    monkeypatch.setattr(pg, "_tracked_changes", lambda root=None: ["src/data_gen/profile_generator.py"])
    with pytest.raises(RuntimeError, match=r"refused: 1 tracked file\(s\) differ from the commit") as caught:
        if use == "filed":
            pg.generate_confirmatory_member(str(tmp_path), "C350-turnover")
        else:
            _stand_in_member(tmp_path, "C350-turnover")
    assert "src/data_gen/profile_generator.py" in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_f_generation_runs_when_the_tree_is_clean(monkeypatch, tmp_path):
    monkeypatch.setattr(pg, "_tracked_changes", lambda root=None: [])
    monkeypatch.setattr(pg, "_untracked_code", lambda root=None: [])       # the second reader, (g)
    record = _stand_in_member(tmp_path, "C350-turnover")
    assert record["commit"] == _git_head()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["profiles.json", "profiles.csv", pg.PROVENANCE_FILENAME])


def test_f_generation_reads_the_tree_through_the_status_reader(monkeypatch, tmp_path, stand_in_repo):
    """End to end on the stand-in repository: untracked files only, it runs; a tracked file changed, it refuses."""
    real = pg._tracked_changes
    monkeypatch.setattr(pg, "_tracked_changes", lambda root=None: real(str(stand_in_repo)))
    real_code = pg._untracked_code                                       # the second reader, (g)
    monkeypatch.setattr(pg, "_untracked_code", lambda root=None: real_code(str(stand_in_repo)))
    (stand_in_repo / "untracked_output.json").write_bytes(b"{}\n")
    runs = tmp_path / "runs"
    runs.mkdir()
    _stand_in_member(runs, "C350-turnover")
    assert (runs / "profiles.json").exists()
    (stand_in_repo / "tracked.py").write_bytes(b"X = 2\n")
    refused = tmp_path / "refused"
    refused.mkdir()
    with pytest.raises(RuntimeError, match=r"refused: .*tracked\.py"):
        _stand_in_member(refused, "C350-turnover")
    assert list(refused.iterdir()) == []


def test_f_nothing_is_generated_when_the_status_cannot_be_read(no_draw, monkeypatch, tmp_path):
    run = subprocess.run

    class _Failed:
        returncode, stdout, stderr = 128, "", "fatal: unable to read the index"

    monkeypatch.setattr(pg.subprocess, "run",
                        lambda args, *a, **k: _Failed() if "status" in args else run(args, *a, **k))
    with pytest.raises(RuntimeError, match="status"):
        _stand_in_member(tmp_path, "C350-turnover")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# (g) no untracked or ignored importable file under src/
# ---------------------------------------------------------------------------

@pytest.fixture
def stand_in_src_repo(tmp_path):
    """A throwaway repository under src/: a tracked package
    `src/pkgx` with a tracked module `stream.py`, this repository's .gitignore, and a clean tree."""
    root = tmp_path / "stand_in_src_repo"
    (root / "src" / "pkgx").mkdir(parents=True)
    _git(root, "init", "-q")
    with open(os.path.join(REPO_ROOT, ".gitignore"), "rb") as f:
        (root / ".gitignore").write_bytes(f.read())
    (root / "src" / "__init__.py").write_bytes(b"")
    (root / "src" / "pkgx" / "__init__.py").write_bytes(b"")
    (root / "src" / "pkgx" / "stream.py").write_bytes(b"SEED = 20261027  # tracked\n")
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=stand-in", "-c", "user.email=stand-in@invalid", "commit", "-q", "-m", "stand-in")
    assert _git(root, "status", "--porcelain", "--untracked-files=all", "--ignored=matching") == ""
    return root


def _read_code_at(monkeypatch, root) -> None:
    """Both readers read the stand-in repository; the entry point is otherwise as it runs."""
    tracked, loose = pg._tracked_changes, pg._untracked_code
    monkeypatch.setattr(pg, "_tracked_changes", lambda r=None: tracked(str(root)))
    monkeypatch.setattr(pg, "_untracked_code", lambda r=None: loose(str(root)))


def _stream_seed(root) -> int:
    """What `import src.pkgx.stream` runs in a fresh interpreter rooted at the stand-in repository."""
    done = subprocess.run([sys.executable, "-I", "-B", "-c",
                           "import sys; sys.path.insert(0, sys.argv[1]); import src.pkgx.stream as s; print(s.SEED)",
                           str(root)], capture_output=True, text=True, check=True)
    return int(done.stdout.strip())


def test_g_an_untracked_package_shadowing_a_tracked_module_under_src_is_refused(no_draw, monkeypatch, tmp_path,
                                                                                 stand_in_src_repo):
    root = stand_in_src_repo
    assert _stream_seed(root) == 20261027
    (root / "src" / "pkgx" / "stream").mkdir()
    (root / "src" / "pkgx" / "stream" / "__init__.py").write_bytes(b"SEED = 1  # untracked\n")
    assert _stream_seed(root) == 1                                     # the untracked package runs, not the commit's
    assert pg._tracked_changes(str(root)) == []                        # the tracked-only reader sees nothing
    assert pg._untracked_code(str(root)) == ["src/pkgx/stream/__init__.py"]
    _read_code_at(monkeypatch, root)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match=r"refused: 1 untracked or ignored file\(s\) under src/") as caught:
        _stand_in_member(out, "C350-turnover")
    assert "src/pkgx/stream/__init__.py" in str(caught.value)
    assert list(out.iterdir()) == []


def test_g_an_ignored_compiled_extension_under_src_is_refused(no_draw, monkeypatch, tmp_path, stand_in_src_repo):
    root = stand_in_src_repo
    pyd = "src/pkgx/stream.cp311-win_amd64.pyd"
    (root / pyd).write_bytes(b"MZ not a real extension\n")
    assert _git(root, "check-ignore", pyd).strip() == pyd                # hidden by this repository's .gitignore
    assert _git(root, "status", "--porcelain", "--untracked-files=all") == ""
    assert pg._tracked_changes(str(root)) == []
    assert pg._untracked_code(str(root)) == [pyd]
    _read_code_at(monkeypatch, root)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match=r"refused: 1 untracked or ignored file\(s\) under src/") as caught:
        pg.generate_confirmatory_member(str(out), "C350-turnover")
    assert pyd in str(caught.value)
    assert list(out.iterdir()) == []


def test_g_pycache_bytecode_under_src_is_not_refused(monkeypatch, tmp_path, stand_in_src_repo):
    root = stand_in_src_repo
    _stream_seed(root)
    cache = root / "src" / "pkgx" / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "stream.cpython-311.pyc").write_bytes(b"\x00bytecode\n")
    assert "__pycache__" in _git(root, "status", "--porcelain", "--untracked-files=all", "--ignored=matching")
    assert pg._untracked_code(str(root)) == []
    _read_code_at(monkeypatch, root)
    out = tmp_path / "out"
    out.mkdir()
    record = _stand_in_member(out, "C350-turnover")
    assert record["commit"] == _git_head()
    assert sorted(p.name for p in out.iterdir()) == sorted(["profiles.json", "profiles.csv", pg.PROVENANCE_FILENAME])


def test_g_a_clean_tree_runs_and_untracked_files_outside_src_do_not_count(monkeypatch, tmp_path, stand_in_src_repo):
    root = stand_in_src_repo
    assert pg._untracked_code(str(root)) == []
    (root / "data" / "profiles").mkdir(parents=True)
    (root / "data" / "profiles" / "profiles.json").write_bytes(b"[]\n")   # a generator output: ignored, not src/
    (root / "notes" / "run_x").mkdir(parents=True)
    (root / "notes" / "run_x" / "run.txt").write_bytes(b"log\n")           # a notes folder: untracked, not src/
    (root / "stray.py").write_bytes(b"Z = 3\n")
    assert pg._untracked_code(str(root)) == []
    _read_code_at(monkeypatch, root)
    out = tmp_path / "out"
    out.mkdir()
    record = _stand_in_member(out, "C350-turnover")
    assert record["commit"] == _git_head()
    assert sorted(p.name for p in out.iterdir()) == sorted(["profiles.json", "profiles.csv", pg.PROVENANCE_FILENAME])


def test_g_the_code_reader_refuses_when_the_status_cannot_be_read(monkeypatch, stand_in_src_repo):
    class _Failed:
        returncode, stdout, stderr = 128, "", "fatal: not a git repository"

    monkeypatch.setattr(pg.subprocess, "run", lambda *a, **k: _Failed())
    with pytest.raises(RuntimeError, match="status"):
        pg._untracked_code(str(stand_in_src_repo))


def test_g_the_one_check_is_public_and_raises_for_either_reader(monkeypatch, stand_in_src_repo):
    """The check a member run's code check can call: it raises on a tracked change or a loose src/ file."""
    root = str(stand_in_src_repo)
    head = _git(root, "rev-parse", "HEAD").strip()
    assert pg.check_code_is_commit(head, root) is None
    (stand_in_src_repo / "src" / "pkgx" / "stream.pyc").write_bytes(b"\x00sourceless\n")   # ignored, beside it
    with pytest.raises(RuntimeError, match=r"refused: 1 untracked or ignored file\(s\) under src/.*stream\.pyc"):
        pg.check_code_is_commit(head, root)
    (stand_in_src_repo / "src" / "pkgx" / "stream.pyc").unlink()
    (stand_in_src_repo / "src" / "pkgx" / "stream.py").write_bytes(b"SEED = 2\n")
    with pytest.raises(RuntimeError, match=r"refused: 1 tracked file\(s\) differ from the commit"):
        pg.check_code_is_commit(head, root)
