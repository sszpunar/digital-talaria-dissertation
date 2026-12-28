"""
run_stores.py
-------------
Digital Talaria - the stores a run reads.

When the arms run on a confirmatory member, no driver splits its store, or draws validation runners or the
behavior pick from it; each arm trains on the study cohort's training runners, as in the study run,
and the confirmatory runners are simulated and scored only.

One object, RunStores, built in two ways only (its constructor takes a private key):

  RunStores.study(path=None)
      The study store S, split as every driver splits it (the same load_profiles, the same
      build_training_split, the same lists in the same order). Training-side reads and the 20 weeks both read S.

  RunStores.confirmatory(member, store_dir, *, world, central_optimum_au_per_day, ...)
      Training side from S, exactly as a study run (split, training logs, behavior pick, held-out runners, input
      ranges, normalization, graph pool, pretraining); the 20 weeks and the scoring on every runner of the member's
      store C, in store order, inside runner_physiology.cohort_streams(the seed C's record names). It refuses, before
      anything is built, unless nine conditions hold, and it permanently refuses a reference rung.

Every driver takes one in prepare(stores=None); None is RunStores.study(), so a caller that passes nothing behaves as
before. The driver keeps it as `_stores`; its week loop runs inside `weeks(driver)`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

from src.data_gen import evaluation_ranges as ER
from src.data_gen import profile_generator as pg
from src.data_gen.profile_loader import load_profiles
from src.simulation import training_split

_KEY = object()   # the private key: no combination but the two constructors' can be built

STUDY = "study"
CONFIRMATORY = "confirmatory"

# On: both identity blocks (and the training fingerprint) are written into the race-day and panel manifests and
# meta.json of every run, a study run's included. Off: they are written on a confirmatory run only, and
# estimand.load_member then refuses every member whose confirmatory files name a training store its study files do
# not ("different training stores"). The off-state is tested in tests/test_study_store_blocks.py and
# tests/test_run_stores.py.
RECORD_STUDY_STORE_BLOCKS = True


class RunStoresRefused(ValueError):
    """A confirmatory run whose stores do not meet the confirmatory conditions, or a read that would mix them."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ids_sha256(ids: Sequence[str]) -> str:
    return _sha256(json.dumps(list(ids)).encode())


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read_record(store_dir: str) -> dict:
    path = os.path.join(store_dir, pg.PROVENANCE_FILENAME)
    try:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError) as exc:
        raise RunStoresRefused(f"refused: the store's provenance record {path} could not be read ({exc})") from exc
    if not isinstance(record, dict):
        raise RunStoresRefused(f"refused: {path} is not a provenance record")
    return record


def _store_identity(profiles_path: str) -> Dict[str, object]:
    """The store's path, its profiles.json sha256, and the hash its provenance.json records (None if unread)."""
    with open(profiles_path, "rb") as f:
        raw = f.read()
    recorded = None
    try:
        with open(os.path.join(os.path.dirname(profiles_path), pg.PROVENANCE_FILENAME), encoding="utf-8") as f:
            recorded = json.load(f)["outputs_sha256"]["profiles.json"]
    except (OSError, ValueError, KeyError, TypeError):
        recorded = None
    return {"path": os.path.normpath(profiles_path).replace("\\", "/"),
            "profiles_json_sha256": _sha256(raw),
            "recorded_profiles_json_sha256": recorded}


def src_differs_from_commit(commit: str, root: Optional[str] = None) -> List[str]:
    """
    The reasons the running tree's src/ is not src/ at `commit`, or [] if it is. Refuses unless
    the commit exists, src/ in the working tree equals src/ in that commit for every tracked file, and no tracked
    file under src/ has a change, staged or not. The tracked-change reader is scoped to src/: commits outside src/ move
    HEAD after generation without changing the code, so they do not refuse a member. An untracked or ignored file
    under src/ (but __pycache__/) refuses too (profile_generator._untracked_code). Raises if git cannot be
    read.
    """
    root = _repo_root() if root is None else root

    def git(*args: str) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(["git", "--no-optional-locks", *args], cwd=root, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", check=False)
        except OSError as exc:
            raise RunStoresRefused(f"refused: git could not be run ({exc}); the code cannot be checked") from exc

    problems: List[str] = []
    if not isinstance(commit, str) or not commit:
        return [f"the store records no commit ({commit!r})"]
    if git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}").returncode != 0:
        return [f"the store's recorded commit {commit} is not in this repository"]
    diff = git("diff", "--name-only", commit, "--", "src")
    if diff.returncode != 0:
        raise RunStoresRefused(f"refused: git diff could not be read (exit {diff.returncode}: {diff.stderr.strip()})")
    changed = [line for line in diff.stdout.splitlines() if line.strip()]
    if changed:
        problems.append(f"{len(changed)} file(s) under src/ differ from src/ at {commit}: {changed[:10]}")
    status = git("status", "--porcelain=v1", "--untracked-files=no", "--", "src")
    if status.returncode != 0:
        raise RunStoresRefused(f"refused: git status could not be read (exit {status.returncode})")
    dirty = [line[3:] for line in status.stdout.splitlines() if line.strip()]
    if dirty:
        problems.append(f"{len(dirty)} tracked file(s) under src/ have changes: {dirty[:10]}")
    # An untracked or ignored file under src/ could be imported in place of the commit's code, so
    # src/ is not src/ at the commit; profile_generator._untracked_code is the reader,
    # already scoped to src/
    try:
        loose = pg._untracked_code(root)
    except RuntimeError as exc:
        raise RunStoresRefused(f"refused: {exc}") from exc
    if loose:
        problems.append(f"{len(loose)} untracked or ignored file(s) under src/ could be imported in place of the "
                        f"commit's code: {loose[:10]}")
    return problems


class RunStores:
    """The study store S and the store the weeks run, built by RunStores.study() or RunStores.confirmatory() only."""

    __slots__ = ("cohort", "member", "_study_profiles", "_training", "_simulation", "streams_seed",
                 "training_store", "simulation_store", "study_path", "is_default", "_state")

    def __init__(self, key: object, **fields: object) -> None:
        if key is not _KEY:
            raise TypeError("RunStores is built by RunStores.study() or RunStores.confirmatory() only")
        for name in self.__slots__:
            object.__setattr__(self, name, fields[name])

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("RunStores is frozen")

    # -- what the drivers read ------------------------------------------------

    @property
    def study_profiles(self) -> list:
        """S, every runner, in store order (training-side reads only, as every driver's profiles were)."""
        return list(self._study_profiles)

    @property
    def training(self) -> list:
        """S's training runners, in split order."""
        return list(self._training)

    @property
    def simulation(self) -> list:
        """The runners the weeks run: S's split simulation half in split order (study), or every runner of C in
        store order (confirmatory)."""
        return list(self._simulation)

    # -- the two constructors -------------------------------------------------

    @classmethod
    def study(cls, path: Optional[str] = None) -> "RunStores":
        """The study run: S loaded and split exactly as each driver did (path None: the loader's default)."""
        profiles = load_profiles() if path is None else load_profiles(path)
        training, simulation = training_split.build_training_split(profiles)
        from src.data_gen import profile_loader
        where = profile_loader._DEFAULT_PROFILES_PATH if path is None else path
        identity = _store_identity(where)
        tr_ids = [p.runner_id for p in training]
        sim_ids = [p.runner_id for p in simulation]
        training_store = dict(identity, split_sha256=_ids_sha256_pair(tr_ids, sim_ids),
                              training_ids_sha256=_ids_sha256(tr_ids))
        simulation_store = dict({"cohort": STUDY}, **identity, evaluation_ids_sha256=_ids_sha256(sim_ids))
        return cls(_KEY, cohort=STUDY, member=None, _study_profiles=tuple(profiles), _training=tuple(training),
                   _simulation=tuple(simulation), streams_seed=None, training_store=training_store,
                   simulation_store=simulation_store, study_path=where, is_default=path is None,
                   _state={"weeks_in_streams": False})

    @classmethod
    def confirmatory(cls, member: str, store_dir: str, *, world: object, central_optimum_au_per_day: float,
                     study_path: Optional[str] = None, test_only_override: Optional[object] = None,
                     rung: Optional[str] = None, code_root: Optional[str] = None) -> "RunStores":
        """A confirmatory run of `member` on the store generate_confirmatory_member wrote into store_dir. Refuses
        unless every one of the nine conditions holds, and refuses any reference rung."""
        from src.evaluation import estimand as E
        from src.simulation import run_world

        if rung is not None:
            raise RunStoresRefused(
                f"refused: reference rung {rung!r} on a confirmatory run. The reference rungs run on the study "
                f"cohort's 300-runner subsample only; a confirmatory run refuses a rung permanently")
        if test_only_override is not None and test_only_override is not pg.TEST_ONLY_OVERRIDE:
            raise TypeError("test_only_override takes profile_generator.TEST_ONLY_OVERRIDE only")
        override = test_only_override is not None
        record = _read_record(store_dir)
        conf = record.get("confirmatory")
        if not isinstance(conf, dict):
            raise RunStoresRefused(f"refused: {store_dir}'s record is not a confirmatory member's (no 'confirmatory')")
        # 1. the record names this member
        if member not in pg.CONFIRMATORY_MEMBERS or conf.get("member") != member:
            raise RunStoresRefused(f"refused (1): the store's record names member {conf.get('member')!r}, "
                                   f"not {member!r}")
        # 2. the run's world and C are the member's
        m_world, m_c = E.member_world_and_c(member)
        if (run_world.World(world).value, float(central_optimum_au_per_day)) != (m_world, m_c):
            raise RunStoresRefused(f"refused (2): the run's world {run_world.World(world).value} and C "
                                   f"{float(central_optimum_au_per_day)!r} are not member {member}'s "
                                   f"({m_world}, {m_c!r})")
        # 3. the store's bytes are the record's
        cpath = os.path.join(store_dir, "profiles.json")
        identity = _store_identity(cpath)
        recorded = (record.get("outputs_sha256") or {}).get("profiles.json")
        if identity["profiles_json_sha256"] != recorded:
            raise RunStoresRefused(f"refused (3): sha256(profiles.json) {identity['profiles_json_sha256']} is not the "
                                   f"record's outputs_sha256 {recorded}")
        profiles_c = load_profiles(cpath)
        # 4. n is the record's and CONFIRMATORY_SIZE (not COHORT_SIZE: both are 3,000, and the check does not rest on it)
        if not (len(profiles_c) == conf.get("n") == pg.CONFIRMATORY_SIZE):
            raise RunStoresRefused(f"refused (4): the store holds {len(profiles_c)} runners, the record's n is "
                                   f"{conf.get('n')!r}, and CONFIRMATORY_SIZE is {pg.CONFIRMATORY_SIZE}")
        # 5. every runner is in the filed range, or in a stand-in range registered through the override
        def admitted(rid: str) -> bool:
            index = pg.runner_index(rid)
            if index is None:
                return False
            return pg.in_confirmatory_range(index) or (override and ER.in_stand_in_range(index))
        outside = [p.runner_id for p in profiles_c if not admitted(p.runner_id)]
        if outside:
            raise RunStoresRefused(f"refused (5): {len(outside)} runner(s) are in neither the filed confirmatory range "
                                   f"nor a registered stand-in range, first {outside[:3]}")
        # 6. the seed is the filed one, or a stand-in seed under the override
        seed = conf.get("seed")
        if not (seed == pg.CONFIRMATORY_SEED or (override and isinstance(seed, int) and not isinstance(seed, bool)
                                                 and seed != pg.CONFIRMATORY_SEED)):
            raise RunStoresRefused(f"refused (6): the record's seed {seed!r} is not CONFIRMATORY_SEED, and no "
                                   f"stand-in seed is admitted without the test-only override")
        # 7. the record's override flag is False unless the override is passed
        if conf.get("test_only_override") is not False and not override:
            raise RunStoresRefused(f"refused (7): the record's test_only_override is "
                                   f"{conf.get('test_only_override')!r}; it must be False unless the override is "
                                   f"passed")
        study = cls.study(study_path)
        # 8. no runner of C is in S
        s_ids = {p.runner_id for p in study._study_profiles}
        shared = sorted(p.runner_id for p in profiles_c if p.runner_id in s_ids)
        if shared:
            raise RunStoresRefused(f"refused (8): {len(shared)} runner(s) of the member's store are in the study store, "
                                   f"first {shared[:3]}")
        # 9. the code: src/ is src/ at the store's recorded commit
        problems = src_differs_from_commit(record.get("commit"), code_root)
        if problems:
            raise RunStoresRefused("refused (9): the running code is not the store's recorded commit's src/"
                                   ": " + "; ".join(problems))
        simulation_store = dict({"cohort": CONFIRMATORY}, **identity, member=member,
                                member_number=conf.get("member_number"), commit=record.get("commit"), seed=seed,
                                first_index=conf.get("first_index"), n=conf.get("n"),
                                test_only_override=conf.get("test_only_override"))
        return cls(_KEY, cohort=CONFIRMATORY, member=member, _study_profiles=study._study_profiles,
                   _training=study._training, _simulation=tuple(profiles_c), streams_seed=int(seed),
                   training_store=dict(study.training_store), simulation_store=simulation_store,
                   study_path=study.study_path, is_default=False, _state={"weeks_in_streams": False})

    # -- the weeks ------------------------------------------------------------

    @contextmanager
    def simulation_streams(self) -> Iterator[None]:
        """The block every driver's week loop runs inside: runner_physiology.cohort_streams(the member's seed) on a
        confirmatory run, nothing on a study run. A training-side draw on a study runner inside it is refused
        (profile_generator.check_cohort_draw, for the filed member). The training side runs outside it."""
        if self.cohort == STUDY:
            yield
            return
        from src.simulation import runner_physiology
        with runner_physiology.cohort_streams(self.streams_seed):
            yield
        self._state["weeks_in_streams"] = True

    def take_weeks_in_streams(self) -> bool:
        """Whether the last week loop ran, to its end, inside simulation_streams(); reading it clears it, so each
        confirmatory write needs a week loop of its own inside the streams (confirmatory runs only)."""
        ran = bool(self._state["weeks_in_streams"])
        self._state["weeks_in_streams"] = False
        return ran

    def records_blocks(self) -> bool:
        """Whether this run's manifests and meta.json carry the identity blocks (RECORD_STUDY_STORE_BLOCKS)."""
        return self.cohort == CONFIRMATORY or RECORD_STUDY_STORE_BLOCKS

    def verify_simulation_store(self) -> List[str]:
        """The matrix's re-check: on a confirmatory run, C's profiles.json read again from disk equals
        the sha256 its record names and this object recorded, and its ids in store order are returned; on a study run,
        the simulated runners' ids. Raises RunStoresRefused on a mismatch."""
        if self.cohort == STUDY:
            return [p.runner_id for p in self._simulation]
        path = self.simulation_store["path"]
        identity = _store_identity(path)
        for key in ("profiles_json_sha256", "recorded_profiles_json_sha256"):
            if identity[key] != self.simulation_store[key]:
                raise RunStoresRefused(f"refused: the member's store {path} has changed since the run began ({key} "
                                       f"{identity[key]}, recorded {self.simulation_store[key]})")
        if identity["profiles_json_sha256"] != identity["recorded_profiles_json_sha256"]:
            raise RunStoresRefused(f"refused: {path} is not the bytes its record names")
        ids = [p.runner_id for p in load_profiles(path)]
        if ids != [p.runner_id for p in self._simulation]:
            raise RunStoresRefused(f"refused: {path}'s runners are not the ones the run loaded")
        return ids

    def bind_evaluator(self) -> None:
        """The evaluator's profile index, set from the runners the weeks ran; never called at the default."""
        if self.is_default:
            return
        from src.evaluation import evaluator
        evaluator.set_profile_index(self.simulation)

    def split_log_line(self) -> Optional[str]:
        """The split log's header line on a confirmatory run (none on a study run, so its bytes are unchanged). It
        holds no "Simulation runners", the TFN variants' split-log reader's section marker."""
        if self.cohort == STUDY:
            return None
        return (f"Cohort: confirmatory, member {self.member}; the training section is the study store's split, the "
                f"simulated section the member's store, in store order")

    def manifest_blocks(self) -> Dict[str, Mapping[str, object]]:
        """The two identity blocks the race-day and panel manifests and meta.json carry."""
        return {"training_store": dict(self.training_store), "simulation_store": dict(self.simulation_store)}

    def require_cohort(self, cohort: Optional[str], where: str) -> None:
        """Refuse a write whose runners' cohort (race_day_record.cohort_of) is not this run's."""
        if cohort != self.cohort:
            raise RunStoresRefused(f"refused: {where}: the runners are of cohort {cohort!r}, the run's stores are "
                                   f"{self.cohort!r}")


def _ids_sha256_pair(training_ids: Sequence[str], simulation_ids: Sequence[str]) -> str:
    """The split's sha256 in replicate_matrix.FROZEN["split"]'s form."""
    return _sha256(json.dumps([list(training_ids), list(simulation_ids)]).encode())


def of(driver: object) -> Optional[RunStores]:
    """The stores a driver's prepare() kept, or None (a driver built without prepare, as the tests build them)."""
    return getattr(driver, "_stores", None)


def stores_kw(driver: object) -> dict:
    """The keyword a callee takes: {} with no stores, so a study run calls it with no stores argument,
    else {"stores": the driver's stores}."""
    stores = of(driver)
    return {} if stores is None else {"stores": stores}


def prepare_stores(driver: object, stores: Optional[RunStores]) -> Optional[RunStores]:
    """What every driver's prepare(stores=None) does first; the driver keeps the result as `_stores`. None stays None
    on a study run (the driver then loads and splits S through its own names: study_split), unless
    RECORD_STUDY_STORE_BLOCKS is on, when it is RunStores.study() so the blocks can be recorded."""
    if stores is None and RECORD_STUDY_STORE_BLOCKS:
        stores = RunStores.study()
    if stores is not None and not isinstance(stores, RunStores):
        raise TypeError("stores is a RunStores (RunStores.study() or RunStores.confirmatory())")
    setattr(driver, "_stores", stores)
    return stores


def study_split(stores: Optional[RunStores], load_profiles, build_training_split) -> tuple:
    """(profiles, training, simulation) for a driver's prepare: with no stores, the driver's own load_profiles() and
    build_training_split(profiles), called through the driver's names (so a seam on them still
    reaches the study path); else the stores' S and its split, and the run's simulation store."""
    if stores is None:
        profiles = load_profiles()
        training, simulation = build_training_split(profiles)
        return profiles, training, simulation
    return stores.study_profiles, stores.training, stores.simulation


def mark_split_log(stores: Optional[RunStores], path: str) -> None:
    """Put the split log's cohort line first on a confirmatory run; nothing on a study run."""
    line = None if stores is None else stores.split_log_line()
    if line is None:
        return
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(line + "\n" + text)


def attach_scored(recommender: object, profiles: Sequence) -> None:
    """After training, register the scored runners a TFN recommender has not registered (train
    registers its pool only). Add-only; the recommender's attach refuses a pool runner or a runner attached twice. A
    recommender with no attach, or never trained (a test's stub), is left as it is."""
    ready = getattr(recommender, "attach_ready", None)
    if ready is None or not ready():
        return
    todo = [p for p in profiles if not recommender.is_registered(p.runner_id)]
    if todo:
        recommender.attach(todo)


@contextmanager
def weeks(driver: object) -> Iterator[None]:
    """The driver's week loop: inside its stores' simulation_streams(), then the evaluator's index is set from the
    runners the weeks ran (not at the default). Nothing, for a driver with no stores."""
    stores = of(driver)
    if stores is None:
        yield
        return
    with stores.simulation_streams():
        yield
    stores.bind_evaluator()
