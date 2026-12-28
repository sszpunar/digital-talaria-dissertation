"""
output_reuse.py
---------------
Digital Talaria – re-evaluating existing evaluation logs, by request only

run() simulates. Re-evaluating the logs already on
disk, without simulating, stays available to a caller who asks for it, and
only to one who asks:

  - only the literal True selects it; any value but True or False is a
    TypeError, so no count, path or other value can stand in for it;
  - the argument is keyword-only in every run() that takes it;
  - when it is not asked for, nothing is read: the store, its count and its
    files are never consulted on the default path, so no state on disk can
    select the reuse;
  - when it is asked for it is checked, not trusted: together with
    force_restart, or on a store not holding exactly the expected entries,
    it is refused (ValueError) and nothing is evaluated or cleared.

The four TFN-family arms call this one function, so they share one rule.
"""

from __future__ import annotations


def reevaluation_requested(reevaluate_existing_logs, force_restart: bool, store,
                           expected: int, label: str) -> bool:
    """
    True if the caller asked to re-evaluate the existing evaluation logs and
    the store holds exactly the expected entries; False if not asked. Raises
    rather than guess for anything else.
    """
    if reevaluate_existing_logs is not True and reevaluate_existing_logs is not False:
        raise TypeError(
            f"[{label}] reevaluate_existing_logs must be True or False, not "
            f"{reevaluate_existing_logs!r}."
        )
    if not reevaluate_existing_logs:
        return False                                    # nothing on disk is read
    if force_restart:
        raise ValueError(
            f"[{label}] reevaluate_existing_logs=True and force_restart=True "
            "contradict each other: nothing cleared, nothing evaluated."
        )
    found = sum(len(v) for v in store.load_all_runners().values())
    if found != expected:
        raise ValueError(
            f"[{label}] asked to re-evaluate the existing logs, but {store.log_dir} "
            f"holds {found} entries, not the {expected} entries a complete simulation "
            "writes: nothing evaluated."
        )
    print(f"  [{label}] Re-evaluating the {found} existing log entries, as asked -- not simulating.")
    return True
