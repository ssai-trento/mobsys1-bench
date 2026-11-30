"""Decision points: which test records are targets, and the id each decision carries.

A user's sequence is every kept record (training and test) in clock order. A target is a
test record whose session has at least one earlier record. With `targets: last` only the
last record of each test session is a target, so there is one decision per session. The
decision's id is `<task>:<source>:<user>:<position in the sequence>`, which is the `id`
column of the benchmark files on the Hub.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

TARGETS = ("last", "all")


def sequences(records: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    """(user, the user's records in clock order with `is_test`), users in sorted order."""
    clock = "ts_utc" if "ts_utc" in records else "ts"
    df = records.assign(is_test=records["split"].eq("test"))
    df = df.sort_values(["user_id", clock, "is_test"], kind="mergesort")
    for u, g in df.groupby("user_id", sort=True):
        yield str(u), g.reset_index(drop=True)


def target_positions(seq: pd.DataFrame, targets: str = "last") -> np.ndarray:
    """Positions of the targets in one user's sequence."""
    if targets not in TARGETS:
        raise ValueError(f"targets must be one of {TARGETS}, got '{targets}'")
    sess = seq["session"].to_numpy()
    idx = np.flatnonzero(seq["is_test"].to_numpy())
    idx = idx[idx >= 1]
    idx = idx[sess[idx] == sess[idx - 1]]
    if targets == "last":
        nxt = np.r_[sess[1:], -1]
        idx = idx[nxt[idx] != sess[idx]]
    return idx


def decision_id(task: str, source: str, user: str, pos: int) -> str:
    return f"{task}:{source}:{user}:{pos}"


def decision_table(task: str, source: str, records: pd.DataFrame, targets: str = "last") -> pd.DataFrame:
    """One row per decision: id, user, position, target place and the place before it."""
    rows = []
    for u, seq in sequences(records):
        locs = seq["loc_id"].to_numpy()
        for p in target_positions(seq, targets):
            rows.append({"id": decision_id(task, source, u, int(p)), "source": source, "user_id": u,
                         "pos": int(p), "session": int(seq["session"].iat[p]),
                         "current_loc": locs[p - 1], "target_loc": locs[p]})
    return pd.DataFrame(rows)
