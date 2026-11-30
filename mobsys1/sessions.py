"""Session extraction and per-user train/test split.

Two session types, chosen per source by `split.type`:

`sessions` follows DeepMove (Feng et al., WWW 2018, codes/sparse_traces.py). The keys keep
DeepMove's names and its strict or non-strict comparisons, so the `deepmove` preset
reproduces that script:

  trace_min     keep users with more than `trace_min` records (strict)
  global_visit  keep a record only if its venue has more than `global_visit` check-ins in the
                whole file (strict) or the user visited that venue more than once
  hour_gap      start a new session when the gap to the previous kept record exceeds this (hours)
  session_max   ... or when the current session already has more than `session_max` records
  min_gap       a record at most `min_gap` minutes after the previous one is dropped. It still
                becomes the reference time for the next gap, as in DeepMove
  session_min   keep sessions with at least `session_min` records
  sessions_min  keep users with at least `sessions_min` such sessions
  train_split   per user, the first floor(train_split * n_sessions) sessions are training
  order         time = records in UTC order per user (stable), file = raw file order

`day_sessions` makes one session per user-day, for traces without check-ins:

  history_frac  the first floor(history_frac * n_days) calendar days of the dataset are
                training, the rest test (days counted over all users)
  merge_stays   inside a day, drop a record at the same place as the previous one, so each
                kept record is an arrival (a move)

Both return the kept records with `session` (per-user index, chronological) and
`split` (train or test).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

DEEPMOVE_KEYS = ("trace_min", "global_visit", "hour_gap", "min_gap", "session_min", "session_max",
                 "sessions_min", "train_split")


def _clock(df: pd.DataFrame) -> str:
    return "ts_utc" if "ts_utc" in df else "ts"


def user_sessions(secs: np.ndarray, keep: np.ndarray, p: dict) -> list[list[int]]:
    """One user's sessions as lists of record positions (before the session_min filter)."""
    sessions: list[list[int]] = []
    last = None
    for i in range(len(secs)):
        if not keep[i]:
            continue                       # filtered venue: the reference time is not updated
        if not sessions:
            sessions.append([i])
        else:
            gap = secs[i] - last
            if gap / 3600 > p["hour_gap"] or len(sessions[-1]) > p["session_max"]:
                sessions.append([i])
            elif gap / 60 > p["min_gap"]:
                sessions[-1].append(i)
        last = secs[i]
    return sessions


def deepmove_sessions(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    p = {k: params[k] for k in DEEPMOVE_KEYS}
    order = params.get("order", "time")
    if order not in ("time", "file"):
        raise ValueError(f"unknown session order '{order}' (time | file)")
    key = "row" if order == "file" and "row" in df else _clock(df)
    df = df.sort_values(["user_id", key], kind="mergesort").reset_index(drop=True)
    venue_n = df["loc_id"].value_counts()
    popular = set(venue_n.index[venue_n.to_numpy() > p["global_visit"]])
    secs = np.round(df[_clock(df)].to_numpy(dtype=float) * 3600.0).astype(np.int64)
    users = df["user_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    idx, sess_ids, split = [], [], []
    for a, b in zip(starts, list(starts[1:]) + [len(df)]):
        if b - a <= p["trace_min"]:
            continue
        locs = df["loc_id"].iloc[a:b].tolist()
        repeat = {loc for loc, c in Counter(locs).items() if c > 1}
        keep = np.array([loc in popular or loc in repeat for loc in locs])
        sess = [s for s in user_sessions(secs[a:b], keep, p) if len(s) >= p["session_min"]]
        if len(sess) < p["sessions_min"]:
            continue
        n_train = int(math.floor(p["train_split"] * len(sess)))
        for j, s in enumerate(sess):
            idx.extend(a + i for i in s)
            sess_ids.extend([j] * len(s))
            split.extend(["train" if j < n_train else "test"] * len(s))
    out = df.iloc[idx].reset_index(drop=True)
    out["session"] = np.asarray(sess_ids, dtype=int)
    out["split"] = np.asarray(split, dtype=object)
    return out


def day_sessions(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    frac = float(params["history_frac"])
    df = df.sort_values(["user_id", _clock(df)], kind="mergesort").reset_index(drop=True)
    if params.get("merge_stays"):
        same = (df["user_id"].eq(df["user_id"].shift()) & df["day"].eq(df["day"].shift())
                & df["loc_id"].eq(df["loc_id"].shift()))
        df = df[~same].reset_index(drop=True)
    days = np.sort(df["day"].unique())
    cut = int(math.floor(frac * len(days)))
    if not 0 < cut < len(days):
        raise ValueError(f"history_frac={frac} leaves no training or no test day ({len(days)} days)")
    train = df["day"] < days[cut]
    users = set(df.loc[train, "user_id"]) & set(df.loc[~train, "user_id"])
    out = df[df["user_id"].isin(users)].reset_index(drop=True)
    out["session"] = out["day"].astype(int)
    out["split"] = np.where(out["day"] < days[cut], "train", "test").astype(object)
    return out


SPLITS = {"sessions": deepmove_sessions, "day_sessions": day_sessions}


def resolve(split: dict, presets: dict | None) -> dict:
    """Expand `preset: <name>` from `session_presets`. Explicit keys win."""
    name = split.get("preset")
    if not name:
        return dict(split)
    if name not in (presets or {}):
        raise KeyError(f"unknown session preset '{name}' (known: {list(presets or {})})")
    return {**presets[name], **{k: v for k, v in split.items() if k != "preset"}}


def split_records(df: pd.DataFrame, split: dict, presets: dict | None = None) -> pd.DataFrame:
    """Kept records of a source with `session` and `split`, in (user, clock) order."""
    s = resolve(split, presets)
    if s["type"] not in SPLITS:
        raise ValueError(f"unknown split type '{s['type']}' (known: {list(SPLITS)})")
    return SPLITS[s["type"]](df, s)


def session_stats(s: pd.DataFrame) -> dict:
    """Users, locations, sessions, records and next-location targets per split."""
    sizes = s.groupby(["split", "user_id", "session"]).size()
    out = {"users": int(s["user_id"].nunique()), "locations": int(s["loc_id"].nunique())}
    for part in ("train", "test"):
        sz = sizes.loc[part] if part in sizes.index.get_level_values(0) else sizes.iloc[:0]
        out[f"{part}_sessions"] = int(len(sz))
        out[f"{part}_records"] = int(sz.sum())
        out[f"{part}_targets"] = int((sz - 1).sum())
    out["session_len_mean"] = round(float(sizes.mean()), 3)
    return out
