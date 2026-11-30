"""Session split against a line-by-line port of DeepMove's sparse_traces.py, on generated data."""
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from conftest import checkins, grid_traces
from mobsys1.sessions import day_sessions, deepmove_sessions, resolve, session_stats, split_records

DEEPMOVE = dict(trace_min=10, global_visit=10, hour_gap=72, min_gap=10, session_min=5, session_max=10,
                sessions_min=5, train_split=0.8)
PARAM_SETS = [
    DEEPMOVE,
    dict(DEEPMOVE, session_min=2, sessions_min=2),                     # DeepMove class defaults
    dict(trace_min=3, global_visit=2, hour_gap=24, min_gap=30, session_min=3, session_max=6,
         sessions_min=3, train_split=0.7),
    dict(trace_min=0, global_visit=0, hour_gap=6, min_gap=0, session_min=1, session_max=3,
         sessions_min=1, train_split=0.5),
]
pid = lambda p: f"tm{p['trace_min']}_hg{p['hour_gap']}_sm{p['session_max']}_ss{p['sessions_min']}"  # noqa: E731


def deepmove_reference(df: pd.DataFrame, p: dict, order: str = "time") -> dict:
    """Port of DataFoursquare.filter_users_by_length and the split of prepare_neural_data."""
    df = df.sort_values(["user_id", "row" if order == "file" else "ts_utc"], kind="mergesort")
    data, venues = {}, {}
    for uid, poi, t in zip(df.user_id, df.loc_id, df.ts_utc):
        data.setdefault(uid, []).append([poi, int(round(t * 3600))])
        venues[poi] = venues.get(poi, 0) + 1
    users = [x for x in data if len(data[x]) > p["trace_min"]]
    popular = {x for x in venues if venues[x] > p["global_visit"]}
    out = {}
    for uid in users:
        info = data[uid]
        topk1 = [x[0] for x in Counter([x[0] for x in info]).most_common() if x[1] > 1]
        sessions, last_tid = {}, None
        for i, record in enumerate(info):
            poi, tid = record
            sid = len(sessions)
            if poi not in popular and poi not in topk1:
                continue
            if i == 0 or len(sessions) == 0:
                sessions[sid] = [record]
            elif (tid - last_tid) / 3600 > p["hour_gap"] or len(sessions[sid - 1]) > p["session_max"]:
                sessions[sid] = [record]
            elif (tid - last_tid) / 60 > p["min_gap"]:
                sessions[sid - 1].append(record)
            last_tid = tid
        kept = [s for s in sessions.values() if len(s) >= p["session_min"]]
        if len(kept) >= p["sessions_min"]:
            k = int(np.floor(p["train_split"] * len(kept)))
            out[uid] = {"train": [[r[0] for r in s] for s in kept[:k]], "test": [[r[0] for r in s] for s in kept[k:]]}
    return out


def as_dict(s: pd.DataFrame) -> dict:
    out = {}
    for (u, part, _), g in s.groupby(["user_id", "split", "session"], sort=True):
        out.setdefault(u, {"train": [], "test": []})[part].append(g["loc_id"].tolist())
    return out


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("p", PARAM_SETS, ids=pid)
@pytest.mark.parametrize("order,shuffle", [("time", False), ("time", True), ("file", True)])
def test_matches_deepmove_reference(seed, p, order, shuffle):
    df = checkins(seed, shuffle=shuffle)
    assert as_dict(deepmove_sessions(df, {**p, "order": order})) == deepmove_reference(df, p, order)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("p", PARAM_SETS, ids=pid)
def test_session_invariants(seed, p):
    s = deepmove_sessions(checkins(seed), p)
    if s.empty:
        return
    sizes = s.groupby(["user_id", "session"]).size()
    assert sizes.min() >= p["session_min"]
    assert sizes.max() <= p["session_max"] + 1          # DeepMove closes a session once it exceeds the max
    for _, g in s.groupby("user_id"):
        n = g["session"].nunique()
        n_train = g.loc[g.split == "train", "session"].nunique()
        assert n >= p["sessions_min"] and n_train == math.floor(p["train_split"] * n)
        if 0 < n_train < n:
            assert g.loc[g.split == "train", "ts_utc"].max() <= g.loc[g.split == "test", "ts_utc"].min()
    st = session_stats(s)
    assert st["train_sessions"] + st["test_sessions"] == len(sizes)
    assert st["train_targets"] + st["test_targets"] == len(s) - len(sizes)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("frac", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("merge", [True, False])
def test_day_sessions(seed, frac, merge):
    df = grid_traces(seed)
    s = day_sessions(df, {"history_frac": frac, "merge_stays": merge})
    days = np.sort(df["day"].unique())
    cut = days[math.floor(frac * len(days))]
    assert ((s.split == "train") == (s.day < cut)).all()
    assert (s.session == s.day).all()
    for _, g in s.groupby("user_id"):
        assert set(g.split) == {"train", "test"}         # users on both sides only
    if merge:
        same = s.user_id.eq(s.user_id.shift()) & s.day.eq(s.day.shift()) & s.loc_id.eq(s.loc_id.shift())
        assert not same.any()
    else:
        assert len(s) == df.user_id.isin(set(s.user_id)).sum()


@pytest.mark.parametrize("override", [{}, {"train_split": 0.5}, {"session_min": 2, "sessions_min": 2}])
def test_presets(override):
    presets = {"dm": {**DEEPMOVE, "order": "time"}}
    split = resolve({"type": "sessions", "preset": "dm", **override}, presets)
    assert all(split[k] == {**DEEPMOVE, **override}[k] for k in DEEPMOVE)
    df = checkins(3)
    pd.testing.assert_frame_equal(split_records(df, {"type": "sessions", "preset": "dm", **override}, presets),
                                  deepmove_sessions(df, split))
    with pytest.raises(KeyError):
        resolve({"type": "sessions", "preset": "nope"}, presets)
    with pytest.raises(ValueError):
        split_records(df, {"type": "nope"})
