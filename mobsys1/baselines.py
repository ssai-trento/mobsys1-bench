"""Untrained baselines on the original next-location task.

For every decision a baseline scores every location of the source: the places of the
training split (all users) plus the places this user visited later, before the target. A
target outside this vocabulary has never been observed and counts as a miss. Locations
with equal scores are ordered at random, and the metrics are their expected value over
that order.

What a baseline knows about the user is everything observed before the target: the
training split plus the user's earlier test records. Popularity uses the training split
of all users only.

Features of a location ℓ at a decision (current place c, query hour h):
  user_visits                    the user's visits to ℓ
  user_visits_at_hour            visits to ℓ within +/- `hour_window` hour bins of h
  user_transitions_from_current  times the user went from c directly to ℓ
  hours_since_last_visit         hours since the last visit to ℓ (NaN if never visited)
  distance_km                    distance from c
  global_pop_at_hour             share (per mille) of all training visits at h that go to ℓ
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

from mobsys1.decisions import decision_id, sequences, target_positions

EARTH_R_KM = 6371.0088
TOP_K = (1, 5, 10)
Arr = np.ndarray


def hour_bin(hour, n_bins: int):
    return (np.asarray(hour) * n_bins / 24.0).astype(int).clip(0, n_bins - 1)


def distance_km(x1, y1, x2, y2, track: str, cell_km: float = 1.0) -> Arr:
    """Haversine (x = lon, y = lat) for semantic sources, euclidean * cell_km for grids."""
    if track == "semantic":
        lon1, lat1, lon2, lat2 = map(np.radians, (x1, y1, x2, y2))
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.hypot(np.asarray(x2) - x1, np.asarray(y2) - y1) * cell_km


# ------------------------------------------------------------------------------ state
class Places:
    """Locations of the training split (all users): coordinates and popularity by hour."""

    def __init__(self, train: pd.DataFrame, track: str, cell_km: float, hour_bins: int):
        first = train.groupby("loc_id", sort=True)[["x", "y"]].first()
        idx = pd.Index(first.index)
        self.ids = idx.to_numpy().astype(str)
        self.index = {l: i for i, l in enumerate(self.ids.tolist())}
        self.x, self.y = first["x"].to_numpy(float), first["y"].to_numpy(float)
        self.track, self.cell_km, self.hour_bins = track, cell_km, hour_bins
        pop = np.zeros((len(idx), hour_bins), dtype=np.float32)
        np.add.at(pop, (idx.get_indexer(train["loc_id"]), hour_bin(train["hour"].to_numpy(), hour_bins)), 1.0)
        self.pop_share = np.round(1000.0 * pop / pop.sum(axis=0).clip(min=1.0), 4)

    def __len__(self) -> int:
        return len(self.ids)


class History:
    """One user's observed visits: counts, counts by hour bin, transitions and recency."""

    def __init__(self, hour_bins: int):
        self.hour_bins = hour_bins
        self.counts: dict[str, int] = {}
        self.hours: dict[str, list[int]] = {}
        self.trans: dict[str, dict[str, int]] = {}
        self.last_seen: dict[str, float] = {}
        self.coords: dict[str, tuple[float, float]] = {}
        self.last_ts, self.last_loc = -math.inf, None

    def _count(self, loc: str, x: float, y: float, ts: float, hour: float) -> None:
        self.counts[loc] = self.counts.get(loc, 0) + 1
        self.hours.setdefault(loc, [0] * self.hour_bins)[int(hour_bin(hour, self.hour_bins))] += 1
        self.last_seen[loc] = max(ts, self.last_seen.get(loc, ts))
        self.coords.setdefault(loc, (float(x), float(y)))

    def _transition(self, a: str, b: str) -> None:
        row = self.trans.setdefault(a, {})
        row[b] = row.get(b, 0) + 1

    @classmethod
    def from_training(cls, rows: pd.DataFrame, hour_bins: int) -> "History":
        """Training records in clock order. Transitions join consecutive records."""
        h = cls(hour_bins)
        prev = None
        for loc, x, y, ts, hour in rows[["loc_id", "x", "y", "ts", "hour"]].itertuples(index=False):
            h._count(loc, x, y, ts, hour)
            if prev is not None:
                h._transition(prev, loc)
            prev = loc
        if len(rows):
            h.last_ts, h.last_loc = float(rows["ts"].max()), prev
        return h

    def add(self, loc: str, x: float, y: float, ts: float, hour: float) -> None:
        """One more observed visit. The transition starts at the latest visit in local time."""
        self._count(loc, x, y, ts, hour)
        if self.last_loc is not None:
            self._transition(self.last_loc, loc)
        if ts >= self.last_ts:
            self.last_ts, self.last_loc = ts, loc


# ------------------------------------------------------------------------------ features
def features(places: Places, hist: History, cur: dict, query_hour: float, hour_window: int
             ) -> tuple[dict[str, Arr], dict[str, int]]:
    """Features of every location of the vocabulary, and the vocabulary's index."""
    extra = [l for l in hist.coords if l not in places.index]
    index = {**places.index, **{l: len(places) + i for i, l in enumerate(extra)}}
    n = len(index)
    f = {k: np.zeros(n) for k in ("user_visits", "user_visits_at_hour", "user_transitions_from_current")}
    d = distance_km(cur["x"], cur["y"], places.x, places.y, places.track, places.cell_km)
    if extra:
        xy = np.array([hist.coords[l] for l in extra], dtype=float)
        d = np.r_[d, distance_km(cur["x"], cur["y"], xy[:, 0], xy[:, 1], places.track, places.cell_km)]
    f["distance_km"] = np.round(d, 3)
    qb = int(hour_bin(query_hour, hist.hour_bins))
    f["global_pop_at_hour"] = np.r_[places.pop_share[:, qb % places.hour_bins], np.zeros(len(extra))]
    bins = [(qb + k) % hist.hour_bins for k in range(-hour_window, hour_window + 1)]
    hs = np.full(n, np.nan)
    for loc, c in hist.counts.items():
        i = index[loc]
        f["user_visits"][i] = c
        f["user_visits_at_hour"][i] = np.asarray(hist.hours[loc])[bins].sum()
        hs[i] = round(max(0.0, cur["ts"] - hist.last_seen[loc]), 2)
    for loc, c in hist.trans.get(cur["loc_id"], {}).items():
        f["user_transitions_from_current"][index[loc]] = c
    f["hours_since_last_visit"] = hs
    return f, index


# ------------------------------------------------------------------------------ scorers
def _recency(f: dict[str, Arr], p: dict) -> Arr:
    h = f["hours_since_last_visit"]
    return np.where(np.isnan(h), 0.0, np.exp(-np.nan_to_num(h) / p.get("tau_h", 24.0))) + p.get("eps", 1e-3)


SCORERS: dict[str, Callable[[dict[str, Arr], dict], Arr]] = {
    "uniform": lambda f, p: np.ones_like(f["user_visits"]),
    "frequency": lambda f, p: f["user_visits"] + p.get("eps", 0.1),
    "frequency_at_hour": lambda f, p: (f["user_visits_at_hour"] + p.get("lam", 0.1) * f["user_visits"]
                                       + p.get("eps", 0.1)),
    "recency": _recency,
    "markov": lambda f, p: (f["user_transitions_from_current"] + p.get("lam", 0.1) * f["user_visits"]
                            + p.get("eps", 0.1)),
    "nearest": lambda f, p: 1.0 / (f["distance_km"] + p.get("eps_km", 0.25)),
    "gravity": lambda f, p: ((f["global_pop_at_hour"] + p.get("smoothing", 0.1))
                             / (f["distance_km"] + p.get("eps_km", 0.25)) ** p.get("beta", 1.0)),
}


# ------------------------------------------------------------------------------ metrics
def rank_interval(scores: Arr, target: int | None) -> tuple[float, float]:
    """(locations scored above the target, locations tied with it, the target included).
    A target outside the vocabulary is (inf, 1)."""
    if target is None:
        return math.inf, 1.0
    return float((scores > scores[target]).sum()), float((scores == scores[target]).sum())


def expected_metrics(above, tied, ks=TOP_K) -> pd.DataFrame:
    """Expected Acc@k and reciprocal rank when ties are ordered uniformly at random."""
    above, tied = np.asarray(above, float), np.asarray(tied, float)
    miss = ~np.isfinite(above)
    out = {f"acc@{k}": np.where(miss, 0.0, np.clip((k - np.where(miss, 0, above)) / tied, 0.0, 1.0)) for k in ks}
    rr = np.zeros(len(above))
    for i in np.flatnonzero(~miss):
        a, t = above[i], int(tied[i])
        rr[i] = np.sum(1.0 / (a + np.arange(1, t + 1))) / t
    return pd.DataFrame({**out, "mrr": rr})


# ------------------------------------------------------------------------------ evaluation
def evaluate_source(task: str, source: str, records: pd.DataFrame, scfg: dict, specs: list[dict],
                    hour_bins: int = 24, hour_window: int = 1, targets: str = "last") -> pd.DataFrame:
    """One row per (decision, baseline): rank interval of the target and expected metrics."""
    unknown = [s["name"] for s in specs if s["name"] not in SCORERS]
    if unknown:
        raise ValueError(f"unknown baselines {unknown} (known: {list(SCORERS)})")
    train = records[records["split"] == "train"]
    places = Places(train, scfg["track"], float(scfg.get("cell_km", 1.0)), hour_bins)
    rows = []
    for u, seq in sequences(records):
        pos = set(target_positions(seq, targets).tolist())
        if not pos:
            continue
        is_test = seq["is_test"].to_numpy()
        hist = History.from_training(seq[~is_test], hour_bins)
        recs = seq[["loc_id", "x", "y", "ts", "hour"]].to_dict("records")
        for i in np.flatnonzero(is_test):
            r = recs[i]
            if i in pos:
                f, index = features(places, hist, recs[i - 1], r["hour"], hour_window)
                target = index.get(r["loc_id"])
                for s in specs:
                    above, tied = rank_interval(SCORERS[s["name"]](f, s.get("params") or {}), target)
                    rows.append({"id": decision_id(task, source, u, int(i)), "source": source,
                                 "model": s["name"], "in_vocab": target is not None, "vocab": len(index),
                                 "above": above, "tied": tied})
            hist.add(r["loc_id"], r["x"], r["y"], r["ts"], r["hour"])
    df = pd.DataFrame(rows)
    return pd.concat([df, expected_metrics(df["above"], df["tied"])], axis=1) if len(df) else df
