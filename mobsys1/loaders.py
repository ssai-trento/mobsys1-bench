"""Raw-data loaders. Every loader returns the same frame, one row per record:

    user_id  loc_id  category  x  y  ts  ts_utc  hour  dow  row

`ts` is local time in hours, `ts_utc` the UTC clock in hours (equal to `ts` for gridded
traces), `hour` the local time of day, `dow` the weekday (Monday = 0) and `row` the position
in the raw file. For semantic sources x = lon and y = lat in degrees. For gridded sources x
and y are cell coordinates.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mobsys1.config import rng_for

COLUMNS = ["user_id", "loc_id", "category", "x", "y", "ts", "ts_utc", "hour", "dow", "row"]


def load_checkins(path: Path, scfg: dict) -> pd.DataFrame:
    """Check-in tables with a venue id, lat/lon and a UTC time (e.g. Foursquare TSMC2014)."""
    reader = dict(scfg.get("reader", {}))
    kw = {"sep": reader.get("sep", ","), "encoding": reader.get("encoding", "utf-8")}
    header = reader.get("header", 0)
    kw.update(header=None, names=scfg["names"]) if header is None else kw.update(header=header)
    raw = pd.read_csv(path, dtype=str, **kw)
    c = scfg["columns"]
    df = pd.DataFrame({
        "user_id": raw[c["user_id"]].astype(str),
        "loc_id": raw[c["loc_id"]].astype(str),
        "category": raw[c["category"]].astype(str) if c.get("category") else None,
        "x": pd.to_numeric(raw[c["lon"]], errors="coerce"),
        "y": pd.to_numeric(raw[c["lat"]], errors="coerce"),
    })
    utc = pd.to_datetime(raw[c["time"]], format=scfg.get("time_format"), utc=True, errors="coerce")
    if c.get("tz_offset_min") in raw:
        off = pd.to_numeric(raw[c["tz_offset_min"]], errors="coerce").fillna(0)
    else:
        off = pd.Series(float(scfg.get("tz_offset_min", 0)), index=raw.index)
    local = utc.dt.tz_localize(None) + pd.to_timedelta(off, unit="min")
    df["ts"] = (local - pd.Timestamp(0)) / pd.Timedelta(hours=1)
    df["ts_utc"] = (utc.dt.tz_localize(None) - pd.Timestamp(0)) / pd.Timedelta(hours=1)
    df["hour"] = local.dt.hour + local.dt.minute / 60.0
    df["dow"] = local.dt.day_of_week.astype(int)
    df["row"] = np.arange(len(df))
    return df.dropna(subset=["x", "y", "ts"])[COLUMNS]


def load_grid(path: Path, scfg: dict, seed: int) -> pd.DataFrame:
    """Gridded traces with (user, day, slot, x, y) rows (e.g. YJMob100K). With `max_users`
    a deterministic sample of users is read, in chunks, so memory stays bounded."""
    reader = dict(scfg.get("reader", {}))
    c = scfg["columns"]
    kw = {"sep": reader.get("sep", ","), "header": reader.get("header", 0),
          "usecols": [c["user_id"], c["day"], c["slot"], c["x"], c["y"]]}
    chunk = int(scfg.get("chunk_rows", 5_000_000))
    keep = None
    if scfg.get("max_users"):
        uids = pd.unique(pd.concat([ch[c["user_id"]] for ch in
                                    pd.read_csv(path, chunksize=chunk, **{**kw, "usecols": [c["user_id"]]})]))
        if len(uids) > scfg["max_users"]:
            rng = rng_for(seed, "user_sample", path.name)
            keep = set(rng.choice(np.sort(uids), size=int(scfg["max_users"]), replace=False).tolist())
    parts = [ch if keep is None else ch[ch[c["user_id"]].isin(keep)]
             for ch in pd.read_csv(path, chunksize=chunk, **kw)]
    raw = pd.concat(parts, ignore_index=True)
    if scfg.get("missing_coord") is not None:
        raw = raw[(raw[c["x"]] != scfg["missing_coord"]) & (raw[c["y"]] != scfg["missing_coord"])]
    step_h = 24.0 / int(scfg["slots_per_day"])
    day, slot = raw[c["day"]].astype(int).to_numpy(), raw[c["slot"]].astype(int).to_numpy()
    xi, yi = raw[c["x"]].astype(int).astype(str), raw[c["y"]].astype(int).astype(str)
    tmpl = scfg.get("loc_id_template", "{x}_{y}")
    df = pd.DataFrame({
        "user_id": raw[c["user_id"]].astype(str).to_numpy(),
        "loc_id": [tmpl.format(x=a, y=b) for a, b in zip(xi, yi)],
        "category": None,
        "x": raw[c["x"]].astype(float).to_numpy(),
        "y": raw[c["y"]].astype(float).to_numpy(),
        "ts": day * 24.0 + slot * step_h,
        "hour": slot * step_h,
        "dow": (day + int(scfg.get("day0_dow", 0))) % 7,
        "day": day,
    })
    df["ts_utc"] = df["ts"]
    df["row"] = np.arange(len(df))
    return df[COLUMNS + ["day"]]


LOADERS = {"semantic": lambda p, s, seed: load_checkins(p, s), "geo": load_grid}


def load_source(raw_dir: Path, scfg: dict, seed: int) -> pd.DataFrame:
    """Records of one source, sorted by (user, local time), users with too few records dropped."""
    p = Path(raw_dir) / scfg["file"]
    if not p.exists():
        raise FileNotFoundError(f"raw file not found: {p} (see README, 'Raw data')")
    if scfg["track"] not in LOADERS:
        raise ValueError(f"unknown track '{scfg['track']}' (known: {list(LOADERS)})")
    df = LOADERS[scfg["track"]](p, scfg, seed)
    df = df.sort_values(["user_id", "ts"], kind="mergesort").reset_index(drop=True)
    n_min = int(scfg.get("min_records_per_user", 0))
    if n_min:
        df = df[df.groupby("user_id")["loc_id"].transform("size") >= n_min].reset_index(drop=True)
    return df
