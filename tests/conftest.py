"""Generated mobility data shared by the tests (no real dataset needed)."""
import numpy as np
import pandas as pd


def checkins(seed: int, n_users: int = 25, shuffle: bool = False) -> pd.DataFrame:
    """Random check-ins with bursts (< min_gap), long gaps (> hour_gap) and rare venues."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        n = int(rng.integers(2, 120))
        gaps = np.where(rng.random(n) < 0.2, rng.uniform(0, 0.15, n),
                        np.where(rng.random(n) < 0.8, rng.uniform(0.2, 30, n), rng.uniform(30, 200, n)))
        ts = 400_000 + np.cumsum(gaps)
        venues = rng.integers(0, int(rng.integers(3, 40)), n)
        for t, v in zip(ts, venues):
            loc = f"V{v}" if rng.random() < 0.8 else f"R{u}_{v}_{rng.integers(0, 1000)}"
            rows.append({"user_id": f"u{u}", "loc_id": loc, "ts": float(t), "ts_utc": float(round(t * 3600) / 3600),
                         "x": float(rng.uniform(-74.1, -73.8)), "y": float(rng.uniform(40.6, 40.9))})
    df = pd.DataFrame(rows)
    if shuffle:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["row"] = np.arange(len(df))
    df["hour"] = df["ts"] % 24
    return df


def grid_traces(seed: int, n_users: int = 15, days: int = 20, slots: int = 48) -> pd.DataFrame:
    """Random gridded traces: a few home/work cells per user plus exploration."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        own = rng.integers(0, 30, (4, 2))
        for d in range(days):
            for s in np.sort(rng.choice(slots, int(rng.integers(0, 12)), replace=False)):
                x, y = own[rng.integers(0, 4)] if rng.random() < 0.8 else rng.integers(0, 30, 2)
                ts = d * 24.0 + s * 24.0 / slots
                rows.append({"user_id": f"g{u}", "loc_id": f"{x}_{y}", "x": float(x), "y": float(y), "day": d,
                             "ts": ts, "ts_utc": ts, "hour": s * 24.0 / slots, "row": len(rows)})
    return pd.DataFrame(rows)
