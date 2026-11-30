"""Metrics of decision models on a benchmark file, and the end-to-end comparison with baselines.

Within the options (the benchmark question): Acc@1, Acc@5, MRR, NLL and ECE of the
distribution over the K options. A failed request counts as wrong, with a uniform
distribution.

End to end (the original next-location task): the "none of these" option is discarded,
the remaining places are ranked by their probability, and a decision whose true place is
not among the options is a miss at every rank. Ties count in expectation, as for the
baselines (mobsys1/baselines.py), so the two can be compared on the same decisions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mobsys1.baselines import TOP_K, expected_metrics, rank_interval
from mobsys1.openrouter import parse_options

E2E = [f"acc@{k}" for k in TOP_K] + ["mrr"]


def decision_rows(bench: pd.DataFrame, preds: dict[str, dict], options_header: str, null_label: str
                  ) -> pd.DataFrame:
    """One row per benchmark decision with a prediction."""
    rows = []
    for r in bench.itertuples(index=False):
        rec = preds.get(r.id)
        if rec is None:
            continue
        opts = parse_options(r.candidates, options_header)
        keys = list(opts)
        null_key = next((k for k, t in opts.items() if t == null_label), None)
        err = bool(rec.get("error")) or not rec.get("probs")
        p = np.array([float((rec.get("probs") or {}).get(k, 0.0)) for k in keys])
        p = np.full(len(keys), 1.0 / len(keys)) if err or p.sum() <= 0 else p / p.sum()
        gi = keys.index(r.target)
        rank = int(np.nonzero(np.argsort(-p, kind="stable") == gi)[0][0]) + 1
        pred = "" if err else (rec.get("pred") or keys[int(np.argmax(p))])
        places = [i for i, k in enumerate(keys) if k != null_key]
        in_pool = r.target != null_key
        above, tied = rank_interval(p[places], None if err or not in_pool else places.index(gi))
        rows.append({"id": r.id, "dataset": r.dataset, "error": err, "correct": float(pred == r.target),
                     "rank": rank, "p_gt": float(p[gi]), "p_max": float(p.max()),
                     "p_null": float(p[keys.index(null_key)]) if null_key else np.nan,
                     "in_pool": in_pool, "above": above, "tied": tied,
                     "cost_usd": float(rec.get("cost_usd") or 0.0)})
    df = pd.DataFrame(rows)
    return pd.concat([df, expected_metrics(df["above"], df["tied"])], axis=1) if len(df) else df


def ece(conf, correct, n_bins: int = 10) -> float:
    """Expected calibration error of the top probability, equal-width bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    b = np.clip(np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    return float(sum(abs((conf[b == i] - correct[b == i]).sum()) for i in range(n_bins)) / len(conf))


METRICS = {
    "acc@1": lambda d: d["correct"].mean(),
    "acc@5": lambda d: (d["rank"] <= 5).mean(),
    "mrr": lambda d: (1.0 / d["rank"]).mean(),
    "nll": lambda d: -np.log(np.clip(d["p_gt"], 1e-6, 1)).mean(),
    "ece": lambda d: ece(d["p_max"], d["correct"]),
}


def summarize(d: pd.DataFrame, n_boot: int = 0, seed: int = 1, level: float = 0.95) -> dict:
    """In-option metrics, end-to-end metrics (prefixed e2e_), errors and cost. With
    n_boot > 0 every metric also gets a percentile bootstrap interval over decisions."""
    out = {"n": len(d), "errors": int(d["error"].sum()), "cost_usd": round(float(d["cost_usd"].sum()), 4)}
    fns = {**METRICS, **{f"e2e_{m}": (lambda d, m=m: d[m].mean()) for m in E2E}}
    out.update({name: float(fn(d)) for name, fn in fns.items()})
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(n_boot):
            sub = d.iloc[rng.integers(0, len(d), len(d))]
            samples.append([fn(sub) for fn in fns.values()])
        lo, hi = np.quantile(np.array(samples), [(1 - level) / 2, (1 + level) / 2], axis=0)
        for j, name in enumerate(fns):
            out[f"{name}_lo"], out[f"{name}_hi"] = float(lo[j]), float(hi[j])
    return out


def baseline_summary(df: pd.DataFrame, ids: pd.Index | None = None) -> pd.DataFrame:
    """End-to-end metrics of every baseline, on `ids` when given."""
    if ids is not None:
        df = df[df["id"].isin(ids)]
    g = df.groupby("model")
    return g[E2E].mean().add_prefix("e2e_").assign(n=g.size()).reset_index()
