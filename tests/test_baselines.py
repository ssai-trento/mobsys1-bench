"""Baselines: features against a brute-force recount, tie handling against simulation."""
from collections import Counter

import numpy as np
import pytest

from conftest import checkins, grid_traces
from mobsys1.baselines import (SCORERS, History, Places, distance_km, evaluate_source, expected_metrics,
                               features, hour_bin, rank_interval)
from mobsys1.decisions import sequences, target_positions
from mobsys1.sessions import day_sessions, deepmove_sessions

LOOSE = dict(trace_min=3, global_visit=2, hour_gap=24, min_gap=30, session_min=2, session_max=6,
             sessions_min=2, train_split=0.7)
CASES = [("semantic", lambda s: deepmove_sessions(checkins(s), LOOSE)),
         ("geo", lambda s: day_sessions(grid_traces(s), {"history_frac": 0.7, "merge_stays": True}))]
SPECS = [{"name": n, "params": {}} for n in SCORERS]


def brute_force(seq, p, train, track, window, bins=24):
    """Every feature recounted from the records before position p."""
    prior, cur, q = seq.iloc[:p], seq.iloc[p - 1], seq.iloc[p]
    vocab = sorted(set(train.loc_id) | set(prior.loc_id))
    first = train.groupby("loc_id")[["x", "y"]].first()
    own = prior.groupby("loc_id", sort=False)[["x", "y"]].first()
    xy = np.array([first.loc[l] if l in first.index else own.loc[l] for l in vocab], dtype=float)
    qb = int(hour_bin(q.hour, bins))
    near = {(qb + k) % bins for k in range(-window, window + 1)}
    counts = Counter(prior.loc_id)
    at_hour = Counter(prior.loc_id[[int(hour_bin(h, bins)) in near for h in prior.hour]])
    locs = prior.loc_id.tolist()
    trans = Counter(b for a, b in zip(locs, locs[1:]) if a == cur.loc_id)
    last = prior.groupby("loc_id").ts.max()
    pop = Counter(train.loc_id[hour_bin(train.hour.to_numpy(), bins) == qb])
    tot = max(1, int((hour_bin(train.hour.to_numpy(), bins) == qb).sum()))
    f = {
        "user_visits": [counts[l] for l in vocab],
        "user_visits_at_hour": [at_hour[l] for l in vocab],
        "user_transitions_from_current": [trans[l] for l in vocab],
        "hours_since_last_visit": [round(max(0, cur.ts - last[l]), 2) if l in last else np.nan for l in vocab],
        "distance_km": np.round(distance_km(cur.x, cur.y, xy[:, 0], xy[:, 1], track, 1.0), 3),
        "global_pop_at_hour": [1000.0 * pop[l] / tot for l in vocab],
    }
    return vocab, {k: np.asarray(v, float) for k, v in f.items()}


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("track,make", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("window", [0, 1, 3])
def test_features_match_brute_force(seed, track, make, window):
    rec = make(seed)
    train = rec[rec.split == "train"]
    places = Places(train, track, 1.0, 24)
    checked = 0
    for _, seq in sequences(rec):
        is_test = seq.is_test.to_numpy()
        hist = History.from_training(seq[~is_test], 24)
        pos = set(target_positions(seq, "all").tolist())
        for i in np.flatnonzero(is_test):
            r = seq.iloc[i]
            if i in pos:
                f, index = features(places, hist, seq.iloc[i - 1].to_dict(), r.hour, window)
                vocab, ref = brute_force(seq, i, train, track, window)
                assert sorted(index) == vocab
                order = [index[l] for l in vocab]
                for k, v in ref.items():
                    np.testing.assert_allclose(f[k][order], v, rtol=1e-4, atol=1e-4, err_msg=k)
                checked += 1
            hist.add(r.loc_id, r.x, r.y, r.ts, r.hour)
    assert checked > 0


@pytest.mark.parametrize("seed", range(20))
def test_expected_metrics_match_random_tie_breaking(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    scores = rng.integers(0, int(rng.integers(1, 6)), n).astype(float)   # many ties
    t = int(rng.integers(0, n))
    above, tied = rank_interval(scores, t)
    exp = expected_metrics([above], [tied], ks=(1, 3, 10)).iloc[0]
    sims = []
    for _ in range(4000):
        rank = 1 + int(np.nonzero(np.lexsort((rng.random(n), -scores)) == t)[0][0])
        sims.append([rank <= 1, rank <= 3, rank <= 10, 1 / rank])
    np.testing.assert_allclose(exp.to_numpy(), np.mean(sims, 0), atol=0.03)


def test_target_outside_vocabulary_is_a_miss():
    m = expected_metrics(*zip(rank_interval(np.ones(5), None))).iloc[0]
    assert (m == 0).all()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("track,make", CASES, ids=[c[0] for c in CASES])
def test_evaluate_source(seed, track, make):
    rec = make(seed)
    df = evaluate_source("t", "s", rec, {"track": track}, SPECS)
    assert set(df.model) == set(SCORERS)
    assert df.groupby("model").size().nunique() == 1             # every baseline scores every decision
    assert ((df["acc@1"] <= df["acc@5"]) & (df["acc@5"] <= df["acc@10"])).all()
    assert (df.loc[~df.in_vocab, ["acc@1", "acc@10", "mrr"]] == 0).all().all()
    u = df[df.model == "uniform"]
    np.testing.assert_allclose(u["acc@1"], np.where(u.in_vocab, 1 / u.vocab, 0))
    with pytest.raises(ValueError):
        evaluate_source("t", "s", rec, {"track": track}, [{"name": "nope"}])
