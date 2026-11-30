"""Metrics of decision models on generated benchmark rows."""
import string

import numpy as np
import pandas as pd
import pytest

from mobsys1.evaluate import decision_rows, ece, expected_metrics, rank_interval, summarize

NULL = "New / Other unseen location"


def bench(n, k, seed, null_share=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        keys = list(string.ascii_uppercase[:k]) if k <= 26 else [str(j) for j in range(1, k + 1)]
        null = keys[int(rng.integers(0, k))]
        texts = {key: (NULL if key == null else f"Place {key}{i}") for key in keys}
        target = null if rng.random() < null_share else rng.choice([x for x in keys if x != null])
        rows.append({"id": f"d{i}", "dataset": "x", "context": "", "query": "", "target": str(target),
                     "candidates": "\n".join(["Options:"] + [f"{a}. {b}" for a, b in texts.items()])})
    return pd.DataFrame(rows)


def keys_of(row):
    return [line.split(".")[0] for line in row["candidates"].split("\n")[1:]]


@pytest.mark.parametrize("k,seed", [(5, 0), (20, 1), (20, 2), (50, 3)])
def test_oracle_and_uniform(k, seed):
    b = bench(400, k, seed)
    oracle = {r.id: {"probs": {x: float(x == r.target) for x in keys_of(r._asdict())}} for r in b.itertuples()}
    d = decision_rows(b, oracle, "Options:", NULL)
    s = summarize(d)
    assert s["acc@1"] == 1 and s["mrr"] == 1 and s["ece"] == 0
    # end to end, the oracle is right exactly when the true place is an option
    assert s["e2e_acc@1"] == pytest.approx(d["in_pool"].mean())
    uniform = {r.id: {"probs": {x: 1.0 for x in keys_of(r._asdict())}} for r in b.itertuples()}
    d = decision_rows(b, uniform, "Options:", NULL)
    assert d["p_gt"].to_numpy() == pytest.approx(1 / k)
    assert d.loc[d.in_pool, "acc@1"].to_numpy() == pytest.approx(1 / (k - 1))   # ties in expectation


def test_errors_count_as_wrong_and_uniform():
    b = bench(50, 10, 0)
    preds = {r.id: {"probs": None, "error": "HTTP 500"} for r in b.itertuples()}
    d = decision_rows(b, preds, "Options:", NULL)
    assert d["error"].all() and (d["correct"] == 0).all() and (d["acc@10"] == 0).all()
    assert d["p_gt"].to_numpy() == pytest.approx(0.1)


@pytest.mark.parametrize("seed", range(5))
def test_ece_of_calibrated_predictions_is_small(seed):
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0, 1, 200_000)
    assert ece(conf, rng.random(conf.size) < conf) < 0.01
    assert ece(conf, np.ones(conf.size)) == pytest.approx(1 - conf.mean(), abs=1e-9)


def test_bootstrap_interval_contains_estimate():
    b = bench(300, 10, 4)
    rng = np.random.default_rng(0)
    preds = {r.id: {"probs": {x: float(rng.random()) for x in keys_of(r._asdict())}} for r in b.itertuples()}
    s = summarize(decision_rows(b, preds, "Options:", NULL), n_boot=200)
    for m in ["acc@1", "mrr", "nll", "ece", "e2e_acc@1"]:
        assert s[f"{m}_lo"] <= s[m] <= s[f"{m}_hi"]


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


def test_unranked_target_is_a_miss():
    m = expected_metrics(*zip(rank_interval(np.ones(5), None))).iloc[0]
    assert (m == 0).all()
