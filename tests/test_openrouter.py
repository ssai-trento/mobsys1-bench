"""Requests, answer parsing and resumable runs, against a fake Decisions API."""
import json
import string

import httpx
import numpy as np
import pytest

from mobsys1.openrouter import Client, distribution, parse_options, read_predictions, request_body, run

RCFG = {"question_key": "q", "state": "{context}\n\n{query}", "options_header": "Options:", "instructions": "pick"}


def random_row(rng, i, k):
    keys = list(string.ascii_uppercase[:k]) if k <= 26 else [str(j) for j in range(1, k + 1)]
    texts = [f"Place. {j} (St. Mark's; {rng.random():.1f} km away)" if rng.random() < 0.5 else f"cell ({j},{j})"
             for j in range(k)]
    return {"id": f"d{i}", "context": f"ctx {i}", "query": f"Question {i}?",
            "candidates": "\n".join(["Options:"] + [f"{a}. {b}" for a, b in zip(keys, texts)]),
            "target": keys[0]}, dict(zip(keys, texts))


@pytest.mark.parametrize("k", [2, 10, 20, 26, 27, 50])
@pytest.mark.parametrize("seed", range(3))
def test_request_body_round_trip(k, seed):
    row, opts = random_row(np.random.default_rng(seed), 0, k)
    assert parse_options(row["candidates"], "Options:") == opts
    body = request_body(row, "m/x", RCFG)
    assert body["state"] == "ctx 0\n\nQuestion 0?"
    assert body["questions"]["q"] == {"type": "choice", "instructions": "pick", "criteria": opts}
    with pytest.raises(ValueError):
        parse_options("Choices:\nA. x", "Options:")


@pytest.mark.parametrize("seed", range(10))
def test_distribution(seed):
    rng = np.random.default_rng(seed)
    keys = list("ABCDEFG")[: int(rng.integers(2, 8))]
    raw = {k: float(rng.random()) for k in keys if rng.random() < 0.8} or {keys[0]: 1.0}
    p, note = distribution({"type": "choice", "probabilities": raw}, keys, 0.0)
    assert note is None and set(p) == set(keys) and abs(sum(p.values()) - 1) < 1e-9
    tot = sum(raw.values())
    assert all(abs(p[k] - raw.get(k, 0) / tot) < 1e-9 for k in keys)
    p, note = distribution({"type": "choice", "choice": keys[-1]}, keys, 0.0)
    assert note == "no_probabilities" and p[keys[-1]] == 1.0
    assert distribution({"type": "choice", "probabilities": {"ZZ": 1.0}}, keys, 0.0)[0] is None
    assert distribution({"type": "text"}, keys, 0.0)[0] is None


def fake_api(fail_every=0, cost=0.01):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if fail_every and calls["n"] % fail_every == 0:
            return httpx.Response(429, text="slow down")
        body = json.loads(req.content)
        keys = list(body["questions"]["q"]["criteria"])
        probs = {k: 1.0 / (i + 1) for i, k in enumerate(keys)}
        return httpx.Response(200, json={"model": body["model"], "id": "gen", "usage": {"cost": cost, "input_tokens": 10},
                                         "answers": {"q": {"type": "choice", "choice": keys[0], "probabilities": probs}}})
    return httpx.MockTransport(handler), calls


def rows(n, k=5):
    rng = np.random.default_rng(0)
    return [random_row(rng, i, k)[0] for i in range(n)]


@pytest.mark.parametrize("workers", [1, 4])
def test_run_resumes_and_retries(tmp_path, workers):
    transport, calls = fake_api(fail_every=3)
    client = Client("https://api.test/decisions", transport=transport, backoff_s=0.0)
    out = tmp_path / "p.jsonl"
    s = run(client, rows(12), "m", out, RCFG, workers=workers, progress=False)
    assert s["ran"] == 12 and s["errors"] == 0                        # 429s were retried
    preds = read_predictions(out)
    assert len(preds) == 12 and all(r["pred"] == "A" for r in preds.values())
    n = calls["n"]
    s = run(client, rows(12), "m", out, RCFG, workers=workers, progress=False)
    assert s["ran"] == 0 and s["skipped"] == 12 and calls["n"] == n    # nothing sent again


def test_budget_stop_and_errors(tmp_path):
    transport, _ = fake_api(cost=1.0)
    client = Client("https://api.test/decisions", transport=transport, backoff_s=0.0)
    for workers in (1, 3):
        s = run(client, rows(20), "m", tmp_path / f"p{workers}.jsonl", RCFG, workers=workers, max_cost=3.0,
                progress=False)
        assert s["stopped_on_budget"] and 3 <= s["ran"] <= 3 + workers - 1

    bad = Client("https://api.test/decisions", transport=httpx.MockTransport(lambda r: httpx.Response(400, text="no")),
                 backoff_s=0.0)
    out = tmp_path / "e.jsonl"
    s = run(bad, rows(4), "m", out, RCFG, workers=2, progress=False)
    assert s["errors"] == 4 and all(r["probs"] is None and r["status"] == 400 for r in read_predictions(out).values())
    s = run(client, rows(4), "m", out, RCFG, workers=2, retry_errors=True, progress=False)
    assert s["ran"] == 4 and not any(r["error"] for r in read_predictions(out).values())
