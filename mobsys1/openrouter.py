"""Run decision models on a benchmark file through OpenRouter's Decisions API.

Each row of a benchmark file becomes one request. `state` joins the row's context and query
columns, and one `choice` question has one criterion per option of the candidates column,
keyed by the option key ("A. Bar (0.5 km away; ...)" becomes {"A": "Bar (0.5 km away; ...)"}).
The model answers with a probability for every key.

Predictions are appended to results/predictions/<task>/<model>.jsonl, one line per
decision. A run is resumable: decisions that already have an answer are skipped, and
`retry_errors` runs failed ones again (the last line of an id wins).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Iterable

import httpx

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
OPTION_LINE = re.compile(r"^(\S+?)\. (.*)$")


class APIError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None, retryable: bool = False):
        super().__init__(msg)
        self.status, self.retryable = status, retryable


# ------------------------------------------------------------------------------ requests
def parse_options(candidates: str, header: str) -> dict[str, str]:
    """Option key -> option text, in file order, from the candidates column."""
    lines = candidates.split("\n")
    if lines[0] != header:
        raise ValueError(f"candidates column does not start with {header!r}")
    out = {}
    for line in lines[1:]:
        m = OPTION_LINE.match(line)
        if not m:
            raise ValueError(f"not an option line: {line[:80]!r}")
        out[m.group(1)] = m.group(2)
    return out


def request_body(row: dict, model_id: str, rcfg: dict) -> dict[str, Any]:
    """Decisions API body for one benchmark row (columns context, query, candidates)."""
    question = {"type": "choice", "instructions": rcfg["instructions"],
                "criteria": parse_options(row["candidates"], rcfg["options_header"])}
    return {"model": model_id, "state": rcfg["state"].format(context=row["context"], query=row["query"]),
            "questions": {rcfg["question_key"]: question}}


def distribution(answer: Any, keys: list[str], floor: float) -> tuple[dict[str, float] | None, str | None]:
    """(probabilities over `keys`, note) from one `choice` answer, or (None, reason).
    A missing key gets probability 0 before the floor. Without a probability map, the
    answer's choice gets all the mass and the note says so."""
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        return None, f"no choice answer: {str(answer)[:120]}"
    raw = answer.get("probabilities")
    if isinstance(raw, dict) and raw:
        vals = {}
        for k, v in raw.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f) and f >= 0:
                vals[str(k)] = f
        unknown = set(vals) - set(keys)
        if unknown:
            return None, f"probabilities for unknown keys {sorted(unknown)[:5]}"
        if sum(vals.values()) > 0:
            return normalize(vals, keys, floor), None
    if answer.get("choice") in keys:
        return normalize({answer["choice"]: 1.0}, keys, floor), "no_probabilities"
    return None, f"no usable probabilities or choice: {str(answer)[:120]}"


def normalize(raw: dict[str, float], keys: list[str], floor: float = 0.0) -> dict[str, float]:
    vals = {k: max(0.0, float(raw.get(k, 0.0))) + floor for k in keys}
    tot = sum(vals.values())
    return {k: v / tot for k, v in vals.items()} if tot > 0 else {k: 1.0 / len(keys) for k in keys}


def argmax(probs: dict[str, float]) -> str:
    return max(sorted(probs), key=lambda k: probs[k]) if probs else ""


# ------------------------------------------------------------------------------ client
class Client:
    def __init__(self, url: str, api_key: str | None = None, timeout_s: float = 90.0, max_retries: int = 4,
                 backoff_s: float = 2.0, transport: httpx.BaseTransport | None = None):
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key and transport is None:
            raise APIError("OPENROUTER_API_KEY is not set (copy .env.example to .env and add your key)")
        headers = {"Authorization": f"Bearer {key or 'test'}", "Content-Type": "application/json"}
        if os.environ.get("OPENROUTER_APP_TITLE"):
            headers["X-Title"] = os.environ["OPENROUTER_APP_TITLE"]
        self.url, self.max_retries, self.backoff_s = url, max_retries, backoff_s
        self._http = httpx.Client(headers=headers, timeout=timeout_s, transport=transport)

    def decide(self, body: dict) -> tuple[dict, float, int]:
        """POST one request with retries. Returns (response json, latency in ms, attempts)."""
        last: APIError | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = self._http.post(self.url, json=body)
                latency = (time.perf_counter() - t0) * 1e3
                if r.status_code >= 400:
                    raise APIError(f"HTTP {r.status_code}: {r.text[:300]}", r.status_code,
                                   r.status_code in RETRY_STATUS)
                data = r.json()
                if isinstance(data, dict) and data.get("error"):
                    code = data["error"].get("code") if isinstance(data["error"], dict) else None
                    raise APIError(f"API error: {str(data['error'])[:300]}", code if isinstance(code, int) else None,
                                   code in RETRY_STATUS)
                if not data.get("answers"):
                    raise APIError(f"no answers in response: {str(data)[:300]}", None, True)
                return data, latency, attempt + 1
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = APIError(f"transport: {exc!r}", None, True)
            except APIError as exc:
                last = exc
                if not exc.retryable:
                    raise
            if attempt < self.max_retries:
                time.sleep(self.backoff_s * (2 ** attempt) * (0.5 + random.random()))
        raise last  # type: ignore[misc]

    def close(self) -> None:
        self._http.close()


def predict(client: Client, row: dict, model_id: str, rcfg: dict, floor: float) -> dict:
    """One prediction record. A failed request is kept with its error and no probabilities."""
    body = request_body(row, model_id, rcfg)
    keys = list(body["questions"][rcfg["question_key"]]["criteria"])
    out: dict[str, Any] = {"id": row["id"], "model": model_id, "probs": None, "pred": None, "error": None}
    try:
        data, latency, attempts = client.decide(body)
    except APIError as exc:
        return {**out, "error": str(exc)[:500], "status": exc.status}
    usage = data.get("usage") or {}
    probs, note = distribution((data.get("answers") or {}).get(rcfg["question_key"]), keys, floor)
    return {**out, "probs": probs, "pred": argmax(probs) if probs else None,
            "error": note if probs is None else None, "degraded": note if probs is not None else None,
            "cost_usd": float(usage.get("cost") or 0.0), "input_tokens": int(usage.get("input_tokens") or 0),
            "latency_ms": round(latency, 1), "attempts": attempts, "provider": data.get("provider"),
            "served_model": data.get("model"), "generation_id": data.get("id"), "response": data}


# ------------------------------------------------------------------------------ runs
def read_predictions(path: Path) -> dict[str, dict]:
    """Last record per decision id."""
    out: dict[str, dict] = {}
    if Path(path).exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
    return out


def run(client: Client, rows: Iterable[dict], model_id: str, out_path: Path, rcfg: dict, *,
        floor: float = 1e-6, workers: int = 8, max_cost: float | None = None, retry_errors: bool = False,
        progress: bool = True) -> dict:
    """Predict every row not done yet. Stops submitting new requests once the cost reported
    by OpenRouter for this file reaches `max_cost` (USD); at most `workers - 1` requests
    already in flight finish after that."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prev = read_predictions(out_path)
    spent = sum(float(r.get("cost_usd") or 0.0) for r in prev.values())
    done = {i for i, r in prev.items() if not (retry_errors and r.get("error"))}
    todo = [r for r in rows if r["id"] not in done]
    stats = {"model": model_id, "skipped": len(done), "ran": 0, "errors": 0, "cost_usd": 0.0,
             "stopped_on_budget": False}
    lock = threading.Lock()
    bar = None
    if progress and todo:
        from tqdm import tqdm
        bar = tqdm(total=len(todo), desc=model_id, leave=False)
    with open(out_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max(1, workers)) as pool:
        it, pending = iter(todo), set()

        def submit() -> bool:
            if max_cost is not None and spent + stats["cost_usd"] >= max_cost:
                stats["stopped_on_budget"] = True
                return False
            row = next(it, None)
            if row is None:
                return False
            pending.add(pool.submit(predict, client, row, model_id, rcfg, floor))
            return True

        for _ in range(max(1, workers)):
            if not submit():
                break
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                pending.discard(fut)
                rec = fut.result()
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    stats["ran"] += 1
                    stats["errors"] += bool(rec.get("error"))
                    stats["cost_usd"] += float(rec.get("cost_usd") or 0.0)
                if bar:
                    bar.update(1)
                submit()
    if bar:
        bar.close()
    return stats
