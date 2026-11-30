"""Command line.

  mobsys1 split      raw files -> sessions and train/test split, one Parquet per source
  mobsys1 baselines  untrained baselines on the original task (every location)
  mobsys1 download   benchmark Parquet files from the Hugging Face Hub
  mobsys1 run        decision models on a benchmark file through OpenRouter
  mobsys1 evaluate   metrics of every model with predictions, plus the baselines end to end
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from mobsys1 import baselines, evaluate, hub, openrouter
from mobsys1.config import benchmark_config, models_config, path, slug
from mobsys1.decisions import decision_table
from mobsys1.loaders import load_source
from mobsys1.sessions import session_stats, split_records


def _sources(cfg: dict, tasks: list[str] | None) -> list[str]:
    tasks = tasks or list(cfg["tasks"])
    return list(dict.fromkeys(c["source"] for t in tasks for c in cfg["tasks"][t]))


def split_file(cfg: dict, source: str):
    return path(cfg, "splits") / f"{source}.parquet"


def records(cfg: dict, source: str, rebuild: bool = False) -> pd.DataFrame:
    """Split records of a source, built from the raw file the first time."""
    out = split_file(cfg, source)
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    scfg = cfg["sources"][source]
    print(f"[split] {source}: reading {scfg['file']}", flush=True)
    rec = split_records(load_source(path(cfg, "raw"), scfg, cfg["seed"]), scfg["split"], cfg.get("session_presets"))
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.to_parquet(out, index=False)
    return rec


# ------------------------------------------------------------------------------ commands
def cmd_split(a) -> None:
    cfg = benchmark_config(a.config)
    stats = {}
    for s in a.sources or _sources(cfg, a.tasks):
        rec = records(cfg, s, rebuild=True)
        stats[s] = session_stats(rec)
        print(f"[split] {s}: {json.dumps(stats[s])}", flush=True)
    for t in a.tasks or list(cfg["tasks"]):
        comps = [c for c in cfg["tasks"][t] if split_file(cfg, c["source"]).exists()]
        if not comps:
            continue
        d = pd.concat([decision_table(t, c["source"], records(cfg, c["source"]), c.get("targets", "last"))
                       for c in comps], ignore_index=True)
        d.to_parquet(path(cfg, "splits") / f"{t}_decisions.parquet", index=False)
        print(f"[split] {t}: {len(d)} decisions " + json.dumps(d["source"].value_counts().to_dict()))
    (path(cfg, "splits") / "stats.json").write_text(json.dumps(stats, indent=2))


def cmd_baselines(a) -> None:
    cfg = benchmark_config(a.config)
    bcfg = cfg["baselines"]
    specs = [m for m in bcfg["models"] if not a.models or m["name"] in a.models]
    for t in a.tasks or list(cfg["tasks"]):
        frames = []
        for c in cfg["tasks"][t]:
            print(f"[baselines] {t}: {c['source']}", flush=True)
            frames.append(baselines.evaluate_source(
                t, c["source"], records(cfg, c["source"]), cfg["sources"][c["source"]], specs,
                int(cfg.get("hour_bins", 24)), int(bcfg.get("hour_window", 1)), c.get("targets", "last")))
        df = pd.concat(frames, ignore_index=True)
        out = path(cfg, "results") / "baselines" / f"{t}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        n = df["id"].nunique()
        print(f"== {t}: {n} decisions, target in the vocabulary "
              f"{df.drop_duplicates('id')['in_vocab'].mean():.3f}, mean vocabulary "
              f"{df.drop_duplicates('id')['vocab'].mean():.0f}")
        print(evaluate.baseline_summary(df).sort_values("e2e_acc@1", ascending=False)
              .round(3).to_string(index=False))


def cmd_download(a) -> None:
    cfg, mcfg = benchmark_config(a.config), models_config(a.models_config)
    for t in a.tasks or list(mcfg["hub"]["files"]):
        p = hub.task_file(mcfg, t, path(cfg, "benchmark"), force=a.force)
        print(f"[download] {t}: {p}")


def _models(mcfg: dict, wanted: list[str] | None) -> list[str]:
    known = [m["id"] for m in mcfg["models"]]
    if not wanted or wanted == ["all"]:
        return known
    return wanted


def cmd_run(a) -> None:
    from dotenv import load_dotenv
    load_dotenv()
    cfg, mcfg = benchmark_config(a.config), models_config(a.models_config)
    api = mcfg["api"]
    client = openrouter.Client(api["url"], timeout_s=float(api.get("timeout_s", 90)),
                               max_retries=int(api.get("max_retries", 4)), backoff_s=float(api.get("backoff_s", 2.0)))
    try:
        for t in a.tasks:
            rows = pd.read_parquet(hub.task_file(mcfg, t, path(cfg, "benchmark"))).to_dict("records")
            rows = rows[: a.limit] if a.limit else rows
            for m in _models(mcfg, a.models):
                out = path(cfg, "results") / "predictions" / t / f"{slug(m)}.jsonl"
                s = openrouter.run(client, rows, m, out, mcfg["request"], floor=float(api.get("prob_floor", 1e-6)),
                                   workers=a.workers or int(api.get("workers", 8)), max_cost=a.max_cost,
                                   retry_errors=a.retry_errors)
                print(f"[run] {t} {json.dumps(s)}", flush=True)
    finally:
        client.close()


def cmd_evaluate(a) -> None:
    cfg, mcfg = benchmark_config(a.config), models_config(a.models_config)
    names = {m["id"]: m["name"] for m in mcfg["models"]}
    by_slug = {slug(m): m for m in names}
    for t in a.tasks:
        bench = pd.read_parquet(hub.task_file(mcfg, t, path(cfg, "benchmark")))
        rows = []
        for f in sorted((path(cfg, "results") / "predictions" / t).glob("*.jsonl")):
            d = evaluate.decision_rows(bench, openrouter.read_predictions(f), mcfg["request"]["options_header"],
                                       mcfg["null_label"])
            if len(d):
                m = by_slug.get(f.stem, f.stem)
                rows.append({"model": names.get(m, m), "kind": "decision model",
                             **evaluate.summarize(d, a.bootstrap)})
        bfile = path(cfg, "results") / "baselines" / f"{t}.parquet"
        if bfile.exists():
            b = evaluate.baseline_summary(pd.read_parquet(bfile), pd.Index(bench["id"]))
            labels = {m["name"]: m.get("label", m["name"]) for m in cfg["baselines"]["models"]}
            b["model"] = b["model"].map(lambda m: labels.get(m, m))
            rows += [{"kind": "baseline", **r} for r in b.to_dict("records")]
        if not rows:
            print(f"[evaluate] {t}: no predictions or baseline results yet")
            continue
        df = pd.DataFrame(rows).sort_values(["kind", "e2e_acc@1"], ascending=[False, False])
        out = path(cfg, "results") / f"{t}_summary.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        cols = [c for c in ["model", "kind", "n", "errors", "acc@1", "acc@5", "mrr", "nll", "ece", "e2e_acc@1",
                            "e2e_acc@5", "e2e_acc@10", "e2e_mrr", "cost_usd"] if c in df]
        print(f"== {t} ({out})\n" + df[cols].round(3).to_string(index=False))


# ------------------------------------------------------------------------------ parser
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mobsys1", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="benchmark config (default configs/benchmark.yaml)")
    ap.add_argument("--models-config", help="models config (default configs/models.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split", help="sessions and train/test split from the raw files")
    p.add_argument("--tasks", nargs="*", help="tasks whose sources to split (default all)")
    p.add_argument("--sources", nargs="*", help="sources to split (default those of --tasks)")
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("baselines", help="baselines on the original task, every location")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--models", nargs="*", help="baseline names (default all in the config)")
    p.set_defaults(fn=cmd_baselines)

    p = sub.add_parser("download", help="benchmark files from the Hugging Face Hub")
    p.add_argument("--tasks", nargs="*", help="default every file listed under hub.files")
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("run", help="decision models through the OpenRouter Decisions API")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--models", nargs="*", help="OpenRouter model ids, or 'all' (default all in the config)")
    p.add_argument("--limit", type=int, help="first N decisions only (a smoke test)")
    p.add_argument("--max-cost", type=float, help="stop a (task, model) file at this spend in USD")
    p.add_argument("--workers", type=int, help="concurrent requests per model")
    p.add_argument("--retry-errors", action="store_true", help="run failed decisions again")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("evaluate", help="metrics of every model with predictions")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples for 95%% intervals (0 = none)")
    p.set_defaults(fn=cmd_evaluate)
    return ap


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
