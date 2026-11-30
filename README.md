# MobSys1-Bench

MobSys1-Bench evaluates **System One decision models** on individual next-location
prediction. A System One model reads a decision and answers in a single pass, without
reasoning. Each decision gives a person's recent movements, the time of the next move and
K candidate places, one of which stands for "a new or other unseen location". The model
returns a probability for every option.

This repository contains

1. **session extraction and the train/test split** of the raw mobility data (Foursquare
   NYC and Tokyo check-ins, YJMob100K grid traces),
2. **untrained baselines** scored on the original next-location task, over every location,
3. a **runner** that downloads the benchmark files from the Hugging Face Hub and queries
   decision models through the OpenRouter Decisions API, and
4. an **evaluation** that puts decision models and baselines on the same end-to-end scale.

| Benchmark file | Source | Decisions |
|---|---|---|
| `l1_sem` (MobSys1-Semantic) | Foursquare NYC (2,904) and Tokyo (7,780) | 10,684 |
| `l1_geo` (MobSys1-Geo) | YJMob100K, 3,000 users | 43,493 |

Both have K = 20 options. The Hub also holds the same decisions with K = 10 and K = 50
(`l1_sem_k10`, `l1_sem_k50`, `l1_geo_k10`, `l1_geo_k50`) and two ablations on a fixed slice
of 2,000 decisions per file. `ablation_order` shows each decision with its options in three
orders, and `ablation_naming` shows the Foursquare decisions of the slice with real and with
anonymous place names.

## Install

```bash
git clone https://github.com/ssai-trento/mobsys1-bench.git
cd mobsys1-bench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python 3.10 or newer. Every command is available as `mobsys1 <command>` or
`python -m mobsys1 <command>`.

## Run decision models

```bash
cp .env.example .env          # then add your OPENROUTER_API_KEY
mobsys1 download --tasks l1_sem l1_geo
mobsys1 run --tasks l1_sem --models google/gemini-decision-1 --limit 20     # a smoke test
mobsys1 run --tasks l1_sem l1_geo --models all --max-cost 10
mobsys1 evaluate --tasks l1_sem l1_geo --bootstrap 1000
```

`run` downloads a file it does not find. Each row becomes one request to
`POST /api/alpha/decisions`. The `state` is the row's `context` and `query` columns, and a
single `choice` question has one criterion per line of the `candidates` column, keyed by the
option key. The request texts are in `configs/models.yaml` (`request`), and the model list
with display names is under `models`.

Runs are resumable. Predictions are appended to `results/predictions/<task>/<model>.jsonl`.
A new run skips decisions that already have an answer, and `--retry-errors` runs failed
ones again. `--max-cost` stops a (task, model) file once the cost reported by OpenRouter
reaches that amount, `--workers` sets the number of concurrent requests, and `--limit N`
keeps the first N decisions.

The cost of a full run depends on the model. At the prices of November 2026 it ranged from
$0 (the free PPLX Decider models) to about $4.6 on `l1_sem` and $20 on `l1_geo` for a
single model.

### Benchmark files

Each file has one row per decision and six text columns.

| Column | Content |
|---|---|
| `id` | `<task>:<source>:<user>:<position>`, the same id as in the split outputs below |
| `dataset` | `foursquare_nyc`, `foursquare_tky` or `yjmob100k` |
| `context` | profile, the earlier records of the current session, the current place |
| `query` | the time of the next decision |
| `candidates` | the keyed options with their evidence (distance, visit counts, recency, popularity) |
| `target` | key of the correct option |

The true place is an option only when one of the candidate sources drew it. Otherwise the
correct answer is the option "New / Other unseen location".

## Sessions and train/test split

The baselines and the split need the original data in `data/raw/`.

| Source | File | Where to get it |
|---|---|---|
| `nyc` | `dataset_TSMC2014_NYC.txt` | Foursquare TSMC2014 check-ins (Yang et al., 2015), [dataset page](https://sites.google.com/site/yangdingqi/home/foursquare-dataset) |
| `tky` | `dataset_TSMC2014_TKY.txt` | same archive |
| `yjmob` | `yjmob100k-dataset1.csv.gz` | YJMob100K (Yabe et al., 2024), [Zenodo 10142719](https://zenodo.org/records/10142719), read compressed |

File names, columns and every rule below live in `configs/benchmark.yaml`, so another
dataset in one of these two formats only needs a new entry under `sources`.

```bash
mobsys1 split
```

The command writes `data/splits/<source>.parquet`, the kept records with a `session` index and
a `split` column (`train` or `test`), plus `data/splits/<task>_decisions.parquet`, one row per
decision with its id, user, position and target place. It prints the number of users,
locations, sessions, records and targets per split.

- **Foursquare.** Check-ins are cut into sessions with the rules of DeepMove
  (Feng et al., WWW 2018, `codes/sparse_traces.py`). Users need more than 10 records, a
  record is kept when its venue has more than 10 check-ins or the user visited it more than
  once, a session ends after a gap of more than 72 h or once it has more than 10 records,
  records within 10 minutes of the previous one are dropped, and sessions need at least 5
  records and users at least 5 sessions. Per user, the first 80% of the sessions are
  training and the last 20% test. The tests compare the code with a line-by-line port of the
  original loop.
- **YJMob100K.** A fixed sample of 3,000 users, drawn with the config's seed. Each user-day
  is a session, and consecutive records in the same 500 m cell are one stay, so a session is
  the day's sequence of moves. Days 0 to 59 (the first 80%) are training and days 60 to 74
  test.
- **Decisions.** One per test session with at least two records. The target is the
  session's last record and the context shows the session's earlier records.
  `targets: all` in a task takes every record but the first instead, as DeepMove does.

## Baselines

```bash
mobsys1 baselines
```

Each baseline scores every location of the source for every decision, i.e. the places of
the training split (all users) and the places the user visited later, before the target. A
target never observed before counts as a miss. Locations with equal scores are ordered at
random, and the metrics are their expected value over that order. What a baseline knows
about the user is everything observed before the target, i.e. the training split plus the
user's earlier test records. Popularity comes from the training split of all users only.

| Baseline | Score of a location ℓ |
|---|---|
| Frequency at hour | visits to ℓ within ±1 h of the query hour + λ · visits to ℓ + ε |
| Markov | transitions from the current place to ℓ + λ · visits to ℓ + ε |
| Frequency | visits to ℓ + ε |
| Recency | exp(−hours since the last visit to ℓ / τ) + ε |
| Nearest | 1 / (distance + ε) |
| Gravity | (share of all visits at this hour that go to ℓ + s) / (distance + ε)^β |
| Uniform | constant |

Hyperparameters are in `configs/benchmark.yaml` (`baselines`). The command writes
`results/baselines/<task>.parquet`, with one row per (decision, baseline) holding the number of
locations above the target, the number tied with it, and the expected Acc@1, Acc@5, Acc@10
and MRR. It should print the following.

| Acc@1 | MobSys1-Semantic | MobSys1-Geo |
|---|---|---|
| Frequency at hour | 0.235 | 0.471 |
| Markov | 0.219 | 0.443 |
| Frequency | 0.199 | 0.360 |
| Recency | 0.098 | 0.000 |
| Nearest | 0.089 | 0.000 |
| Gravity | 0.078 | 0.008 |

On YJMob100K, recency and distance put the current cell first, and a session never stays in
the same cell, so their Acc@1 is zero.

## Evaluation

```bash
mobsys1 evaluate --tasks l1_sem --bootstrap 1000
```

For every model with predictions, `evaluate` reports two kinds of metrics and writes them to
`results/<task>_summary.csv`, together with the baselines of `results/baselines/`.

- **Within the options.** Acc@1, Acc@5, MRR, NLL and ECE (10 bins) of the distribution over
  the K options. A failed request counts as wrong, with a uniform distribution.
- **End to end**, on the original task (`e2e_*`). The "new or other" option is discarded and
  the remaining places are ranked by their probability. A decision whose true place is not
  among the options is a miss at every rank. Ties count in expectation, as for the
  baselines, so the two are compared on the same decisions. A decision model's end-to-end
  accuracy is bounded by how often the true place is an option.

`--bootstrap N` adds 95% percentile intervals over decisions for every metric.

## Layout

```
configs/benchmark.yaml   sources, session rules, split, decision points, baselines
configs/models.yaml      Hugging Face files, Decisions API request, decision models
mobsys1/loaders.py       raw files to one record frame (check-ins, grid traces)
mobsys1/sessions.py      DeepMove sessions, day sessions, train/test split
mobsys1/decisions.py     targets and decision ids
mobsys1/baselines.py     features over every location, scorers, expected metrics
mobsys1/hub.py           download from the Hugging Face Hub
mobsys1/openrouter.py    Decisions API client, requests from benchmark rows, resumable runs
mobsys1/evaluate.py      metrics within the options and end to end
mobsys1/cli.py           the commands above
tests/                   tests on generated data, no dataset or API key needed
```

## Tests

```bash
pytest
```

The tests run on generated check-ins and grid traces. They cover

- sessions against a port of DeepMove's loop, over several rule sets and record orders,
- the day split and stay merging,
- decision targets (one per test session, or all but the first record),
- every baseline feature against a brute-force recount of the records before the target,
- expected metrics under ties against simulated random tie-breaking,
- requests built from the candidates text, for any K and for letter or number keys,
- answer parsing, retries, resuming, the budget stop and failed requests, against a fake API,
- the metrics on oracle, uniform and calibrated predictions.
