"""Download the benchmark Parquet files from a Hugging Face dataset repository.

Files are fetched from https://huggingface.co/datasets/<repo_id>/resolve/<revision>/<path>.
For a private or gated repository set HF_TOKEN.
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx

HF_URL = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def file_url(repo_id: str, path: str, revision: str = "main") -> str:
    return HF_URL.format(repo=repo_id, rev=revision, path=path)


def download(repo_id: str, path: str, out_dir: Path, revision: str = "main", force: bool = False,
             timeout_s: float = 60.0) -> Path:
    """Save `path` of the repository under `out_dir` (same relative path). Returns the local path."""
    dest = Path(out_dir) / path
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", file_url(repo_id, path, revision), headers=headers, timeout=timeout_s,
                      follow_redirects=True) as r:
        if r.status_code >= 400:
            r.read()
            raise RuntimeError(f"download of {path} from {repo_id} failed: HTTP {r.status_code} {r.text[:200]}")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def task_file(mcfg: dict, task: str, out_dir: Path, force: bool = False) -> Path:
    """Local path of a task's Parquet file, downloaded first when it is missing."""
    hub = mcfg["hub"]
    if task not in hub["files"]:
        raise KeyError(f"unknown task '{task}' (known: {list(hub['files'])})")
    return download(hub["repo_id"], hub["files"][task], out_dir, hub.get("revision", "main"), force)
