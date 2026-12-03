"""Small HTTP helper with retries + a parquet cache directory."""
from __future__ import annotations

import time
from pathlib import Path

import requests

USER_AGENT = "pfbench/0.1 (GB BESS perfect-foresight benchmark)"
_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache"


def get_json(url: str, params: dict | None = None, retries: int = 6, timeout: int = 60) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code} for {r.url}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:  # ValueError: bad JSON
            last = e
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"GET failed after {retries} attempts: {url} {params}") from last


def cache_path(*parts: str) -> Path:
    p = CACHE_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
