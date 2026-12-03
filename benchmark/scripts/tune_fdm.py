"""Coordinate search over FdmParams on a training window (parallel). Report capture on that window only;
evaluate the chosen parameters out-of-sample separately with `uv run fdm --start ... --end ...`.

    uv run python scripts/tune_fdm.py --start 2026-11-01 --end 2026-11-15
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import pandas as pd

from fdm.cli import run
from fdm.sim import FdmParams
from pfbench.config import Config


def _one(args):
    name, prm, start, end = args
    cfg = Config()
    cfg.solve.threads = 1
    summ, table, _ = run(start, end, cfg, prm, out=None, verbose=False)
    return name, asdict(prm), summ["capture_rate"], summ["fdm_GBP_per_MW_day"], summ["bench_GBP_per_MW_day"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-01")
    ap.add_argument("--end", default="2026-11-15")
    ap.add_argument("--base", default="{}", help="JSON overrides for the starting point")
    ap.add_argument("--grid", default=None, help='JSON {"name": {overrides}} - explicit variants instead')
    a = ap.parse_args()
    base = replace(FdmParams(), **json.loads(a.base))
    grid = {"base": base}
    if a.grid:
        grid.update({n: replace(base, **o) for n, o in json.loads(a.grid).items()})
    for k, vals in ({} if a.grid else {"bm_premia_frac": [0.0, 0.25, 1.0], "bm_floor_premium": [0.0, 15.0],
                    "service_bid_frac": [0.0, 0.25, 0.8], "allow_imbalance": [False], "da_fraction": [0.5],
                    "svc_max_mw": [25.0, 35.0], "vol_scale": [1.3, 1.6]}).items():
        for v in vals:
            if getattr(base, k) != v:
                grid[f"{k}={v}"] = replace(base, **{k: v})
    with ProcessPoolExecutor(min(11, len(grid))) as ex:
        res = list(ex.map(_one, [(n, p, a.start, a.end) for n, p in grid.items()]))
    df = pd.DataFrame([(n, c, f, b) for n, _, c, f, b in res],
                      columns=["variant", "capture", "fdm_GBP_per_MW_day", "bench_GBP_per_MW_day"])
    print(df.sort_values("capture", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
