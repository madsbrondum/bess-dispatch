"""Run the headline benchmark plus sensitivities and write results/scenarios.csv.

    uv run python scripts/scenarios.py                       # yesterday's EFA day
    uv run python scripts/scenarios.py --start 2026-11-01 --end 2026-11-30
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd

from pfbench.config import Config
from pfbench.inputs import build_inputs
from pfbench.model import optimise
from pfbench.report import summarise, write


def scenarios() -> dict[str, Config]:
    base = Config()
    out = {"headline": base}

    def variant(**kw):
        c = copy.deepcopy(base)
        for k, v in kw.items():
            setattr(c.markets, k, v)
        return c

    out["no_bm"] = variant(balancing_mechanism=False)
    out["bm_prorata_1x"] = variant(bm_prorata_multiplier=1.0)
    out["bm_share_100pct_of_pool"] = variant(bm_volume_share=1.0)
    out["no_deliberate_imbalance"] = variant(max_imbalance_mw=0.0)
    out["free_positions_trading_ceiling"] = variant(asset_backed=False)
    out["wholesale_only_da_id"] = variant(balancing_mechanism=False, imbalance=False, services=[])
    out["services_only"] = variant(balancing_mechanism=False, imbalance=False, day_ahead=False, intraday=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    if not (a.start or a.end):
        a.start = a.end = a.date or (pd.Timestamp.now(tz="Europe/London").normalize()
                                     - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    a.start, a.end = a.start or a.end, a.end or a.start
    tag = a.start if a.start == a.end else f"{a.start}_{a.end}"
    root = Path(__file__).resolve().parents[1] / "results" / "scenarios" / tag
    rows, cache = [], {}
    for name, cfg in scenarios().items():
        key = (cfg.markets.bm_pool, cfg.markets.bm_volume_share, cfg.markets.bm_prorata_multiplier)
        if key not in cache:
            cache[key] = build_inputs(a.start, a.end, cfg)
        print(f"== {name}", flush=True)
        res = optimise(cache[key], cfg)
        summ = write(res, cache[key], cfg, root / name) if name == "headline" else summarise(res, cfg)
        if name != "headline":
            (root / name).mkdir(parents=True, exist_ok=True)
            res.to_parquet(root / name / "dispatch.parquet")
        row = {"scenario": name, "total_gbp": summ["total_gbp"], "gbp_per_mw_per_day": summ["gbp_per_mw_per_day"], "gbp_per_mw_per_year": summ["gbp_per_mw_per_year"],
               "cycles_per_day": summ["cycles_per_day"], **summ["revenue_by_market_gbp"]}
        rows.append(row)
        print(f"   GBP/MW/day {summ['gbp_per_mw_per_day']:,.0f}", flush=True)
    df = pd.DataFrame(rows).set_index("scenario")
    df.to_csv(root / "scenarios.csv")
    print(df.T.to_string())


if __name__ == "__main__":
    main()
