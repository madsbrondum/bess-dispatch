"""pfbench: perfect-foresight GB BESS benchmark.

  uv run pfbench                                   # yesterday's EFA day (latest with complete data)
  uv run pfbench --date 2026-11-15
  uv run pfbench --start 2026-11-01 --end 2026-11-30   # 30 independent daily benchmarks
  uv run pfbench --start 2026-11-01 --end 2026-11-30 --rolling   # chained, 7d + 2d lookahead
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .config import SERVICES, Config
from .inputs import build_inputs, data_quality
from .model import optimise
from .report import daily, write


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=None, help="single EFA day (default: yesterday)")
    ap.add_argument("--start", default=None, help="first EFA day of a range")
    ap.add_argument("--end", default=None, help="last EFA day of a range (inclusive)")
    ap.add_argument("--rolling", action="store_true",
                    help="chain days (SoC carried, 7-day windows + 2-day lookahead) instead of independent days")
    ap.add_argument("--out", default=None, help="output dir (default results/<start>[_<end>])")
    ap.add_argument("--power", type=float, default=50.0)
    ap.add_argument("--energy", type=float, default=100.0)
    ap.add_argument("--rte", type=float, default=0.88)
    ap.add_argument("--cycles", type=float, default=2.0, help="max cycles/day (window average)")
    ap.add_argument("--deg-cost", type=float, default=0.0, help="GBP per MWh discharged")
    ap.add_argument("--services", default=",".join(SERVICES), help="comma list of EAC products allowed")
    ap.add_argument("--no-services", action="store_true")
    ap.add_argument("--free-positions", action="store_true",
                    help="allow naked DA/ID/imbalance spreads (trading-desk ceiling, not asset value)")
    ap.add_argument("--no-bm", action="store_true")
    ap.add_argument("--bm-pool", choices=["battery", "all"], default="battery",
                    help="BM actions the unit may displace: battery-accepted only (default) or whole stack")
    ap.add_argument("--bm-multiplier", type=float, default=5.0,
                    help="BM volume = this x the unit's pro-rata share of battery-fleet accepted volume")
    ap.add_argument("--bm-share", type=float, default=None,
                    help="override: absolute share of the pool's accepted volume per SP (e.g. 1.0 = all of it)")
    ap.add_argument("--no-imbalance", action="store_true")
    ap.add_argument("--max-imbalance", type=float, default=None, help="MW cap on deliberate imbalance")
    ap.add_argument("--no-intraday", action="store_true")
    ap.add_argument("--no-dayahead", action="store_true")
    ap.add_argument("--lp", action="store_true", help="drop the no-simultaneous charge/discharge binaries")
    a = ap.parse_args(argv)
    if a.start or a.end:
        a.start, a.end = a.start or a.end, a.end or a.start
    else:
        a.start = a.end = a.date or (pd.Timestamp.now(tz="Europe/London").normalize()
                                     - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    cfg = Config()
    cfg.battery.power_mw, cfg.battery.energy_mwh, cfg.battery.rte = a.power, a.energy, a.rte
    cfg.battery.max_cycles_per_day, cfg.battery.degradation_cost_per_mwh = a.cycles, a.deg_cost
    m = cfg.markets
    m.max_imbalance_mw = a.max_imbalance
    m.services = [] if a.no_services else [s for s in a.services.split(",") if s]
    m.bm_pool, m.bm_volume_share, m.bm_prorata_multiplier = a.bm_pool, a.bm_share, a.bm_multiplier
    m.asset_backed = not a.free_positions
    m.balancing_mechanism, m.imbalance = not a.no_bm, not a.no_imbalance
    m.intraday, m.day_ahead = not a.no_intraday, not a.no_dayahead
    cfg.solve.binary_no_simultaneous = not a.lp
    if a.rolling:
        cfg.solve.window_days, cfg.solve.lookahead_days, cfg.solve.daily_reset = 7, 2, False

    out = Path(a.out or Path(__file__).resolve().parents[2] / "results" / (a.start if a.start == a.end else f"{a.start}_{a.end}"))
    t0 = time.time()
    print(f"Building inputs for EFA days {a.start} -> {a.end} (cached under data/cache) ...", flush=True)
    df = build_inputs(a.start, a.end, cfg)
    print(data_quality(df).to_string(), flush=True)
    print("Optimising ...", flush=True)
    res = optimise(df, cfg)
    summ = write(res, df, cfg, out)
    print(daily(res, cfg).T.to_string())
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, indent=2))
    print(f"Wrote {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
