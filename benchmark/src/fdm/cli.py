"""fdm: forecast-driven GB BESS dispatch, scored against the perfect-foresight benchmark on the same days.

  uv run fdm                                   # yesterday's EFA day
  uv run fdm --date 2026-11-20
  uv run fdm --start 2026-11-16 --end 2026-11-30
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd

from pfbench.config import Config
from pfbench.data.time import efa_day
from pfbench.inputs import build_inputs
from pfbench.model import optimise
from pfbench.report import dispatch_chart
from pfbench.score import score

from .forecast import Forecaster
from .sim import FdmParams, simulate_day

HISTORY_DAYS = 15  # forecasts look back at most 14 days


def run(start: str, end: str, cfg: Config, prm: FdmParams, out: Path | None = None, verbose: bool = True):
    h0 = (pd.Timestamp(start) - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    hist = build_inputs(h0, end, cfg)
    if hist.loc[fc_rows := hist.index[-1:], "sip"].isna().all():
        raise SystemExit(f"Data for {end} is not complete yet (settlement data lands on D+1).")
    fc = Forecaster(hist)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end)]
    rows, frames = [], []
    for d in days:
        t0 = time.time()
        idx = fc._day_rows(d)
        inp = hist.loc[idx]
        bench = score(optimise(inp, cfg, verbose=False), inp, cfg)
        disp = simulate_day(d, hist, cfg, prm, fc)
        mine, frame = score(disp, inp, cfg, return_frame=True)
        frames.append(frame.join(disp[["bm_offer_price", "bm_bid_price"]]))
        P = cfg.battery.power_mw
        row = {"efa_day": d,
               "bench_GBP_per_MW_day": bench["total_gbp"] / P, "fdm_GBP_per_MW_day": mine["total_gbp"] / P,
               "bench_GBP_per_MW_yr": bench["total_gbp"] / P * 365, "fdm_GBP_per_MW_yr": mine["total_gbp"] / P * 365,
               "capture": mine["total_gbp"] / bench["total_gbp"] if bench["total_gbp"] else float("nan"),
               "fdm_cycles": mine["cycles_per_day"], "end_soc_mwh": float(disp["soc_mwh"].iloc[-1]),
               **{f"fdm_{k}": v for k, v in mine["revenue_by_market_gbp"].items()},
               **{f"bench_{k}": v for k, v in bench["revenue_by_market_gbp"].items()},
               "feasibility_issues": sum(v > 1e-6 for v in mine["feasibility"].values())}
        rows.append(row)
        if verbose:
            print(f"  {d}: bench £{row['bench_GBP_per_MW_day']:,.0f}/MW  fdm £{row['fdm_GBP_per_MW_day']:,.0f}/MW"
                  f"  capture {row['capture']:.1%}  ({time.time() - t0:.0f}s)", flush=True)
    table = pd.DataFrame(rows).set_index("efa_day")
    res = pd.concat(frames)
    tot_b, tot_f = table["bench_GBP_per_MW_day"].sum(), table["fdm_GBP_per_MW_day"].sum()
    summary = {
        "efa_days": f"{days[0]} to {days[-1]}", "days": len(days),
        "bench_GBP_per_MW_day": round(tot_b / len(days), 1), "fdm_GBP_per_MW_day": round(tot_f / len(days), 1),
        "bench_GBP_per_MW_yr": round(tot_b / len(days) * 365), "fdm_GBP_per_MW_yr": round(tot_f / len(days) * 365),
        "capture_rate": round(tot_f / tot_b, 4),
        "days_with_feasibility_issues": int((table["feasibility_issues"] > 0).sum()),
        "params": asdict(prm),
    }
    if out:
        out.mkdir(parents=True, exist_ok=True)
        table.round(2).to_csv(out / "daily.csv")
        res.to_parquet(out / "dispatch.parquet")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        if len(days) <= 7:
            dispatch_chart(res, hist.loc[res.index], cfg, out / "dispatch.png", title="Forecast-driven dispatch")
    return summary, table, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date"); ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--out")
    for f in fields(FdmParams):
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default) if not isinstance(f.default, bool)
                        else (lambda v: v.lower() in ("1", "true", "yes")), default=f.default)
    a = ap.parse_args(argv)
    if a.start or a.end:
        a.start, a.end = a.start or a.end, a.end or a.start
    else:
        a.start = a.end = a.date or (pd.Timestamp.now(tz="Europe/London").normalize()
                                     - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    prm = FdmParams(**{f.name: getattr(a, f.name) for f in fields(FdmParams)})
    tag = a.start if a.start == a.end else f"{a.start}_{a.end}"
    out = Path(a.out) if a.out else Path(__file__).resolve().parents[2] / "results" / "fdm" / tag
    summary, table, _ = run(a.start, a.end, Config(), prm, out)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
