"""Summaries and charts of a benchmark run."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import SERVICES, Config
from .data.time import TZ, efa_day

MARKET_GROUPS = {
    "Day-ahead (N2EX)": ["rev_da"],
    "Intraday (MID)": ["rev_id"],
    "Imbalance (SIP)": ["rev_imb"],
    "BM offers": ["rev_bm_offer"],
    "BM bids": ["rev_bm_bid"],
    "Dynamic Containment": ["rev_DCL", "rev_DCH"],
    "Dynamic Moderation": ["rev_DML", "rev_DMH"],
    "Dynamic Regulation": ["rev_DRL", "rev_DRH"],
    "Quick Reserve": ["rev_PQR", "rev_NQR"],
    "Slow Reserve": ["rev_PSR", "rev_NSR"],
    "Balancing Reserve": ["rev_PBR", "rev_NBR"],
    "Degradation cost": ["degradation_cost"],
}


def summarise(res: pd.DataFrame, cfg: Config) -> dict:
    b = cfg.battery
    days = len(res) * 0.5 / 24
    by_market = {k: float(res[[c for c in v if c in res]].to_numpy().sum()) for k, v in MARKET_GROUPS.items()}
    total = sum(by_market.values())
    dis_mwh = float(res["dis_mw"].sum() * 0.5)
    return {
        "efa_days": f"{efa_day(res.index[:1])[0]} to {efa_day(res.index[-1:])[0]}",
        "period_utc": f"{res.index[0]:%Y-%m-%d %H:%M} to {res.index[-1] + pd.Timedelta(minutes=30):%Y-%m-%d %H:%M}",
        "days": round(days, 2),
        "total_gbp": round(total, 0),
        "gbp_per_mw_per_year": round(total / b.power_mw * 365 / days, 0),
        "gbp_per_mw_per_day": round(total / b.power_mw / days, 2),
        "revenue_by_market_gbp": {k: round(v, 0) for k, v in by_market.items()},
        "discharge_mwh": round(dis_mwh, 0),
        "cycles_per_day": round(dis_mwh / ((b.e_max - b.e_min)) / days, 3),
        "avg_service_mw": {s: round(float(res[f"{s}_mw"].mean()), 2) for s in SERVICES},
        "config": cfg.to_dict(),
    }


def by_market(res: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({k: res[[c for c in v if c in res]].sum(axis=1) for k, v in MARKET_GROUPS.items()})


def daily(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    g = by_market(res).groupby(efa_day(res.index)).sum()
    g.index.name = "efa_day"
    g["Total"] = g.sum(axis=1)
    g["GBP/MW/day"] = g["Total"] / cfg.battery.power_mw
    g["GBP/MW/yr"] = g["GBP/MW/day"] * 365  # annualised
    g["cycles"] = res["dis_mw"].groupby(efa_day(res.index)).sum().values * 0.5 / (
        cfg.battery.e_max - cfg.battery.e_min)
    return g.round(2)


def monthly(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = daily(res, cfg)
    m = d.drop(columns=["GBP/MW/day", "GBP/MW/yr", "cycles"]).groupby(d.index.str[:7]).sum()
    m["GBP/MW/yr (annualised)"] = m["Total"] / cfg.battery.power_mw * 365 / d.groupby(d.index.str[:7]).size()
    return m.round(0)


def write(res: pd.DataFrame, inputs: pd.DataFrame, cfg: Config, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    summ = summarise(res, cfg)
    res.to_parquet(out / "dispatch.parquet")
    res.round(4).to_csv(out / "dispatch.csv")
    inputs.to_parquet(out / "inputs.parquet")
    day = daily(res, cfg)
    day.to_csv(out / "daily.csv")
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    if len(day) <= 7:
        dispatch_chart(res, inputs, cfg, out / "dispatch.png")
    if len(day) > 31:
        mon = monthly(res, cfg)
        mon.to_csv(out / "monthly.csv")
        _monthly_chart(mon, out)
    return summ


# reference categorical palette (fixed slot order), text inks and surface
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.label.set_color(INK2)


def dispatch_chart(res: pd.DataFrame, inputs: pd.DataFrame, cfg: Config, path: Path,
                   title: str = "Perfect-foresight dispatch") -> None:
    """Four stacked panels on a shared UK-time axis: prices, energy position by market, service MW, SoC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    t = res.index.tz_convert(TZ).tz_localize(None)
    w = 0.5 / 24 * 0.86  # bar width (days) leaves a surface gap between half-hours
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True,
                            gridspec_kw={"height_ratios": [1.1, 1.3, 1.1, 0.8]})
    a0, a1, a2, a3 = axs

    for i, (col, lab) in enumerate((("da", "Day-ahead (N2EX)"), ("id", "Intraday (MID)"), ("sip", "Imbalance (SIP)"))):
        a0.step(t, inputs[col].reindex(res.index), where="post", color=SERIES[i], lw=2, label=lab)
    a0.set_ylabel("£/MWh")
    a0.set_title("Prices", loc="left", fontsize=10, color=INK)

    parts = [("DA", res["da_mw"]), ("ID", res["id_mw"]), ("Imbalance", res["imb_mw"]),
             ("BM (offers − bids)", res["bm_offer_mw"] - res["bm_bid_mw"])]
    pos, neg = pd.Series(0.0, index=res.index), pd.Series(0.0, index=res.index)
    for i, (lab, v) in enumerate(parts):
        up, dn = v.clip(lower=0), v.clip(upper=0)
        a1.bar(t, up, w, bottom=pos, color=SERIES[i], label=lab, align="edge", edgecolor="white", linewidth=0.5)
        a1.bar(t, dn, w, bottom=neg, color=SERIES[i], align="edge", edgecolor="white", linewidth=0.5)
        pos, neg = pos + up, neg + dn
    a1.step(t, res["dis_mw"] - res["ch_mw"], where="post", color=INK, lw=2, label="Metered (export +)")
    a1.axhline(0, color=INK2, lw=0.6)
    a1.set_ylabel("MW")
    a1.set_title("Energy position by market (export +, import −)", loc="left", fontsize=10, color=INK)

    groups = [("DC", "DCL", "DCH"), ("DM", "DML", "DMH"), ("DR", "DRL", "DRH"),
              ("Quick Reserve", "PQR", "NQR"), ("Slow Reserve", "PSR", "NSR"), ("Balancing Reserve", "PBR", "NBR")]
    pos, neg = pd.Series(0.0, index=res.index), pd.Series(0.0, index=res.index)
    for i, (lab, u, d) in enumerate(groups):
        up, dn = res[f"{u}_mw"], -res[f"{d}_mw"]
        if up.abs().sum() + dn.abs().sum() < 1e-6:
            continue
        a2.bar(t, up, w, bottom=pos, color=SERIES[i], label=lab, align="edge", edgecolor="white", linewidth=0.5)
        a2.bar(t, dn, w, bottom=neg, color=SERIES[i], align="edge", edgecolor="white", linewidth=0.5)
        pos, neg = pos + up, neg + dn
    a2.axhline(0, color=INK2, lw=0.6)
    a2.set_ylabel("MW")
    a2.set_title("Reserved service capacity (up / low-freq +, down / high-freq −)", loc="left", fontsize=10, color=INK)

    a3.step(t, res["soc_mwh"], where="post", color=SERIES[0], lw=2)
    a3.axhspan(cfg.battery.e_min, cfg.battery.e_max, color=GRID, alpha=0.35, lw=0)
    a3.set_ylim(0, cfg.battery.energy_mwh)
    a3.set_ylabel("MWh")
    a3.set_title("State of charge (end of period; shaded = usable window)", loc="left", fontsize=10, color=INK)

    for ax in axs:
        _style(ax)
        if ax is not a3:
            ax.legend(fontsize=8, frameon=False, ncol=6, loc="upper left", bbox_to_anchor=(0, -0.02 if ax is a3 else 1.0),
                      labelcolor=INK)
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    tot = res.filter(like="rev_").to_numpy().sum() + res["degradation_cost"].sum()
    fig.suptitle(f"{title} — EFA day {efa_day(res.index[:1])[0]}"
                 + (f" to {efa_day(res.index[-1:])[0]}" if efa_day(res.index[:1])[0] != efa_day(res.index[-1:])[0] else "")
                 + f"   |   net £{tot:,.0f}  (£{tot / cfg.battery.power_mw:,.0f}/MW)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def _monthly_chart(mon: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [c for c in mon.columns if c not in ("Total", "GBP/MW/yr (annualised)") and mon[c].abs().sum() > 0]
    fig, ax = plt.subplots(figsize=(11, 5))
    (mon[cols] / 1e3).plot(kind="bar", stacked=True, ax=ax, colormap="tab20", width=0.8)
    ax.plot(range(len(mon)), mon["Total"] / 1e3, "k_", markersize=22, mew=2, label="Net total")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("GBP thousand")
    ax.set_title("Perfect-foresight revenue stack by month")
    ax.legend(fontsize=8, ncol=2, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "monthly_stack.png", dpi=130)
    plt.close(fig)
