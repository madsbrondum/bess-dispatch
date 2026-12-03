"""Score any dispatch (e.g. your forecast-driven model) on the same prices and rules as the benchmark.

    from pfbench.score import score
    report = score(my_dispatch, inputs, cfg)          # inputs = results/.../inputs.parquet

`my_dispatch` is indexed like the inputs (UTC settlement-period starts) and may contain any of:
    dis_mw, ch_mw, da_mw, id_mw, bm_offer_mw, bm_bid_mw, <SERVICE>_mw (DCL, DCH, ... NBR)
Missing columns are treated as zero. Imbalance is derived (FPN - contracts) exactly as in the model.

BM: if `bm_offer_price` / `bm_bid_price` columns are given, BM volume is paid pay-as-bid at those prices and
may only come from pool volume that cleared at that price or better (an offer at p is accepted only against
pool segments priced >= p; a bid at p only against segments priced <= p). Without price columns, volume is
valued best-first on the pool segments (how the perfect-foresight benchmark is valued).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SERVICES, Config
from .model import DT
from .report import summarise


def _fill_segments(mw: np.ndarray, df: pd.DataFrame, side: str, K: int) -> np.ndarray:
    """Value BM volume by filling the per-SP price segments best-first (same as the optimiser)."""
    left = mw * DT
    rev = np.zeros(len(df))
    for k in range(K):
        v = df[f"{side}_v{k}"].to_numpy()
        p = df[f"{side}_p{k}"].to_numpy()
        take = np.minimum(left, v)
        rev += take * p
        left = left - take
    return rev, left  # left > 0 => volume NESO did not accept (infeasible claim)


def _pay_as_bid(mw: np.ndarray, price: np.ndarray, df: pd.DataFrame, side: str, K: int):
    """Revenue (volume x own price) and volume claimed beyond what cleared at that price or better."""
    avail = np.zeros(len(df))
    for k in range(K):
        p, v = df[f"{side}_p{k}"].to_numpy(), df[f"{side}_v{k}"].to_numpy()
        ok = (p >= price) if side == "bmo" else (p <= price)
        avail += np.where(ok & (v > 0), v, 0.0)
    vol = mw * DT
    return vol * price, np.clip(vol - avail, 0, None)


def score(dispatch: pd.DataFrame, inputs: pd.DataFrame, cfg: Config, return_frame: bool = False):
    b, K = cfg.battery, cfg.markets.bm_segments
    d = dispatch.reindex(inputs.index).fillna(0.0)
    g = lambda c: d[c].to_numpy(float) if c in d else np.zeros(len(d))  # noqa: E731
    dis, ch, da, idm = g("dis_mw"), g("ch_mw"), g("da_mw"), g("id_mw")
    bmo, bmb = g("bm_offer_mw"), g("bm_bid_mw")
    fpn = dis - ch - bmo + bmb
    imb = fpn - da - idm

    out = pd.DataFrame(index=inputs.index)
    out["dis_mw"], out["ch_mw"], out["da_mw"], out["id_mw"], out["imb_mw"], out["fpn_mw"] = dis, ch, da, idm, imb, fpn
    out["bm_offer_mw"], out["bm_bid_mw"] = bmo, bmb
    out["rev_da"] = DT * da * inputs["da"].fillna(0).to_numpy()
    out["rev_id"] = DT * idm * inputs["id"].fillna(0).to_numpy()
    out["rev_imb"] = DT * imb * inputs["sip"].fillna(0).to_numpy()
    if "bm_offer_price" in d or "bm_bid_price" in d:
        ro, uo = _pay_as_bid(bmo, g("bm_offer_price"), inputs, "bmo", K)
        rb, ub = _pay_as_bid(bmb, g("bm_bid_price"), inputs, "bmb", K)
    else:
        ro, uo = _fill_segments(bmo, inputs, "bmo", K)
        rb, ub = _fill_segments(bmb, inputs, "bmb", K)
    out["rev_bm_offer"], out["rev_bm_bid"] = ro, -rb
    for s in SERVICES:
        mw = g(f"{s}_mw")
        out[f"{s}_mw"] = mw
        out[f"rev_{s}"] = DT * mw * inputs[f"{s}_price"].fillna(0).to_numpy()
    out["degradation_cost"] = -b.degradation_cost_per_mwh * DT * dis

    # feasibility diagnostics (reported, not enforced)
    soc = b.energy_mwh * b.soc_init_frac + np.cumsum(DT * (b.eta * ch - dis / b.eta))
    out["soc_mwh"] = soc
    up = sum(g(f"{s}_mw") for s, (dr, _) in SERVICES.items() if dr == "up")
    dn = sum(g(f"{s}_mw") for s, (dr, _) in SERVICES.items() if dr == "dn")
    issues = {
        "soc_below_min_periods": int((soc < b.e_min - 1e-3).sum()),
        "soc_above_max_periods": int((soc > b.e_max + 1e-3).sum()),
        "power_headroom_breaches": int(((dis - ch + up) > b.power_mw + 1e-3).sum()
                                       + ((ch - dis + dn) > b.power_mw + 1e-3).sum()),
        "bm_volume_not_in_pool_mwh": float(uo.sum() + ub.sum()),
        "naked_spread_periods": int((((da + idm) * imb) < -1e-6).sum()),
        "imbalance_over_cap_periods": int((np.abs(imb) > (cfg.markets.max_imbalance_mw
                                                          if cfg.markets.max_imbalance_mw is not None
                                                          else b.power_mw) + 1e-6).sum()),
    }
    summ = summarise(out, cfg)
    summ["feasibility"] = issues
    return (summ, out) if return_frame else summ


def capture_rate(mine: dict, benchmark: dict) -> float:
    return mine["total_gbp"] / benchmark["total_gbp"]
