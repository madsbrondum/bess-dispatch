"""Forecast-driven (non-anticipative) dispatch of the GB BESS, simulated against realised prices.

Decision timeline for EFA day D (23:00 D-1 -> 23:00 D UK):

  Stage 1  D-1 ~09:00  Day-ahead.  Forecast DA (+ service) prices, co-optimise, submit the DA schedule.
                       It clears at the realised N2EX price (price-taking volume bids).
  Stage 2  D-1 ~14:00  EAC.  DA prices are now public. Re-plan with the DA position fixed and submit service
                       MW at a reservation price = service_bid_frac x forecast clearing price. Accepted only if
                       the realised clearing price >= reservation (pay-as-clear at the realised price).
  Stage 3  every SP k  Gate closure (1h ahead).  MPC over k..end of day with ID / SIP forecasts built from data
                       published by then, DA + services fixed. Commit SP k's ID trade and FPN (imbalance =
                       FPN - contracts, settled at the realised SIP). Then submit BM offer / bid for SP k:
                         price  = max/min of (marginal value of stored energy, ID forecast +/- learned premium)
                         volume = remaining power / energy headroom
                       Accepted pay-as-bid only against realised battery-pool volume that cleared at that price
                       or better (same pool and share as the benchmark). Physical = FPN + offers - bids.

Information discipline: forecasts read only data published before each decision time (see forecast.py).
Simplification: the SoC at the start of SP k is taken as observed (real-time telemetry), including the BM outcome
of SP k-1 which, strictly, is still being delivered when SP k's gate closes.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from pfbench.config import SERVICES, Config
from pfbench.model import DT, EFA_SERVICES, _solve_window

from .forecast import EAC_LEAD, Forecaster, day_start


@dataclass
class FdmParams:
    """Defaults tuned on EFA days 2026-11-01..15 only (scripts/tune_fdm.py); evaluate out-of-sample after."""
    da_fraction: float = 1.0          # share of the stage-1 DA plan committed (rest left for ID)
    service_bid_frac: float = 0.0     # EAC reservation price as a fraction of the forecast clearing price
    bm_floor_premium: float = 5.0     # GBP/MWh margin over the marginal value of stored energy
    bm_premia_frac: float = 1.0       # offers >= ID_fc + frac x learned battery-offer premium (bids mirror)
    allow_imbalance: bool = True      # deliberate imbalance allowed in the intraday MPC
    wv_delta_mwh: float = 5.0         # finite-difference step for the marginal value of stored energy
    svc_max_mw: float = 50.0          # cap on total up (and total down) service MW, leaves room to trade
    vol_scale: float = 2.0            # stretch forecast price shapes around their mean (forecasts are too smooth)
    svc_from_idle: bool = False       # size services deliverable from idle; False = may rely on the scheduled
                                      # baseline (more trading room, delivery risk penalised in the MPC)


def _frame(hist: pd.DataFrame, idx: pd.DatetimeIndex, da, id_, sip, svc_price: pd.DataFrame | None,
           svc_vol: float | dict = 1e4) -> pd.DataFrame:
    """A model input frame built only from the supplied (forecast or known) values. BM is never included."""
    f = pd.DataFrame(index=idx)
    f["da"], f["id"], f["sip"] = np.asarray(da, float), np.asarray(id_, float), np.asarray(sip, float)
    for s in SERVICES:
        f[f"{s}_price"] = svc_price[f"{s}_price"].to_numpy() if svc_price is not None else 0.0
        v = svc_vol[s] if isinstance(svc_vol, dict) else svc_vol
        f[f"{s}_vol"] = v
    for side in ("bmo", "bmb"):  # BM is bid separately (stage 3), never planned with hindsight
        for k in range(10):
            if f"{side}_p{k}" not in hist:
                break
            f[f"{side}_p{k}"] = 0.0
            f[f"{side}_v{k}"] = 0.0
    f["efa_block"] = hist.loc[idx, "efa_block"].to_numpy()
    f["hour_key"] = hist.loc[idx, "hour_key"].to_numpy()
    return f


def _value(res: pd.DataFrame, target: float, tv: float) -> float:
    return float(res.filter(like="rev_").to_numpy().sum() - tv * abs(res["soc_mwh"].iloc[-1] - target))


def simulate_day(day: str, hist: pd.DataFrame, cfg: Config, prm: FdmParams, fc: Forecaster | None = None,
                 verbose: bool = False) -> pd.DataFrame:
    fc = fc or Forecaster(hist)
    b, P, eta = cfg.battery, cfg.battery.power_mw, cfg.battery.eta
    idx = fc._day_rows(day)
    T = len(idx)
    soc_target = b.energy_mwh * b.soc_init_frac
    act = hist.loc[idx]

    base = copy.deepcopy(cfg)
    base.markets.balancing_mechanism = False
    base.markets.asset_backed_net = True
    base.markets.services_from_idle = prm.svc_from_idle
    base.markets.service_cap_mw = prm.svc_max_mw
    base.solve.daily_reset = True

    # ---------------------------------------------------------------- stage 1: day-ahead (D-1 09:00)
    da_fc = fc.da(day)
    da_fc = da_fc.mean() + prm.vol_scale * (da_fc - da_fc.mean())
    svc_fc = fc.services(day)
    f1 = _frame(hist, idx, da_fc, np.nan, np.nan, svc_fc)
    r1 = _solve_window(f1, base, soc_target, soc_target)
    da_commit = (r1["da_mw"] * prm.da_fraction).to_numpy()

    # ---------------------------------------------------------------- stage 2: EAC services (D-1 14:00)
    asof2 = day_start(day) - EAC_LEAD - pd.Timedelta(hours=1)
    rt2 = fc.realtime(day, asof2, idx)
    f2 = _frame(hist, idx, act["da"], rt2["id"], np.nan, svc_fc)
    r2 = _solve_window(f2, base, soc_target, soc_target, fixed={"da": da_commit})
    accepted: dict[str, np.ndarray] = {}
    for s in SERVICES:
        plan = r2[f"{s}_mw"].to_numpy()
        reserve = prm.service_bid_frac * np.nan_to_num(svc_fc[f"{s}_price"].to_numpy(), nan=np.inf)
        real = act[f"{s}_price"].to_numpy()
        ok = ~np.isnan(real) & (real >= reserve) & (act[f"{s}_vol"].to_numpy() > 0)
        accepted[s] = np.where(ok, plan, 0.0)
        if s in EFA_SERVICES:  # one decision per block: accepted or not for the whole block
            blk = act["efa_block"].to_numpy()
            for bk in np.unique(blk):
                m = blk == bk
                accepted[s][m] = accepted[s][m].min()

    # ---------------------------------------------------------------- stage 3: intraday MPC + BM bidding
    cfg3 = copy.deepcopy(base)
    cfg3.solve.time_limit_s, cfg3.solve.mip_rel_gap = 10.0, 2e-2  # re-solved every half-hour anyway
    cfg3.markets.imbalance = prm.allow_imbalance
    up_res = sum(accepted[s] * d / eta for s, (dr, d) in SERVICES.items() if dr == "up")
    dn_res = sum(accepted[s] * d * eta for s, (dr, d) in SERVICES.items() if dr == "dn")
    up_mw = sum(accepted[s] for s, (dr, _) in SERVICES.items() if dr == "up")
    dn_mw = sum(accepted[s] for s, (dr, _) in SERVICES.items() if dr == "dn")
    budget = b.max_cycles_per_day * (b.e_max - b.e_min)
    tv = float(np.nanmean(act["da"]))  # value of energy left vs the 50 % target (known DA average)
    prem_o, prem_b = fc.bm_premia(day)
    K = cfg.markets.bm_segments

    soc, used = soc_target, 0.0
    rec = []
    for k in range(T):
        t = idx[k]
        tg = idx[k:]
        rt = fc.realtime(day, t - pd.Timedelta(hours=1), tg)
        if prm.vol_scale != 1.0:  # stretch the forecast shape beyond the next hour (the next SP is near-known)
            for c in ("id", "sip"):
                v = rt[c].to_numpy().copy()
                mu = np.nanmean(v)
                v[1:] = mu + prm.vol_scale * (v[1:] - mu)
                rt[c] = v
        f3 = _frame(hist, tg, act.loc[tg, "da"], rt["id"], rt["sip"], None,
                    svc_vol={s: 1e4 for s in SERVICES})
        fixed = {"da": da_commit[k:], **{f"svc_{s}": accepted[s][k:] for s in SERVICES}}

        def plan(soc0, rows=slice(None)):
            return _solve_window(f3.iloc[rows], cfg3, soc0, soc_target,
                                 fixed={n: v[rows] for n, v in fixed.items()},
                                 cycle_budget_mwh=budget - used, soc_end_value=tv,
                                 reserve_shortfall_cost=1000.0)

        r = plan(soc)
        row = r.iloc[0]
        fpn, id_k, da_k = row["fpn_mw"], row["id_mw"], da_commit[k]
        soc_plan = float(row["soc_mwh"])

        # marginal value of stored energy after this period (finite differences on the rest of the day)
        if k + 1 < T:
            d = prm.wv_delta_mwh
            rest = slice(1, None)
            v0 = _value(plan(soc_plan, rest), soc_target, tv)
            v_dn = _value(plan(max(b.e_min, soc_plan - d), rest), soc_target, tv)
            v_up = _value(plan(min(b.e_max, soc_plan + d), rest), soc_target, tv)
            wv_dn, wv_up = (v0 - v_dn) / d, (v_up - v0) / d
        else:
            wv_dn = wv_up = tv

        id_fc = float(rt["id"].iloc[0])
        p_o = max(wv_dn / eta + prm.bm_floor_premium, id_fc + prm.bm_premia_frac * prem_o)
        p_b = min(wv_up * eta - prm.bm_floor_premium, id_fc - prm.bm_premia_frac * prem_b)

        x_plan = fpn
        # energy room protects this period's and the next period's committed reserves; conservative per-MW energy
        # (a BM MWh can cost up to 1/eta MWh of SoC, so volume <= room * eta / dt)
        nxt = min(k + 1, T - 1)
        up_need, dn_need = max(up_res[k], up_res[nxt]), max(dn_res[k], dn_res[nxt])
        vol_o = max(0.0, min(P - x_plan - up_mw[k], (soc_plan - b.e_min - up_need) * eta / DT,
                             (budget - used) / DT - max(x_plan, 0.0)))
        vol_b = max(0.0, min(P + x_plan - dn_mw[k], (b.e_max - dn_need - soc_plan) * eta / DT))

        a = act.loc[t]
        pool_o = sum(a[f"bmo_v{j}"] for j in range(K) if a[f"bmo_v{j}"] > 0 and a[f"bmo_p{j}"] >= p_o)
        pool_b = sum(a[f"bmb_v{j}"] for j in range(K) if a[f"bmb_v{j}"] > 0 and a[f"bmb_p{j}"] <= p_b)
        acc_o, acc_b = min(vol_o, pool_o / DT), min(vol_b, pool_b / DT)
        if acc_o > 1e-6 and acc_b > 1e-6:  # never both in one period: keep the more valuable acceptance
            if acc_o * (p_o - wv_dn / eta) >= acc_b * (wv_up * eta - p_b):
                acc_b = 0.0
            else:
                acc_o = 0.0

        x = x_plan + acc_o - acc_b
        dis, ch = max(x, 0.0), max(-x, 0.0)
        soc = soc + DT * (eta * ch - dis / eta)
        used += dis * DT
        rec.append(dict(time=t, da_mw=da_k, id_mw=id_k, fpn_mw=fpn, imb_mw=fpn - da_k - id_k,
                        bm_offer_mw=acc_o, bm_bid_mw=acc_b, bm_offer_price=p_o, bm_bid_price=p_b,
                        dis_mw=dis, ch_mw=ch, soc_mwh=soc, wv_dn=wv_dn, wv_up=wv_up,
                        **{f"{s}_mw": accepted[s][k] for s in SERVICES}))
    return pd.DataFrame(rec).set_index("time")


def simulate(days: list[str], hist: pd.DataFrame, cfg: Config, prm: FdmParams, verbose: bool = True) -> pd.DataFrame:
    fc = Forecaster(hist)
    parts = []
    for d in days:
        t0 = time.time()
        parts.append(simulate_day(d, hist, cfg, prm, fc))
        if verbose:
            print(f"  fdm {d}: {time.time() - t0:.0f}s", flush=True)
    return pd.concat(parts)


def params_dict(prm: FdmParams) -> dict:
    return asdict(prm)
