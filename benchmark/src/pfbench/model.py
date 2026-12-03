"""Perfect-foresight co-optimisation of a GB BESS across DA, ID, imbalance, BM and EAC response/reserve.

Formulation (per settlement period t, dt = 0.5 h; MW unless stated):

  physical:   dis_t, ch_t in [0, P], dis + ch <= P, optional binary forbids simultaneous charge/discharge
  contract:   C_t = da_t + id_t,  |da|, |id|, |C| <= P   (DA/ID re-trading is allowed, asset-sized)
  BM:         concave pay-as-bid segments; binary: offers OR bids in a settlement period, not both
  FPN:        physical plan, |FPN| <= P.  BOAs are delivered deviations from it:
              dis - ch = FPN + sum offers - sum bids
  asset-backed (default): da, id, imb share the sign of the period's FPN (binary) - no naked spreads
  imbalance:  imb_t = FPN - PN (= metered - contracts - BOAs),  |imb| <= max_imbalance_mw, settled at SIP
  DA is an hourly product: net DA position equal in both half-hours of a clock hour.
  BM: concave price/volume segments from accepted actions (pay-as-bid), s_bm[k]*dt <= vol_k.
  Services r_s (MW): DC/DM/DR are EFA-block products (one decision per 4h block); QR/SR/BR per half-hour.
      dis - ch + sum_up r <= P,     ch - dis + sum_dn r <= P                       (power headroom)
      soc >= Emin + sum_up r*dur/eta,  soc <= Emax - sum_dn r*dur*eta  at both ends of t (energy headroom)
  soc_{t+1} = soc_t + dt*(eta*ch - dis/eta)
  Optional binary u_t: dis <= P*u, ch <= P*(1-u)  (no simultaneous charge/discharge)
  sum dt*dis <= cycles/day * days * usable energy

The horizon is cut at EFA-day boundaries (23:00 UK) so block products never straddle a window edge. Default:
each EFA day solved standalone (SoC 50% -> 50%). Rolling mode: committed days + perfect-foresight lookahead.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import highspy
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import SERVICES, Config
from .data.time import TZ, efa_day

DT = 0.5
EFA_SERVICES = {"DCL", "DCH", "DML", "DMH", "DRL", "DRH"}


# --------------------------------------------------------------------------- sparse LP builder
@dataclass
class _Builder:
    lb: list = field(default_factory=list)
    ub: list = field(default_factory=list)
    cost: list = field(default_factory=list)
    integ: list = field(default_factory=list)
    n: int = 0
    r: list = field(default_factory=list)
    c: list = field(default_factory=list)
    v: list = field(default_factory=list)
    fixed: dict = field(default_factory=dict)   # column index -> value (lb = ub = value)
    rlb: list = field(default_factory=list)
    rub: list = field(default_factory=list)
    m: int = 0

    def var(self, n, lb=0.0, ub=np.inf, cost=0.0, integer=False) -> np.ndarray:
        idx = np.arange(self.n, self.n + n)
        self.lb.append(np.broadcast_to(np.asarray(lb, float), (n,)).copy())
        self.ub.append(np.broadcast_to(np.asarray(ub, float), (n,)).copy())
        self.cost.append(np.broadcast_to(np.asarray(cost, float), (n,)).copy())
        self.integ.append(np.full(n, integer))
        self.n += n
        return idx

    def fix(self, cols, values) -> None:
        """Pin variables to values; NaN entries stay free."""
        for c, v in zip(np.asarray(cols).ravel(), np.asarray(values, float).ravel()):
            if not np.isnan(v):
                self.fixed[int(c)] = float(v)

    def rows(self, terms, lb, ub, m: int):
        """Add m rows. terms: list of (cols[m], coef scalar|array[m]); with m == 1 a term may hold any number of
        columns (a single summed row). Repeated (row, col) entries are summed."""
        ridx = np.arange(self.m, self.m + m)
        for cols, coef in terms:
            cols = np.asarray(cols)
            if cols.size == 0:
                continue
            coef = np.broadcast_to(np.asarray(coef, float), cols.shape)
            rows = ridx if m > 1 or cols.size == 1 else np.full(cols.size, self.m)
            self.r.append(rows); self.c.append(cols); self.v.append(coef)
        self.rlb.append(np.broadcast_to(np.asarray(lb, float), (m,)).copy())
        self.rub.append(np.broadcast_to(np.asarray(ub, float), (m,)).copy())
        self.m += m

    def solve(self, mip_gap: float, time_limit: float, threads: int) -> np.ndarray:
        cat = np.concatenate
        A = sp.csc_matrix((cat(self.v), (cat(self.r), cat(self.c))), shape=(self.m, self.n))
        A.sum_duplicates()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self.n, self.m
        lp.col_cost_ = cat(self.cost)
        lb, ub = cat(self.lb), cat(self.ub)
        if self.fixed:
            idx = np.fromiter(self.fixed.keys(), int)
            val = np.fromiter(self.fixed.values(), float)
            lb[idx] = ub[idx] = val
        lp.col_lower_, lp.col_upper_ = lb, ub
        lp.row_lower_, lp.row_upper_ = cat(self.rlb), cat(self.rub)
        lp.sense_ = highspy.ObjSense.kMaximize
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = self.n, self.m
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        integ = cat(self.integ)
        if integ.any():
            lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous
                               for i in integ]
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("mip_rel_gap", mip_gap)
        h.setOptionValue("time_limit", time_limit)
        if threads:
            h.setOptionValue("threads", threads)
        h.passModel(lp)
        h.run()
        status = h.getModelStatus()
        if status not in (highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kTimeLimit,
                          highspy.HighsModelStatus.kInterrupt):
            raise RuntimeError(f"HiGHS status: {h.modelStatusToString(status)}")
        x = np.asarray(h.getSolution().col_value)
        if x.size != self.n:
            raise RuntimeError(f"No feasible solution found ({h.modelStatusToString(status)})")
        return x


# --------------------------------------------------------------------------- one window
def _solve_window(df: pd.DataFrame, cfg: Config, soc0: float, soc_end: float | None,
                  fixed: dict[str, np.ndarray] | None = None, cycle_budget_mwh: float | None = None,
                  soc_end_value: float | None = None, reserve_shortfall_cost: float | None = None) -> pd.DataFrame:
    """Solve one window. Hooks used by the forecast-driven simulator (fdm):
    fixed:            {"da"|"id"|"svc_<NAME>": per-period values, NaN = free} pinned decisions
    cycle_budget_mwh: discharge-throughput budget for the window (default: cycles/day x days x usable energy)
    soc_end_value:    if set, the terminal SoC target is soft: each MWh short/over costs this many GBP
    reserve_shortfall_cost: if set, service energy headroom is soft (GBP per MWh-period short) - used by the MPC,
                      where committed services may meet a SoC the plan cannot fully protect"""
    b, m, s = cfg.battery, cfg.markets, cfg.solve
    T, P, eta = len(df), b.power_mw, b.eta
    K = m.bm_segments
    B = _Builder()
    Z = np.zeros(T)

    def price(col, enabled=True):
        p = df[col].to_numpy(float) if col in df else np.full(T, np.nan)
        avail = enabled & ~np.isnan(p)
        return np.nan_to_num(p), np.where(avail, P, 0.0)

    p_da, ub_da = price("da", m.day_ahead)
    p_id, ub_id = price("id", m.intraday)
    p_imb, ub_imb = price("sip", m.imbalance)
    deg = b.degradation_cost_per_mwh * DT

    V: dict[str, np.ndarray] = {}

    # --- physical flows
    dis = B.var(T, 0, P, -deg)
    ch = B.var(T, 0, P, 0.0)
    V["dis"], V["ch"] = dis, ch
    B.rows([(dis, 1.0), (ch, 1.0)], -np.inf, P, T)  # valid tightening given no simultaneous ch/dis
    u = None
    if s.binary_no_simultaneous:
        u = B.var(T, 0, 1, 0.0, integer=True)
        B.rows([(dis, 1.0), (u, -P)], -np.inf, 0, T)
        B.rows([(ch, 1.0), (u, P)], -np.inf, P, T)

    # --- contracted wholesale position (PN) = DA + ID, each and the sum within +-P
    V["da"] = B.var(T, -ub_da, ub_da, DT * p_da)
    V["id"] = B.var(T, -ub_id, ub_id, DT * p_id)
    pn = [(V["da"], 1.0), (V["id"], 1.0)]
    B.rows(pn, -P, P, T)

    # DA hourly product: both half-hours of a clock hour carry the same DA position
    hk = df["hour_key"].to_numpy()
    pair = np.where(hk[:-1] == hk[1:])[0]
    if pair.size:
        B.rows([(V["da"][pair], 1.0), (V["da"][pair + 1], -1.0)], 0, 0, pair.size)

    # --- BM: concave pay-as-bid segments, deliverable relative to PN
    bmo, bmb = [], []
    for k in range(K):
        for side, sgn, lst in (("bmo", 1.0, bmo), ("bmb", -1.0, bmb)):
            pk = df[f"{side}_p{k}"].to_numpy(float) if f"{side}_p{k}" in df else Z
            vk = df[f"{side}_v{k}"].to_numpy(float) if f"{side}_v{k}" in df else Z
            ub = np.minimum(P, vk / DT) if m.balancing_mechanism else Z
            V[f"{side}{k}"] = B.var(T, 0, ub, sgn * DT * pk)
            lst.append(V[f"{side}{k}"])

    # a unit is either offered up or bid down within a settlement period, never both
    if m.balancing_mechanism:
        z = B.var(T, 0, 1, 0.0, integer=True)
        B.rows([(c, 1.0) for c in bmo] + [(z, -P)], -np.inf, 0, T)
        B.rows([(c, 1.0) for c in bmb] + [(z, P)], -np.inf, P, T)

    # --- FPN: the physical plan notified to NESO. BOAs move metered output away from FPN and are delivered:
    #     dis - ch = FPN + offers - bids
    V["fpn"] = B.var(T, -P, P, 0.0)
    B.rows([(dis, 1.0), (ch, -1.0), (V["fpn"], -1.0)] + [(c, -1.0) for c in bmo] + [(c, 1.0) for c in bmb],
           0, 0, T)

    # --- imbalance = FPN - contracts (BSC: metered - ECVN - BOAs), settled at the single cash-out price
    imb_cap = P if m.max_imbalance_mw is None else m.max_imbalance_mw
    V["imb"] = B.var(T, np.where(ub_imb > 0, -imb_cap, 0), np.where(ub_imb > 0, imb_cap, 0), DT * p_imb)
    B.rows([(V["imb"], 1.0), (V["fpn"], -1.0), (V["da"], 1.0), (V["id"], 1.0)], 0, 0, T)

    # --- asset-backed: DA, ID and imbalance all point the same way as the FPN in each period, so the physical
    #     MWh is sold (or bought) in whichever market pays best but no naked cross-market spread is possible.
    if m.asset_backed and m.asset_backed_net:
        # net variant (forecast model): the net contract C = da + id and the imbalance share the FPN direction, so
        # a DA position may be unwound in ID but there is still no naked spread against imbalance.
        w = u if u is not None else B.var(T, 0, 1, 0.0, integer=True)
        for terms in ([(V["da"], 1.0), (V["id"], 1.0)], [(V["imb"], 1.0)]):
            B.rows(terms + [(w, -P)], -np.inf, 0, T)
            B.rows(terms + [(w, -P)], -P, np.inf, T)
    elif m.asset_backed:
        # reuse the charge/discharge binary: trading direction == physical direction (free when idle, so
        # FPN-reverts via the BM remain possible). Saves a binary per period - big speed-up.
        w = u if u is not None else B.var(T, 0, 1, 0.0, integer=True)  # 1 = exporting direction
        for k in ("da", "id", "imb"):
            B.rows([(V[k], 1.0), (w, -P)], -np.inf, 0, T)        # x <= P*w
            B.rows([(V[k], 1.0), (w, -P)], -P, np.inf, T)        # x >= -P*(1-w)

    sell_terms, buy_terms = [(dis, 1.0)], [(ch, 1.0)]
    neg = lambda terms: [(c, -np.asarray(v)) for c, v in terms]  # noqa: E731

    # --- services
    up_terms, dn_terms, up_e, dn_e = [], [], [], []
    efa = df["efa_block"].to_numpy()
    blocks, block_of_t = np.unique(efa, return_inverse=True)
    for name, (direction, dur) in SERVICES.items():
        pc, vc = f"{name}_price", f"{name}_vol"
        p = df[pc].to_numpy(float) if pc in df else np.full(T, np.nan)
        vol = df[vc].to_numpy(float) if vc in df else Z
        allowed = name in m.services
        cap = np.where(allowed & ~np.isnan(p), np.minimum(P, m.service_volume_share * vol), 0.0)
        p = np.nan_to_num(p)
        if name in EFA_SERVICES:
            # one MW decision per EFA block; revenue = sum over its half-hours
            rev = np.bincount(block_of_t, weights=p * DT, minlength=len(blocks))
            bcap = np.full(len(blocks), np.inf)
            np.minimum.at(bcap, block_of_t, cap)
            r = B.var(len(blocks), 0, bcap, rev)
            cols_t = r[block_of_t]
        else:
            r = B.var(T, 0, cap, p * DT)
            cols_t = r
        V[f"svc_{name}"] = cols_t
        (up_terms if direction == "up" else dn_terms).append((cols_t, 1.0))
        (up_e if direction == "up" else dn_e).append((cols_t, dur))

    if m.services_from_idle and up_terms:
        cap_s = P if m.service_cap_mw is None else min(P, m.service_cap_mw)
        B.rows(up_terms, -np.inf, cap_s, T)
        B.rows(dn_terms, -np.inf, cap_s, T)

    # power headroom on net export
    if reserve_shortfall_cost is not None and not m.services_from_idle:
        # MPC with baseline-dependent services: they may become undeliverable - penalise rather than fail.
        # (With services_from_idle, idling always satisfies power headroom, so it stays hard.)
        V["hr_short_up"] = B.var(T, 0, np.inf, -reserve_shortfall_cost)
        V["hr_short_dn"] = B.var(T, 0, np.inf, -reserve_shortfall_cost)
        B.rows(sell_terms + neg(buy_terms) + up_terms + [(V["hr_short_up"], -1.0)], -np.inf, P, T)
        B.rows(buy_terms + neg(sell_terms) + dn_terms + [(V["hr_short_dn"], -1.0)], -np.inf, P, T)
    else:
        B.rows(sell_terms + neg(buy_terms) + up_terms, -np.inf, P, T)
        B.rows(buy_terms + neg(sell_terms) + dn_terms, -np.inf, P, T)

    # --- state of charge
    soc = B.var(T + 1, b.e_min, b.e_max)
    B.lb[-1][0] = B.ub[-1][0] = soc0
    if soc_end is not None and soc_end_value is not None:
        short = B.var(1, 0, np.inf, -soc_end_value)
        over = B.var(1, 0, np.inf, -soc_end_value)
        B.rows([(soc[-1:], 1.0), (short, 1.0), (over, -1.0)], soc_end, soc_end, 1)
    elif soc_end is not None:
        B.lb[-1][-1] = max(b.e_min, soc_end)
        if s.daily_reset:  # independent days: finish exactly where the next day starts
            B.ub[-1][-1] = B.lb[-1][-1]
    B.rows([(soc[1:], 1.0), (soc[:-1], -1.0)] + [(c, -DT * eta * np.asarray(v)) for c, v in buy_terms]
           + [(c, DT / eta * np.asarray(v)) for c, v in sell_terms], 0, 0, T)
    # energy headroom at both ends of every period; the window's initial state is given, so period 0 is only
    # checked at its end
    starts = np.arange(1, T)
    for end, rows_t in ((soc[starts], starts), (soc[1:], np.arange(T))):
        n = len(rows_t)
        if n == 0:
            continue
        up_t = [(np.asarray(c)[rows_t], -d / eta) for c, d in up_e]
        dn_t = [(np.asarray(c)[rows_t], d * eta) for c, d in dn_e]
        if reserve_shortfall_cost is not None:
            sl = B.var(n, 0, np.inf, -reserve_shortfall_cost)
            up_t, dn_t = up_t + [(sl, 1.0)], dn_t + [(sl, -1.0)]
        B.rows([(end, 1.0)] + up_t, b.e_min, np.inf, n)
        B.rows([(end, 1.0)] + dn_t, -np.inf, b.e_max, n)

    # --- cycling
    days = T * DT / 24
    budget = cycle_budget_mwh if cycle_budget_mwh is not None else \
        b.max_cycles_per_day * days * (b.e_max - b.e_min)
    B.rows([(dis, DT)], -np.inf, max(budget, 0.0), 1)

    for name, vals in (fixed or {}).items():
        B.fix(V[name], vals)

    x = B.solve(s.mip_rel_gap, s.time_limit_s, s.threads)
    return _extract(df, cfg, V, x, soc)


def _extract(df, cfg, V, x, soc) -> pd.DataFrame:
    m, K = cfg.markets, cfg.markets.bm_segments
    val = lambda cols: x[np.asarray(cols)]  # noqa: E731
    out = pd.DataFrame(index=df.index)
    out["dis_mw"], out["ch_mw"] = val(V["dis"]), val(V["ch"])
    for k in ("da", "id", "imb"):
        out[f"{k}_mw"] = val(V[k])
    out["bm_offer_mw"] = sum(val(V[f"bmo{k}"]) for k in range(K))
    out["bm_bid_mw"] = sum(val(V[f"bmb{k}"]) for k in range(K))
    out["fpn_mw"] = val(V["fpn"])
    out["soc_mwh"] = x[soc[1:]]

    # revenues (GBP) per half-hour
    out["rev_da"] = DT * out["da_mw"] * df["da"].fillna(0)
    out["rev_id"] = DT * out["id_mw"] * df["id"].fillna(0)
    out["rev_imb"] = DT * out["imb_mw"] * df["sip"].fillna(0)
    out["rev_bm_offer"] = sum(DT * val(V[f"bmo{k}"]) * df[f"bmo_p{k}"] for k in range(K))
    out["rev_bm_bid"] = -sum(DT * val(V[f"bmb{k}"]) * df[f"bmb_p{k}"] for k in range(K))
    for name in SERVICES:
        mw = val(V[f"svc_{name}"])
        out[f"{name}_mw"] = mw
        out[f"rev_{name}"] = DT * mw * df[f"{name}_price"].fillna(0).to_numpy() if f"{name}_price" in df else 0.0
    out["degradation_cost"] = -cfg.battery.degradation_cost_per_mwh * DT * out["dis_mw"]
    return out


# --------------------------------------------------------------------------- rolling driver
def _window_bounds(idx: pd.DatetimeIndex) -> np.ndarray:
    """Positions of EFA-day starts (23:00 UK local) - the only places a window may begin/end."""
    local = idx.tz_convert(TZ)
    starts = np.where((local.hour == 23) & (local.minute == 0))[0]
    return np.unique(np.concatenate([[0], starts, [len(idx)]]))


def optimise(df: pd.DataFrame, cfg: Config, verbose: bool = True) -> pd.DataFrame:
    b, s = cfg.battery, cfg.solve
    bounds = _window_bounds(df.index)
    soc0, soc_final = b.energy_mwh * b.soc_init_frac, b.energy_mwh * b.soc_init_frac
    parts, i = [], 0
    while i < len(bounds) - 1:
        j = min(i + s.window_days, len(bounds) - 1)
        k = j if s.daily_reset else min(j + s.lookahead_days, len(bounds) - 1)  # independent days: no lookahead
        a, c, e = bounds[i], bounds[j], bounds[k]
        t0 = time.time()
        res = _solve_window(df.iloc[a:e], cfg, soc0, soc_final)  # terminal target at end of lookahead
        res = res.iloc[: c - a]
        soc0 = soc_final if s.daily_reset else float(res["soc_mwh"].iloc[-1])
        parts.append(res)
        if verbose:
            rev = res.filter(like="rev_").to_numpy().sum() + res["degradation_cost"].sum()
            print(f"  EFA {efa_day(df.index[a:a + 1])[0]} -> {efa_day(df.index[c - 1:c])[0]}: "
                  f"GBP {rev:>12,.0f}  ({time.time() - t0:.1f}s)", flush=True)
        i = j
    return pd.concat(parts)
