"""Assemble one half-hourly UTC frame of every price/volume the optimiser sees."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SERVICES, Config
from .data import elexon, neso
from .data.time import efa_block_id, efa_day_index

DT = 0.5


def bm_segments(stack: pd.DataFrame, idx: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """Turn the accepted-action stack into K (price, MWh) segments per SP and side.

    Offers: most expensive accepted volume first (what a perfectly-informed offer just below would displace).
    Bids:   cheapest accepted bid volume first (battery pays this price to charge; negative => gets paid)."""
    m, b = cfg.markets, cfg.battery
    K = m.bm_segments
    seg = b.power_mw * DT / K                    # MWh per segment
    out = {f"{s}_{q}{k}": np.zeros(len(idx)) for s in ("bmo", "bmb") for q in ("p", "v") for k in range(K)}
    pos = pd.Series(np.arange(len(idx)), index=idx)
    st = stack[stack["volume"] > 0].copy()
    if m.bm_pool == "battery":
        st = st[st["bmu"].isin(elexon.battery_bmus())]
    elif m.bm_pool != "all":
        raise ValueError(m.bm_pool)
    if not m.bm_include_cadl_flagged:
        st = st[~st["cadl_flag"]]
    st = st[(st["side"] == "bid") | m.bm_include_so_flagged_offers | ~st["so_flag"]]
    st = st[(st["side"] == "offer") | m.bm_include_so_flagged_bids | ~st["so_flag"]]
    share = m.bm_volume_share
    if share is None:
        fleet = elexon.battery_fleet_mw() if m.bm_pool == "battery" else np.nan
        if not np.isfinite(fleet):
            raise ValueError("pro-rata BM share needs bm_pool='battery'; set bm_volume_share explicitly")
        share = min(1.0, m.bm_prorata_multiplier * b.power_mw / fleet)
    m.bm_volume_share_used = float(share)
    st["volume"] *= share
    st = st[st["time"].isin(idx)]
    for (t, side), g in st.groupby(["time", "side"], sort=False):
        g = g.sort_values("price", ascending=(side == "bid"))
        p, v = g["price"].to_numpy(), g["volume"].to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(v)])
        i = pos[t]
        key = "bmo" if side == "offer" else "bmb"
        for k in range(K):
            lo, hi = k * seg, (k + 1) * seg
            take = np.clip(np.minimum(cum[1:], hi) - np.maximum(cum[:-1], lo), 0, None)
            tv = take.sum()
            if tv <= 1e-9:
                break
            out[f"{key}_p{k}"][i] = float((p * take).sum() / tv)
            out[f"{key}_v{k}"][i] = float(tv)
    return pd.DataFrame(out, index=idx)


def build_inputs(start: str, end: str, cfg: Config) -> pd.DataFrame:
    """Inputs for EFA days start..end (23:00 UK on the eve of `start` to 23:00 UK on `end`)."""
    idx = efa_day_index(start, end)
    start = (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # settlement days to fetch
    df = pd.DataFrame(index=idx)
    df["da"] = neso.fetch_da(start, end).reindex(idx)
    df["id"] = elexon.fetch_mid(start, end)["price"].reindex(idx)
    df["sip"] = elexon.fetch_system_prices(start, end)["systemSellPrice"].reindex(idx)
    # MID is volume-weighted; a zero-volume period reports 0 - treat as missing.
    mid = elexon.fetch_mid(start, end).reindex(idx)
    df.loc[mid["volume"].fillna(0) <= 0, "id"] = np.nan

    eac = neso.fetch_eac(start, end).reindex(idx)
    for s in SERVICES:
        df[f"{s}_price"] = eac.get(f"{s}_price", pd.Series(np.nan, index=idx))
        df[f"{s}_vol"] = eac.get(f"{s}_vol", pd.Series(0.0, index=idx)).fillna(0.0)

    df = df.join(bm_segments(elexon.fetch_bm_stack(start, end), idx, cfg))
    df["efa_block"] = efa_block_id(idx)
    df["hour_key"] = idx.floor("h")  # DA hourly product: both half-hours share one position
    return df


def data_quality(df: pd.DataFrame) -> pd.Series:
    cols = ["da", "id", "sip"] + [c for c in df.columns if c.endswith("_price") and c[:3] in SERVICES]
    return df[cols].isna().mean().rename("missing_share")
