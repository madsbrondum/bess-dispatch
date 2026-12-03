"""Elexon Insights (BMRS) public API: MID (intraday), system prices (imbalance), settlement stack (BM)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .http import cache_path, get_json
from .time import dates, n_periods, sp_start_utc

BASE = "https://data.elexon.co.uk/bmrs/api/v1"


# ---------------------------------------------------------------- intraday (MID)
def fetch_mid(start: str, end: str, provider: str = "APXMIDP") -> pd.DataFrame:
    """Market Index Data (EPEX/APX half-hourly intraday reference price), cached per month."""
    out = []
    for month in pd.period_range(start, end, freq="M"):
        p = cache_path("elexon", "mid", f"{provider}_{month}.parquet")
        if p.exists() and month < pd.Period(pd.Timestamp.utcnow().tz_localize(None), "M"):
            out.append(pd.read_parquet(p))
            continue
        frames = []
        a = month.start_time - pd.Timedelta(days=1)
        b = month.end_time + pd.Timedelta(days=1)
        for s in pd.date_range(a, b, freq="7D"):
            e = min(s + pd.Timedelta(days=7), b)
            js = get_json(f"{BASE}/balancing/pricing/market-index",
                          {"from": s.strftime("%Y-%m-%dT%H:%MZ"), "to": e.strftime("%Y-%m-%dT%H:%MZ"),
                           "dataProviders": provider, "format": "json"})
            frames.append(pd.DataFrame(js["data"]))
        df = pd.concat(frames, ignore_index=True)
        df["time"] = pd.to_datetime(df["startTime"], utc=True)
        df = (df[["time", "price", "volume"]].drop_duplicates("time")
              .set_index("time").sort_index())
        df = df[(df.index >= pd.Timestamp(month.start_time, tz="UTC") - pd.Timedelta(hours=1))
                & (df.index < pd.Timestamp(month.end_time, tz="UTC") + pd.Timedelta(hours=1))]
        df.to_parquet(p)
        out.append(df)
    df = pd.concat(out)
    return df[~df.index.duplicated()].sort_index()


# ---------------------------------------------------------------- imbalance (system prices)
def _sysprice_day(d: str) -> pd.DataFrame:
    p = cache_path("elexon", "sysprice", f"{d}.parquet")
    if p.exists():
        return pd.read_parquet(p)
    js = get_json(f"{BASE}/balancing/settlement/system-prices/{d}")
    df = pd.DataFrame(js["data"])
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["startTime"], utc=True)
    df = df[["time", "systemSellPrice", "systemBuyPrice", "netImbalanceVolume"]].set_index("time")
    if len(df) == n_periods(d):  # only cache complete days
        df.to_parquet(p)
    return df


def fetch_system_prices(start: str, end: str, workers: int = 8) -> pd.DataFrame:
    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(_sysprice_day, dates(start, end)))
    return pd.concat([f for f in frames if not f.empty]).sort_index()


# ---------------------------------------------------------------- BM (settlement stack)
_STACK_COLS = ["sp", "side", "bmu", "price", "volume", "so_flag", "cadl_flag"]


def _stack_sp(d: str, sp: int, side: str) -> pd.DataFrame:
    js = get_json(f"{BASE}/balancing/settlement/stack/all/{side}/{d}/{sp}")
    df = pd.DataFrame(js.get("data", []))
    if df.empty:
        return pd.DataFrame(columns=_STACK_COLS)
    return pd.DataFrame({
        "sp": sp, "side": side, "bmu": df["id"],
        "price": df["originalPrice"].astype(float),
        "volume": df["volume"].astype(float).abs(),          # MWh accepted in the SP
        "so_flag": df["soFlag"].fillna(False).astype(bool),   # system (constraint) flagged
        "cadl_flag": df["cadlFlag"].fillna(False).astype(bool),
    })


def _stack_day(d: str) -> pd.DataFrame:
    p = cache_path("elexon", "stack", f"{d}.parquet")
    if p.exists():
        return pd.read_parquet(p)
    n = n_periods(d)
    frames = [_stack_sp(d, sp, side) for sp in range(1, n + 1) for side in ("offer", "bid")]
    df = pd.concat(frames, ignore_index=True)
    df["time"] = [sp_start_utc(d, sp) for sp in df["sp"]]
    df.to_parquet(p)
    return df


def fetch_bm_stack(start: str, end: str, workers: int = 8) -> pd.DataFrame:
    """Accepted BM actions per SP (the ISPSTACK used in cash-out). ~96 calls/day, cached per day."""
    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(_stack_day, dates(start, end)))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- BMU reference
_BATTERY_NAME = r"(?i)batt|bess|storage|energy\s*park|power\s*reserve"
_BATTERY_ID = r"^[TE]_[A-Z0-9]{3,6}B-\d+$"   # convention used by most transmission/embedded battery BMUs


def fetch_bmu_reference() -> pd.DataFrame:
    p = cache_path("elexon", "bmunits.parquet")
    if p.exists():
        return pd.read_parquet(p)
    df = pd.DataFrame(get_json(f"{BASE}/reference/bmunits/all"))
    df = df[df["elexonBmUnit"].notna()].drop_duplicates("elexonBmUnit")
    keep = ["elexonBmUnit", "bmUnitName", "fuelType", "leadPartyName", "generationCapacity",
            "demandCapacity", "gspGroupId"]
    df = df[keep].reset_index(drop=True)
    df.to_parquet(p)
    return df


def battery_bmus() -> set[str]:
    """Heuristic battery BMU set: name mentions battery/BESS/storage or ID follows the xxxxB-n convention.
    Pumped storage (fuelType PS) and other typed thermal/renewable units are excluded."""
    ref = fetch_bmu_reference()
    untyped = ref["fuelType"].isna() | (ref["fuelType"] == "OTHER")
    by_name = ref["bmUnitName"].fillna("").str.contains(_BATTERY_NAME, regex=True)
    by_id = ref["elexonBmUnit"].str.match(_BATTERY_ID)
    return set(ref.loc[untyped & (by_name | by_id), "elexonBmUnit"])


def battery_fleet_mw() -> float:
    """Total generation capacity (MW) of the battery BMU set - denominator for the pro-rata BM share."""
    ref = fetch_bmu_reference()
    cap = pd.to_numeric(ref.loc[ref["elexonBmUnit"].isin(battery_bmus()), "generationCapacity"], errors="coerce")
    return float(cap.sum())
