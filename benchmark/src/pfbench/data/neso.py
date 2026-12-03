"""NESO Data Portal (CKAN): N2EX day-ahead prices, EAC response & reserve auction results."""
from __future__ import annotations

import pandas as pd

from .http import cache_path, get_json
from .time import TZ

API = "https://api.neso.energy/api/3/action"
DA_RESOURCE = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"  # N2EX GB Day-Ahead Price (hourly)
EAC_PACKAGE = "eac-auction-results"
EAC_PRODUCTS = ["DCL", "DCH", "DML", "DMH", "DRL", "DRH", "PQR", "NQR", "PSR", "NSR", "PBR", "NBR"]


def _sql(sql: str) -> list[dict]:
    return get_json(f"{API}/datastore_search_sql", {"sql": sql})["result"]["records"]


# ---------------------------------------------------------------- day-ahead
def fetch_da(start: str, end: str) -> pd.Series:
    """N2EX hourly day-ahead price (GBP/MWh), returned on a half-hourly UTC index."""
    p = cache_path("neso", f"da_{start}_{end}.parquet")
    if p.exists():
        return pd.read_parquet(p)["da"]
    recs = _sql(f'SELECT "_id","Date","Delivery Period","Price" FROM "{DA_RESOURCE}" '
                f"WHERE \"Date\" >= '{start}' AND \"Date\" <= '{end}' ORDER BY \"_id\"")
    df = pd.DataFrame(recs)
    df["_id"] = df["_id"].astype(int)
    df = df.sort_values("_id")  # keep repeated hour on autumn clock-change day (handled below)
    rows = []
    for d, g in df.groupby("Date", sort=True):
        seen: dict[str, int] = {}
        for _, r in g.iterrows():
            hh = r["Delivery Period"][:5]
            k = seen.get(hh, 0)
            seen[hh] = k + 1
            local = pd.Timestamp(f"{d} {hh}")
            # Autumn clock change: the repeated 01:00 hour appears twice; first is BST, second GMT.
            try:
                t = local.tz_localize(TZ, ambiguous=(k == 0))
            except Exception:  # nonexistent hour (spring) - skip
                continue
            rows.append((t.tz_convert("UTC"), float(r["Price"])))
    s = pd.Series(dict(rows), name="da").sort_index()
    s = s[~s.index.duplicated()]
    hh = s.reindex(pd.date_range(s.index[0], s.index[-1] + pd.Timedelta(minutes=30), freq="30min")).ffill()
    hh.index.name = "time"
    hh.to_frame().to_parquet(p)
    return hh


# ---------------------------------------------------------------- EAC response / reserve
def _eac_summary_resources() -> list[str]:
    res = get_json(f"{API}/package_show", {"id": EAC_PACKAGE})["result"]["resources"]
    return [r["id"] for r in res if "Results Summary" in r["name"] and "Daily" not in r["name"]
            and r.get("datastore_active")]


def fetch_eac(start: str, end: str) -> pd.DataFrame:
    """Clearing price (GBP/MW/h) and cleared MW per product per delivery window, wide on a 30-min UTC index.

    Columns: <PRODUCT>_price, <PRODUCT>_vol for products in EAC_PRODUCTS (missing -> absent)."""
    p = cache_path("neso", f"eac_{start}_{end}.parquet")
    if p.exists():
        return pd.read_parquet(p)
    a = pd.Timestamp(start).tz_localize(TZ).tz_convert("UTC") - pd.Timedelta(hours=2)
    b = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC") + pd.Timedelta(hours=2)
    frames = []
    for rid in _eac_summary_resources():
        for m0 in pd.date_range(a.floor("D"), b, freq="MS").union([a.floor("D")]):
            m1 = min(m0 + pd.offsets.MonthBegin(1), b)
            recs = _sql(f'SELECT "auctionProduct","deliveryStart","deliveryEnd","clearingPrice","clearedVolume" '
                        f'FROM "{rid}" WHERE "deliveryStart" >= \'{m0:%Y-%m-%dT%H:%M:%S}\' '
                        f'AND "deliveryStart" < \'{m1:%Y-%m-%dT%H:%M:%S}\' LIMIT 32000')
            if recs:
                frames.append(pd.DataFrame(recs))
    df = pd.concat(frames, ignore_index=True)
    df["start"] = pd.to_datetime(df["deliveryStart"], utc=True)
    df["end"] = pd.to_datetime(df["deliveryEnd"], utc=True)
    df["price"] = pd.to_numeric(df["clearingPrice"], errors="coerce")
    df["vol"] = pd.to_numeric(df["clearedVolume"], errors="coerce")
    df = df.drop_duplicates(["auctionProduct", "start"], keep="last")
    # expand each delivery window to its half-hours
    idx = pd.date_range(a.floor("30min"), b, freq="30min", name="time")
    wide = pd.DataFrame(index=idx)
    for prod, g in df.groupby("auctionProduct"):
        if prod not in EAC_PRODUCTS:
            continue
        pr = pd.Series(index=idx, dtype=float)
        vo = pd.Series(index=idx, dtype=float)
        for r in g.itertuples():
            sl = (idx >= r.start) & (idx < r.end)
            pr[sl] = r.price
            vo[sl] = r.vol
        wide[f"{prod}_price"] = pr
        wide[f"{prod}_vol"] = vo
    wide.to_parquet(p)
    return wide
