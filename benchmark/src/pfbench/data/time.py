"""GB settlement-period time helpers. Everything internal is indexed by SP start in UTC."""
from __future__ import annotations

import pandas as pd

TZ = "Europe/London"


def sp_start_utc(settlement_date, sp: int) -> pd.Timestamp:
    """UTC start of settlement period `sp` (1-based) on local settlement date."""
    midnight = pd.Timestamp(settlement_date).tz_localize(TZ).tz_convert("UTC")
    return midnight + pd.Timedelta(minutes=30 * (int(sp) - 1))


def n_periods(settlement_date) -> int:
    d = pd.Timestamp(settlement_date)
    a = d.tz_localize(TZ).tz_convert("UTC")
    b = (d + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return int((b - a) / pd.Timedelta(minutes=30))


def sp_index(start: str, end: str) -> pd.DatetimeIndex:
    """Half-hourly UTC index covering local dates [start, end] inclusive."""
    a = pd.Timestamp(start).tz_localize(TZ).tz_convert("UTC")
    b = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(a, b, freq="30min", inclusive="left", name="time")


def dates(start: str, end: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="D")]


def efa_block_id(idx: pd.DatetimeIndex) -> pd.Series:
    """EFA blocks are 4h blocks starting 23:00 UK local. Returns an integer id unique per block."""
    local = idx.tz_convert(TZ)
    shifted = local + pd.Timedelta(hours=1)  # 23:00 -> 00:00 of next EFA day
    efa_day = shifted.normalize().tz_localize(None)
    block = shifted.hour // 4
    key = efa_day.strftime("%Y%m%d").astype(int) * 10 + block
    return pd.Series(key, index=idx, name="efa_block")


def efa_day_index(start: str, end: str) -> pd.DatetimeIndex:
    """Half-hourly UTC index for EFA days start..end: 23:00 UK on the eve of `start` to 23:00 UK on `end`.
    The EFA day is also the GB day-ahead auction delivery day and contains six whole EFA blocks."""
    a = (pd.Timestamp(start) - pd.Timedelta(hours=1)).tz_localize(TZ).tz_convert("UTC")
    b = (pd.Timestamp(end) + pd.Timedelta(hours=23)).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(a, b, freq="30min", inclusive="left", name="time")


def efa_day(idx: pd.DatetimeIndex) -> pd.Index:
    """EFA-day label (YYYY-MM-DD) for each timestamp."""
    return (idx.tz_convert(TZ) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
