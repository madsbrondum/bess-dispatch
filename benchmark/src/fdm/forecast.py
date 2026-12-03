"""Non-anticipative price forecasts for the forecast-driven dispatch model.

Every method takes an `asof` timestamp and only reads data that GB market participants would have had by then:

  * N2EX day-ahead prices for EFA day D      -> published ~10:00 UK on D-1   (13 h before the day starts at 23:00)
  * EAC response/reserve clearing for day D  -> published ~15:00 UK on D-1   (8 h before)
  * MID (intraday) and system price for SP t -> available ~1 h after t starts (end of SP + publication)
  * BM acceptance stack for SP t             -> only used >= 1 day later (calibration of bidding, never same-day)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pfbench.config import SERVICES
from pfbench.data.time import TZ

DT_H = pd.Timedelta(minutes=30)
DA_LEAD = pd.Timedelta(hours=13)    # DA results known this long before the EFA day starts
EAC_LEAD = pd.Timedelta(hours=8)    # EAC results known this long before the EFA day starts
RT_LAG = pd.Timedelta(hours=1)      # MID / SIP for SP t usable from t + 1h


def day_start(day: str) -> pd.Timestamp:
    """UTC start of EFA day `day` (23:00 UK on the previous calendar day)."""
    return (pd.Timestamp(day) - pd.Timedelta(hours=1)).tz_localize(TZ).tz_convert("UTC")


def sp_of_day(idx: pd.DatetimeIndex) -> np.ndarray:
    """0..47 position within the EFA day (local-time based, so clock changes line up)."""
    local = idx.tz_convert(TZ) + pd.Timedelta(hours=1)
    return (local.hour * 2 + local.minute // 30).to_numpy()


class Forecaster:
    def __init__(self, hist: pd.DataFrame):
        self.h = hist
        self.sod = pd.Series(sp_of_day(hist.index), index=hist.index)
        self.day = pd.Series((hist.index.tz_convert(TZ) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d"),
                             index=hist.index)

    # ------------------------------------------------------------------ helpers
    def _day_rows(self, day: str) -> pd.DatetimeIndex:
        return self.h.index[self.day.to_numpy() == day]

    def _past_days(self, day: str, n: int) -> list[str]:
        d = pd.Timestamp(day)
        return [(d - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, n + 1)]

    def _profile(self, col: str, days: list[str], stat: str = "mean") -> pd.Series:
        """Per-SP-of-day statistic of `col` over the given days."""
        mask = self.day.isin(days).to_numpy()
        g = self.h.loc[mask, col].groupby(self.sod[mask])
        return getattr(g, stat)()

    # ------------------------------------------------------------------ day-ahead (decision at D-1 ~09:00)
    def da(self, day: str) -> pd.Series:
        """DA price forecast for EFA day `day`, using DA prices of D-1 (known) and D-7.

        Blend: weekday->weekday leans on yesterday; weekends / Mondays lean on the same weekday last week."""
        idx = self._day_rows(day)
        dow = pd.Timestamp(day).day_of_week
        prev_dow = (dow - 1) % 7
        same_type = (dow < 5) == (prev_dow < 5) and dow != 0
        w1 = 0.9 if same_type else 0.8  # tuned on Nov 2026: MAE 20.3 vs 21.2 for pure D-1 persistence
        d1 = self._profile("da", self._past_days(day, 1))
        d7 = self._profile("da", [self._past_days(day, 7)[-1]])
        prof = (w1 * d1 + (1 - w1) * d7).reindex(range(48)).ffill().bfill()
        return pd.Series(prof.to_numpy()[sp_of_day(idx) % 48], index=idx, name="da_fc")

    # ------------------------------------------------------------------ EAC services (decision at D-1 ~14:00)
    def services(self, day: str, n_days: int = 7) -> pd.DataFrame:
        """Clearing-price forecast per product: median of the same SP-of-day over the last `n_days` days.
        Day D-1's results are already public at D-1 14:00 (published D-2), so they are included."""
        idx = self._day_rows(day)
        out = pd.DataFrame(index=idx)
        days = self._past_days(day, n_days)
        for s in SERVICES:
            col = f"{s}_price"
            if col not in self.h or self.h[col].isna().all():
                out[col] = np.nan
                continue
            prof = self._profile(col, days, "median").reindex(range(48))
            out[col] = prof.to_numpy()[sp_of_day(idx) % 48]
        return out

    # ------------------------------------------------------------------ intraday / imbalance (at gate closure)
    def realtime(self, day: str, asof: pd.Timestamp, targets: pd.DatetimeIndex,
                 n_days: int = 14) -> pd.DataFrame:
        """ID (MID) and SIP forecasts for `targets`, made at `asof`.

        ID  = DA(t) [known] + typical (MID-DA) for that SP-of-day + latest observed (MID-DA) decaying over ~3h
        SIP = ID_fc + typical (SIP-MID) for that SP-of-day (latest SIP spread is too noisy to persist: it raised
              1h-ahead MAE from 31 to 37 in testing)
        """
        h = self.h
        days = self._past_days(day, n_days)
        mid_da = self._profile_diff("id", "da", days)
        sip_mid = self._profile_diff("sip", "id", days)

        known = h.index[h.index + RT_LAG <= asof]
        recent = h.loc[known[-4:]] if len(known) else h.iloc[:0]
        last_id_spread = float((recent["id"] - recent["da"]).ewm(halflife=1).mean().iloc[-1]) if len(recent) else 0.0
        last_sip_spread = float((recent["sip"] - recent["id"]).ewm(halflife=1).mean().iloc[-1]) if len(recent) else 0.0
        last_id_spread = 0.0 if np.isnan(last_id_spread) else last_id_spread
        last_sip_spread = 0.0 if np.isnan(last_sip_spread) else last_sip_spread

        t_last = known[-1] if len(known) else asof
        lead_h = ((targets - t_last) / pd.Timedelta(hours=1)).to_numpy()
        sod = sp_of_day(targets) % 48
        base_id = mid_da.reindex(range(48)).fillna(0).to_numpy()[sod]
        base_sip = sip_mid.reindex(range(48)).fillna(0).to_numpy()[sod]
        da = h.loc[targets, "da"].to_numpy()
        id_fc = da + base_id + (last_id_spread - base_id) * np.exp(-lead_h / 3.0)
        sip_fc = id_fc + base_sip
        return pd.DataFrame({"id": id_fc, "sip": sip_fc}, index=targets)

    def _profile_diff(self, a: str, b: str, days: list[str]) -> pd.Series:
        mask = self.day.isin(days).to_numpy()
        d = (self.h.loc[mask, a] - self.h.loc[mask, b])
        return d.groupby(self.sod[mask]).mean()

    # ------------------------------------------------------------------ BM calibration (>= 1 day old data)
    def bm_premia(self, day: str, n_days: int = 14) -> tuple[float, float]:
        """Typical premium of accepted battery offers over MID, and discount of accepted bids under MID,
        from the last `n_days` complete days (the settlement stack is public by D+1)."""
        mask = self.day.isin(self._past_days(day, n_days)).to_numpy()
        h = self.h.loc[mask]
        o = h.loc[h["bmo_v0"] > 0, "bmo_p0"] - h.loc[h["bmo_v0"] > 0, "id"]
        b = h.loc[h["bmb_v0"] > 0, "id"] - h.loc[h["bmb_v0"] > 0, "bmb_p0"]
        return (float(o.median()) if len(o) else 20.0, float(b.median()) if len(b) else 20.0)
