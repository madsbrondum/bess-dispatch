"""The forecast-driven model must never see the future: scrambling data published after a decision time must
leave that decision's forecasts unchanged."""
import numpy as np
import pandas as pd

from fdm.forecast import DA_LEAD, EAC_LEAD, Forecaster, day_start
from test_model import synth

RNG = np.random.default_rng(0)


def hist(days=20):
    T = len(synth(days=days))
    base = 100 + 30 * np.sin(np.arange(T) / 48 * 2 * np.pi) + RNG.normal(0, 5, T)
    return synth(days=days, da=base, id=base + RNG.normal(0, 8, T), sip=base + RNG.normal(0, 20, T),
                 DCL_price=RNG.uniform(1, 5, T), DCL_vol=500.0,
                 bmo_p0=base + 30, bmo_v0=np.full(T, 2.0), bmb_p0=base - 30, bmb_v0=np.full(T, 2.0))


def scramble_after(h, t):
    h = h.copy()
    m = h.index >= t
    for c in ("da", "id", "sip", "DCL_price", "bmo_p0", "bmb_p0"):
        h.loc[m, c] = RNG.normal(500, 300, m.sum())
    return h


def test_da_and_service_forecasts_use_only_published_data():
    h = hist()
    day = "2026-06-15"
    # DA for `day` is published at day_start - DA_LEAD; everything from `day` itself onward is unknown then
    h2 = scramble_after(h, day_start(day))
    f1, f2 = Forecaster(h), Forecaster(h2)
    pd.testing.assert_series_equal(f1.da(day), f2.da(day))
    pd.testing.assert_frame_equal(f1.services(day), f2.services(day))


def test_realtime_forecast_ignores_unpublished_prices():
    h = hist()
    day = "2026-06-15"
    idx = Forecaster(h)._day_rows(day)
    t = idx[20]
    asof = t - pd.Timedelta(hours=1)
    # MID/SIP for SPs starting after asof - 1h are not yet published; DA for the day is known
    h2 = h.copy()
    m = h.index > asof - pd.Timedelta(hours=1)
    for c in ("id", "sip"):
        h2.loc[m, c] = RNG.normal(500, 300, m.sum())
    a = Forecaster(h).realtime(day, asof, idx[20:])
    b = Forecaster(h2).realtime(day, asof, idx[20:])
    pd.testing.assert_frame_equal(a, b)
