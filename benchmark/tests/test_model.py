import numpy as np
import pandas as pd
import pytest

from pfbench.config import SERVICES, Config
from pfbench.data.time import efa_block_id, sp_index
from pfbench.model import optimise


def synth(days=2, da=None, **cols):
    idx = sp_index("2026-06-01", pd.Timestamp("2026-06-01") + pd.Timedelta(days=days - 1))
    T = len(idx)
    df = pd.DataFrame(index=idx)
    df["da"] = da if da is not None else np.full(T, 50.0)
    df["id"] = np.nan
    df["sip"] = np.nan
    for s in SERVICES:
        df[f"{s}_price"] = np.nan
        df[f"{s}_vol"] = 0.0
    for c, v in cols.items():
        df[c] = v
    for side in ("bmo", "bmb"):
        for k in range(5):
            for q in ("p", "v"):
                if f"{side}_{q}{k}" not in df:
                    df[f"{side}_{q}{k}"] = 0.0
    df["efa_block"] = efa_block_id(idx)
    df["hour_key"] = idx.floor("h")
    return df


def cfg(**kw):
    c = Config()
    c.solve.window_days, c.solve.lookahead_days = 1, 1
    for k, v in kw.items():
        setattr(c.markets, k, v)
    return c


def test_flat_prices_do_nothing():
    res = optimise(synth(), cfg(), verbose=False)
    assert res.filter(like="rev_").to_numpy().sum() == pytest.approx(0, abs=1e-6)
    assert res["dis_mw"].sum() == pytest.approx(0, abs=1e-6)


def test_da_arbitrage_respects_physics():
    T = len(synth())
    price = np.where((np.arange(T) % 48) < 12, 10.0, 100.0)  # cheap first 6h (UTC), expensive after
    df = synth(da=price)
    c = cfg()
    res = optimise(df, c, verbose=False)
    b = c.battery
    assert res["soc_mwh"].min() >= b.e_min - 1e-6 and res["soc_mwh"].max() <= b.e_max + 1e-6
    assert (res["dis_mw"] <= b.power_mw + 1e-6).all()
    assert ((res["dis_mw"] > 1e-6) & (res["ch_mw"] > 1e-6)).sum() == 0  # binaries
    # energy balance: soc change equals net efficient flow
    eta = b.eta
    d_soc = res["soc_mwh"].diff().iloc[1:]
    flow = (0.5 * (eta * res["ch_mw"] - res["dis_mw"] / eta)).iloc[1:]
    assert np.allclose(d_soc, flow, atol=1e-5)
    # DA hourly product: both half-hours equal
    da = res["da_mw"].to_numpy()
    assert np.allclose(da[0::2], da[1::2], atol=1e-6)
    assert res["rev_da"].sum() > 0


def test_dc_low_reserves_energy_headroom():
    df = synth(DCL_price=20.0, DCL_vol=1000.0)
    c = cfg()
    res = optimise(df, c, verbose=False)
    b = c.battery
    assert res["DCL_mw"].max() == pytest.approx(b.power_mw, rel=1e-6)
    need = b.e_min + res["DCL_mw"] * 0.25 / b.eta
    assert (res["soc_mwh"] >= need - 1e-6).all()
    # EFA block product: constant within each block
    assert res.groupby(df["efa_block"])["DCL_mw"].nunique().max() == 1


def test_bm_volume_cap_and_pay_as_bid():
    T = len(synth())
    df = synth(bmo_p0=np.full(T, 500.0), bmo_v0=np.full(T, 2.0))  # 2 MWh/SP available at 500
    res = optimise(df, cfg(), verbose=False)
    assert (res["bm_offer_mw"] * 0.5 <= 2.0 + 1e-6).all()
    assert res["rev_bm_offer"].sum() > 0


def test_positions_and_imbalance_identity():
    T = len(synth())
    df = synth(da=np.full(T, 60.0), id=np.full(T, 40.0), sip=np.full(T, 50.0))
    res = optimise(df, cfg(asset_backed=False), verbose=False)
    # free positions: DA/ID re-trading is allowed but asset-sized
    assert (res["da_mw"].abs() <= 50 + 1e-6).all()
    assert ((res["da_mw"] + res["id_mw"]).abs() <= 50 + 1e-6).all()
    assert res["rev_da"].sum() + res["rev_id"].sum() > 0
    net = res["dis_mw"] - res["ch_mw"]
    assert np.allclose(net, res["fpn_mw"] + res["bm_offer_mw"] - res["bm_bid_mw"], atol=1e-6)
    assert np.allclose(res["imb_mw"], res["fpn_mw"] - res["da_mw"] - res["id_mw"], atol=1e-6)


def test_no_imbalance_when_disabled():
    T = len(synth())
    df = synth(sip=np.where(np.arange(T) % 2, 500.0, -100.0))
    res = optimise(df, cfg(max_imbalance_mw=0.0), verbose=False)
    assert res["imb_mw"].abs().max() < 1e-6


def test_bm_bids_must_be_physically_delivered():
    """A bid at a very low price cannot be 'sold back' via imbalance without actually charging."""
    T = len(synth())
    df = synth(sip=np.full(T, 100.0), bmb_p0=np.full(T, -50.0), bmb_v0=np.full(T, 25.0))
    res = optimise(df, cfg(), verbose=False)
    b = cfg().battery
    charged = (res["ch_mw"] * 0.5 * b.eta).sum()
    assert charged <= b.e_max - b.e_min + 1e-6 + (res["dis_mw"] * 0.5 / b.eta).sum()
    assert (res["bm_bid_mw"] <= res["ch_mw"] + res["fpn_mw"].clip(lower=0) + 1e-6).all()


def test_no_offer_and_bid_in_same_period():
    T = len(synth())
    df = synth(bmo_p0=np.full(T, 200.0), bmo_v0=np.full(T, 25.0), bmb_p0=np.full(T, 10.0), bmb_v0=np.full(T, 25.0))
    res = optimise(df, cfg(), verbose=False)
    assert ((res["bm_offer_mw"] > 1e-6) & (res["bm_bid_mw"] > 1e-6)).sum() == 0
    assert res["rev_bm_offer"].sum() > 0


def test_asset_backed_blocks_naked_spreads():
    T = len(synth())
    df = synth(da=np.full(T, 100.0), id=np.full(T, 40.0), sip=np.full(T, 60.0))  # flat in time: no arbitrage
    res = optimise(df, cfg(), verbose=False)
    rev = res.filter(like="rev_").to_numpy().sum()
    # charging in ID (40) and discharging into DA (100) is real arbitrage, but every GBP must be backed by
    # physical throughput: revenue <= 100 * MWh discharged - 40 * MWh charged
    assert rev <= 0.5 * (100 * res["dis_mw"].sum() - 40 * res["ch_mw"].sum()) + 1e-3
    free = optimise(df, cfg(asset_backed=False), verbose=False)
    assert free.filter(like="rev_").to_numpy().sum() > 2 * rev  # naked spreads every period
