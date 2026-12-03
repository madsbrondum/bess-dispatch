import numpy as np
import pytest

from pfbench.model import optimise
from pfbench.score import score
from test_model import cfg, synth


def test_score_reproduces_optimiser_revenue():
    T = len(synth())
    price = np.where((np.arange(T) % 48) < 12, 10.0, 100.0)
    df = synth(da=price, id=price + 5, sip=price - 3, DCL_price=2.0, DCL_vol=500.0,
               bmo_p0=np.full(T, 150.0), bmo_v0=np.full(T, 1.0))
    c = cfg()
    res = optimise(df, c, verbose=False)
    s = score(res, df, c)
    bench = res.filter(like="rev_").to_numpy().sum()
    assert s["total_gbp"] == pytest.approx(bench, abs=2)
    assert s["feasibility"]["soc_below_min_periods"] == 0
    assert s["feasibility"]["bm_volume_not_in_pool_mwh"] < 1e-6
