# benchmark — perfect-foresight GB BESS dispatch

A revenue **ceiling** for a 50 MW / 100 MWh transmission-connected battery near London, co-optimised with
perfect foresight across every GB market it can access. It is the yardstick a real (forecast-driven)
dispatch model is measured against: `capture rate = your revenue / benchmark revenue`, scored on identical
prices and settlement rules via `pfbench.score`.

Only public, key-free APIs are used (NESO Data Portal + Elexon Insights). Everything is cached under `data/cache/`.

## Quick start

```bash
cd benchmark
uv sync
uv run pfbench                                    # yesterday's EFA day  -> results/<date>/
uv run pfbench --date 2026-11-15                  # any single day
uv run pfbench --start 2026-11-01 --end 2026-11-30   # a series of independent daily benchmarks
uv run python scripts/scenarios.py --date 2026-12-01 # headline + sensitivities for one day
uv run pytest -q
```

**The unit of the benchmark is one EFA day**: 23:00 D-1 → 23:00 D UK time. That is the GB day-ahead
auction delivery day and holds six whole EFA blocks. Each day is solved on its own, with SoC 50 % → 50 %.
All inputs for day D are published by D+1, when the BM stack and cash-out initial settlement run, so
**yesterday is the latest day you can benchmark**. A day takes ~10-15 s the first time (about 100 API
calls) and ~1 s to solve after that. `--rolling` chains days instead, carrying SoC with 7-day windows plus
2 days of lookahead.

Useful flags:
- BM: `--bm-multiplier 1` (pro-rata BM), `--bm-share 1.0` (whole battery pool), `--bm-pool all`, `--no-bm`
- Trading rules: `--max-imbalance 0`, `--free-positions`
- Services: `--no-services`, `--services DCL,DCH,PQR`
- Battery: `--cycles 1.5`, `--deg-cost 10`, `--rte 0.85`
- Solver: `--lp` (drop binaries)

## Markets and data

| Market | Source (public API) | Granularity | How the battery earns |
|---|---|---|---|
| Day-ahead | NESO portal — *N2EX GB Day-Ahead Price* | hourly | `da_mw × price`, same position both half-hours |
| Intraday | Elexon `MID` (APXMIDP, volume-weighted) | half-hour | `id_mw × price` (re-trade DA, ±P) |
| Imbalance | Elexon `system-prices` (DISEBSP single cash-out) | half-hour | `(FPN − contracts) × SIP` |
| BM offers / bids | Elexon `ISPSTACK` settlement stack | half-hour | pay-as-bid, see below |
| DC / DM / DR (low & high) | NESO portal — EAC *Response-Reserve Results Summary* | EFA block (4h) | `MW × clearing £/MW/h × h` |
| Quick / Slow / Balancing Reserve (±) | same EAC dataset (PQR/NQR, PSR/NSR, PBR/NBR) | half-hour | `MW × clearing £/MW/h × h` |

Slow Reserve clears only from 2026; earlier periods with no clearing price contribute zero.

## Formulation (MILP, HiGHS)

Per settlement period (dt = 0.5 h), P = 50 MW:

* **Physical:** `dis, ch ∈ [0,P]`, binary prevents simultaneous charge/discharge,
  `soc' = soc + dt(η·ch − dis/η)`, η = √RTE, SoC window 5–95 %, start = end = 50 %.
* **Contracts:** `C = da + id`, with `|da|, |id|, |C| ≤ P`. DA is an hourly product.
* **FPN and BOAs:** `dis − ch = FPN + Σoffers − Σbids`. The physical plan is notified, and accepted
  BOAs are delivered against it. A binary allows either offers or bids in a period, never both.
* **Imbalance:** `imb = FPN − C`, `|imb| ≤ P`, settled at SIP. This is BSC-consistent:
  metered − ECVN − BOAs.
* **Services:** each service MW must fit in power headroom on net export:
  `dis − ch + Σup ≤ P` and `ch − dis + Σdn ≤ P`. It must also fit in energy headroom at both ends of
  every period:
  `soc ≥ Emin + Σ up·dur/η` and `soc ≤ Emax − Σ dn·dur·η`.
  - Durations: DC 15 min, DM 30 min, DR 60 min, QR 15 min, SR 120 min, BR 60 min (BR is an assumption).
  - DC/DM/DR are one decision per EFA block. Each service is capped at its cleared volume.
* **Asset-backed trading** (default): in each period, DA, ID and imbalance positions all point the same
  way as the physical flow. Every MWh the battery moves goes to the best-paying market. A naked spread
  (sell DA and buy back at SIP or in ID with the battery idle) is excluded, because any trader could do it
  without a battery.
  - The rule reuses the charge/discharge binary, which is free when the battery is idle. FPN-reverts via
    the BM therefore stay possible.
  - `--free-positions` lifts the rule and gives a trading-desk ceiling.
* **Cycling:** discharge throughput ≤ 2.0 usable cycles/day. The degradation £/MWh is optional.
* **Horizon:** one EFA day per solve (default), or rolling windows (`--rolling`). Both cut at 23:00 UK, so
  block products never straddle a cut.
* **Solver:** HiGHS MILP with a 1 % relative gap. The schedule is always feasible, and its value is within
  1 % of the true optimum.

### The BM proxy (the one judgement call that matters)

Perfect foresight of the BM is not well defined: NESO's choices depend on unit location and dynamic
parameters, and on what everybody else offered. The benchmark therefore:

1. Uses only actions NESO **actually accepted from battery BMUs** in that period (`bm_pool="battery"`).
   Batteries are identified by name or by the `xxxxB-n` BMU-ID convention, which finds about 150 units.
   - The whole stack (`--bm-pool all`) is ~15× larger and includes thermal actions taken for
     inertia, voltage or constraints, which a battery could not displace.
2. Ranks that pool best-first: most expensive offers, cheapest bids. These are cut into 5 concave
   price/volume segments, so the optimiser takes the best prices first (pay-as-bid).
3. Caps the volume the unit can win in each SP at **5× its pro-rata share** of battery-fleet accepted
   volume. Pro-rata = 50 MW / ~7.6 GW of battery BMUs ≈ 0.66 %, so the cap is ≈3.3 % of the pool.
   - Why a cap is needed: the dominant perfect-foresight BM strategy is the FPN-revert. The unit notifies
     FPN −50 MW (bought in DA), NESO accepts an offer back to 0 at the top battery offer price, and the
     battery doesn't move.
   - This is BSC-compliant and real batteries do it. But with the whole pool available, one 50 MW unit
     would collect ~19× its fair share of fleet BM volume every half-hour.
   - Change the cap with `--bm-multiplier` (1 = pure pro-rata) or `--bm-share` (absolute share of the
     pool). `scenarios.py` reports the alternatives side by side.
4. London location: SO-flagged (constraint) **offers are allowed**, because London sits on the import side
   of every major boundary. SO-flagged **bids are excluded**, because they are mostly Scottish wind.
   With the battery pool this choice is minor.

## What is *not* in the number

* **Network charges / TNUoS:** generation TNUoS for the London zone is a small fixed £/kW/yr term, and
  storage is exempt from demand residual and BSUoS since 2023. Add it to the annual figure if needed;
  it does not change dispatch.
* **Transmission loss multipliers** are not applied (TLM = 1).
* **Capacity Market:** a fixed £/kW/yr, not dispatch-dependent.
* **Response delivery energy:** net SoC drift from DC/DM/DR delivery is ignored, and so are availability
  penalties for imperfect delivery. Reserve utilisation payments are ignored, since QR/SR/BR
  utilisation flows through the BM.
* **Price impact:** the unit is a price-taker in every market.

## Outputs (`results/<date>/` or `results/<start>_<end>/`)

* `summary.json`: totals, £/MW/yr, revenue by market, cycles, mean MW per service, full config.
* `daily.csv`: revenue by market per EFA day, £/MW/day and cycles. Runs longer than a month also write
  `monthly.csv` and `monthly_stack.png`.
* `dispatch.png` (runs of ≤ 7 days): four panels showing prices, energy position by market vs metered
  output, reserved service MW, and SoC.
* `dispatch.csv` / `.parquet`: per-SP schedule. Columns:
  - physical: `dis_mw`, `ch_mw`, `fpn_mw`, `soc_mwh`
  - energy markets: `da_mw`, `id_mw`, `imb_mw`, `bm_offer_mw`, `bm_bid_mw`
  - services: `<SERVICE>_mw`
  - revenue: `rev_*`
* `inputs.parquet`: every price and volume the optimiser saw. Reuse it to score your model.
* `results/scenarios/<date>/scenarios.csv`: sensitivity table from `scripts/scenarios.py`.

## Beating it — scoring your model

```python
import pandas as pd
from pfbench.config import Config
from pfbench.score import score, capture_rate
import json

inputs = pd.read_parquet("results/2026-12-01/inputs.parquet")
bench = json.load(open("results/2026-12-01/summary.json"))
mine = score(my_dispatch_df, inputs, Config())   # columns: dis_mw, ch_mw, da_mw, id_mw, bm_offer_mw, ... DCL_mw ...
print(capture_rate(mine, bench), mine["feasibility"])
```

`score` values a dispatch with the same conventions:
- BM volume fills the same best-first segments.
- Imbalance is derived as FPN − contracts.

It also reports feasibility breaches (SoC, headroom, BM volume beyond what NESO accepted), so a
challenger can't "win" by breaking physics.

Under identical rules, perfect foresight is an upper bound. A forecast-driven model scored this way lands
at some capture rate below 100 %, and the goal is to push that rate up. If a challenger *exceeds* 100 %,
either it used a market or rule the benchmark excludes (check `feasibility` and the config), or the
benchmark is missing a revenue stream. Both are worth knowing. For the challenger model:
- Use the same EFA-day framing.
- Start at 50 % SoC and end at 50 %.
- Commit EFA-block services before the day.

## Layout

```
src/pfbench/data/   elexon.py, neso.py (fetch + cache), time.py (SP/EFA helpers)
src/pfbench/        config.py (all assumptions), inputs.py (price frame, BM segments),
                    model.py (MILP), report.py, score.py, cli.py
scripts/scenarios.py  headline + sensitivities
tests/              synthetic physics / market-rule tests
```

---

# Forecast-driven dispatch model (`fdm`)

`src/fdm/` is a non-anticipative dispatch model for the same battery. It plays every day through the real GB
decision timeline, using only data that was public at each decision time. It is settled on realised prices and
scored with `pfbench.score` against the benchmark for the same day.

```bash
uv run fdm                                        # yesterday
uv run fdm --date 2026-11-20
uv run fdm --start 2026-11-16 --end 2026-12-01    # -> results/fdm/<tag>/daily.csv, summary.json
uv run python scripts/tune_fdm.py --start 2026-11-01 --end 2026-11-15   # parameter sweep (training window)
```

## Decision timeline (EFA day D)

| When | Decision | Information available |
|---|---|---|
| D-1 ~09:00 | DA schedule (volume, price-taking) | DA prices to D-1 → forecast for D, service price history |
| D-1 ~14:00 | EAC service MW + reservation price | realised DA for D, services to D-1, intraday spread profile |
| SP k − 1 h (gate closure), every half-hour | ID trade + FPN for SP k (MPC over the rest of the day); BM offer/bid price and volume | MID / SIP to ~k−2 h, today's DA, BM stack from previous days only |

* **Forecasts (`forecast.py`):**
  - DA: a weighted blend of D-1 and D-7 (tuned MAE 20.3 £/MWh vs 21.2 for persistence).
  - Services: the median of the last 7 days for each half-hour.
  - ID: DA + typical spread + the latest spread, decaying over ~3 h.
  - SIP: the ID forecast + typical offset.
  - Forecast shapes are stretched ×2 (`vol_scale`), because forecast means are much smoother than
    realised prices and understate the value of trading.
  - `tests/test_fdm.py` scrambles all post-decision data and checks that forecasts don't change.
* **Services:** committed per product at a reservation price (`service_bid_frac` × forecast). A service is
  won only if the realised clearing price is at or above it, and is then paid that price (pay-as-clear).
* **BM (pay-as-bid at its own price):**
  - offer price = max(marginal value of stored energy / η + premium, ID forecast + learned battery-offer
    premium); bids mirror this.
  - The marginal value of stored energy is a finite difference: the MPC re-solved with SoC ±5 MWh.
  - An offer or bid is accepted only against realised battery-pool volume that cleared at that price or
    better, with the same pool and share cap as the benchmark. Never both in one period.
* **Rules vs the benchmark:**
  - Same battery, cycle cap, SoC window and markets.
  - DA can be unwound in ID: the asset-backed rule is applied to *net* contracts. Naked contract-vs-imbalance
    spreads are still excluded.
  - Committed service reserves the MPC cannot protect are penalised rather than infeasible. The score reports
    any breach.
* **Simplification:** the SoC at the start of SP k is taken as observed, including SP k-1's BM outcome.

## How to read the result

`capture_rate = fdm revenue / benchmark revenue` on the same days. Perfect foresight is an upper bound under
identical rules, so the target is to push capture up, not to exceed 100 %. `daily.csv` splits both by market,
which shows where the gap sits (see the results summary below).

## Results (v1)

Defaults were tuned on EFA days 2026-11-01..15 and tested on 2026-11-16..2026-12-01, which tuning never saw:

| Window | Benchmark £/MW/day | fdm £/MW/day | fdm £/MW/yr (annualised) | Capture |
|---|---|---|---|---|
| Train, 1–15 Nov | 1,242 | 716 | 261k | 57.6 % |
| **Test, 16 Nov – 1 Dec** | **978** | **634** | **231k** | **64.8 %** (daily 38–81 %) |

* **Out-of-sample gap by market (16 days, £k):**
  - BM net (offers − bids): benchmark +200, fdm ≈ 0.
  - Imbalance: 205 vs 33.
  - Services: fdm earns *more* from DR (420 vs 346).
  - Wholesale DA+ID: fdm −23 vs benchmark −94. The benchmark's wholesale legs mostly fund its BM and
    imbalance positions.
* **Feasibility:** 6 of 768 half-hours were short of committed service headroom by ≤ 2.5 MW (mean 1.7 MW).
  SoC never left the window, and there were no naked spreads and no BM volume outside the pool.

**Where the next points of capture are:**
1. **BM.** The forecast model wins almost nothing, because committed DR uses all its up-headroom. The
   benchmark earns its BM by notifying a charging FPN and being offered back. Next step: put an expected
   BM value into the MPC (acceptance probability × premium by SP-of-day, learned from the pool history), so
   the plan holds a charging FPN when offers are likely to clear.
2. **Imbalance and DA forecasting:** add NESO day-ahead wind/demand forecasts and NIV features. The DA
   forecast today is persistence-plus.
3. **Service vs trading trade-off at D-1:** use price-scenario (stochastic) stage-2 optimisation instead of a
   single stretched forecast.
