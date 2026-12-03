"""Asset + market assumptions. Every number the benchmark depends on lives here."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Battery:
    """50 MW / 100 MWh transmission-connected BESS near London (default)."""
    power_mw: float = 50.0
    energy_mwh: float = 100.0              # nameplate energy
    soc_min_frac: float = 0.05             # usable window
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50            # also the terminal target at the end of the run
    rte: float = 0.88                      # AC round-trip incl. transformer losses (split sqrt each way)
    max_cycles_per_day: float = 2.0        # warranty proxy: discharge throughput / usable energy, window-average
    degradation_cost_per_mwh: float = 0.0  # GBP per MWh discharged (on top of cycle cap)

    @property
    def eta(self) -> float:
        return self.rte ** 0.5

    @property
    def e_min(self) -> float:
        return self.energy_mwh * self.soc_min_frac

    @property
    def e_max(self) -> float:
        return self.energy_mwh * self.soc_max_frac


# EAC product -> (direction, sustain duration in hours used for state-of-energy headroom)
# "up" = low-frequency / positive reserve (battery must be able to export more)
# "dn" = high-frequency / negative reserve (battery must be able to import more)
SERVICES: dict[str, tuple[str, float]] = {
    "DCL": ("up", 0.25), "DCH": ("dn", 0.25),   # Dynamic Containment: 15 min
    "DML": ("up", 0.5),  "DMH": ("dn", 0.5),    # Dynamic Moderation: 30 min
    "DRL": ("up", 1.0),  "DRH": ("dn", 1.0),    # Dynamic Regulation: 60 min
    "PQR": ("up", 0.25), "NQR": ("dn", 0.25),   # Quick Reserve: >=15 min activation
    "PSR": ("up", 2.0),  "NSR": ("dn", 2.0),    # Slow Reserve: >=120 min activation
    "PBR": ("up", 1.0),  "NBR": ("dn", 1.0),    # Balancing Reserve: assumption, 60 min
}


@dataclass
class Markets:
    day_ahead: bool = True        # N2EX hourly auction (NESO portal)
    intraday: bool = True         # APX MID half-hourly (Elexon) - proxy for continuous ID capture
    imbalance: bool = True        # single cash-out price (Elexon DISEBSP)
    balancing_mechanism: bool = True  # settlement stack (Elexon ISPSTACK)
    services: list[str] = field(default_factory=lambda: list(SERVICES))  # EAC products allowed

    # Asset-backed trading: in each SP the DA, ID and imbalance volumes all share the FPN's direction, so the
    # battery's physical MWh goes to the best-paying market but naked cross-market spreads (sell DA / buy SIP with
    # no physical) are excluded. False = free positions (|da|,|id|,|da+id|,|imb| <= P) - a trading-desk ceiling.
    asset_backed: bool = True
    asset_backed_net: bool = False  # apply the rule to net contracts (DA+ID) instead of each market (fdm uses True)
    # Deliberate imbalance (metered vs PN + BM) allowed up to this many MW; None = battery power. 0 = none.
    max_imbalance_mw: float | None = None

    # BM: the unit can take the most expensive accepted offers / cheapest accepted bids (pay-as-bid) from the
    # pool below, up to its own power. "battery" = only actions NESO actually accepted from battery BMUs (default:
    # a battery can credibly replace another battery). "all" = whole stack (much looser ceiling: includes thermal
    # actions taken for inertia/voltage/constraints that a battery could not substitute).
    bm_pool: str = "battery"
    bm_include_so_flagged_offers: bool = True   # London sits south of the main boundaries: constraint offers reachable
    bm_include_so_flagged_bids: bool = False    # constraint bids are mostly Scottish wind - not reachable from London
    bm_include_cadl_flagged: bool = True
    bm_segments: int = 5                        # piecewise-linear price/volume curve per SP and side
    # Volume the unit can win per SP. Default: bm_prorata_multiplier x its pro-rata share of the battery fleet
    # (unit MW / total battery BMU capacity, ~7.6 GW in late 2026). Set bm_volume_share to override with an absolute
    # share of the pool. bm_volume_share_used records the value applied.
    bm_prorata_multiplier: float = 5.0
    bm_volume_share: float | None = None
    bm_volume_share_used: float | None = None

    service_volume_share: float = 1.0           # cap service MW at this share of cleared volume
    # Size services so they are deliverable from idle (sum up <= P, sum down <= P) rather than relying on the
    # scheduled baseline. Off for the perfect-foresight benchmark; on for the forecast model (delivery risk).
    services_from_idle: bool = False
    service_cap_mw: float | None = None         # with services_from_idle: cap on sum up / sum down MW (default P)


@dataclass
class Solve:
    # Default = daily benchmark: each EFA day (23:00 D-1 -> 23:00 D UK) solved standalone, SoC 50% -> 50%.
    # Rolling (--rolling): 7 committed days + 2 lookahead, SoC carried across days.
    window_days: int = 1          # committed days per solve
    lookahead_days: int = 0       # extra perfect-foresight days, discarded and re-solved
    daily_reset: bool = True      # each window starts and ends at soc_init (independent days)
    binary_no_simultaneous: bool = True  # MILP: no simultaneous charge/discharge
    mip_rel_gap: float = 1e-2      # reported value = feasible schedule within 1% of the true optimum
    time_limit_s: float = 120.0
    threads: int = 0


@dataclass
class Config:
    battery: Battery = field(default_factory=Battery)
    markets: Markets = field(default_factory=Markets)
    solve: Solve = field(default_factory=Solve)

    def to_dict(self) -> dict:
        return asdict(self)
