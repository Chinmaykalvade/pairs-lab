"""Study configuration and dated universe inputs. Prices are never filled."""
from dataclasses import dataclass, fields
import csv
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Settings:
    formation: int = 252
    rebalance: int = 63
    event_window: int = 63
    event_sigma: float = 1.25
    hedge: str = "ols"
    hedge_window: int = 63
    max_beta: float = 4.0
    signal: str = "zscore"
    lookback: int = 60
    entry: float = 2.0
    exit: float = 0.5
    stop: float = 4.0
    max_hold: int = 20
    same_sector: bool = True
    max_pairs: int = 8
    max_per_sector: int = 2
    sizing: str = "equal"
    gross_target: float = 1.0
    pair_cap: float = 0.20
    gross_stop: float = 1.20
    drawdown_halt: float = 0.0
    max_name: float = 0.0
    adv_fraction: float = 0.0
    capital: float = 100000
    fee_bps: float = 1.0
    slip_bps: float = 4.0
    borrow_bps: float = 100.0
    funding_bps: float = 500.0
    end: str = ""  # Only a predeclared last session forces a partial-fold close.
    bootstrap_draws: int = 2000
    block: int = 21
    seed: int = 8163

    def __post_init__(self):
        for field in fields(self):
            x = getattr(self, field.name)
            if field.type is float:
                if type(x) not in (int, float) or not np.isfinite(x) or x < 0:
                    raise ValueError(field.name)
            elif type(x) is not field.type or (field.type is int and x < 1):
                raise ValueError(field.name)
        if self.drawdown_halt >= 1 or self.adv_fraction > 1:
            raise ValueError("Invalid drawdown or liquidity fraction")
        if not (0 <= self.exit < self.entry < self.stop):
            raise ValueError("Require 0 <= exit < entry < stop")
        if not (min(self.hedge_window, self.lookback, self.event_window) >= 3
                and self.formation >= max(12, self.lookback, self.hedge_window)
                and self.rebalance >= 2):
            raise ValueError("Incompatible formation, signal, hedge or trading windows")
        if not (0 < self.gross_target < self.gross_stop and
                min(self.capital, self.max_beta, self.pair_cap, self.event_sigma) > 0):
            raise ValueError("Invalid capital, beta, event or gross limits")

    @property
    def warmup(self):
        return self.formation + self.event_window + 1


def load(prices, membership):
    """Prices are adjusted units. Membership dates are ISO session dates."""
    with Path(prices).open(encoding="utf-8-sig", newline="") as file:
        head = next(csv.reader(file))
    if head[0] != "Date" or len(head) != len(set(head)) or not all(head):
        raise ValueError("Expected Date and unique symbols")
    p = pd.read_csv(prices, index_col=0, float_precision="round_trip")
    p.index = pd.to_datetime(p.index, format="%Y-%m-%d")
    m = pd.read_csv(membership, keep_default_na=False, dtype=str)
    for key in ("known", "start", "until"):
        m[key] = pd.to_datetime(m[key], format="%Y-%m-%d")
    validate(p, m)
    return p, m


def validate(p, m):
    if (not isinstance(p.index, pd.DatetimeIndex) or p.empty or p.index.hasnans
            or not p.index.is_unique or not p.index.is_monotonic_increasing
            or not p.index.equals(p.index.normalize()) or p.index.tz is not None
            or not p.columns.is_unique):
        raise ValueError("Need strictly increasing unique daily dates and unique symbols")
    v = p.to_numpy(dtype=float)
    if np.any(v <= 0) or np.isinf(v).any():
        raise ValueError("Prices must be positive or missing")
    if (m.empty or not set(m.symbol) <= set(p) or m.isna().any().any()
            or (m.sector == "").any() or (m.start >= m.until).any()
            or (m.known >= m.until).any()):
        raise ValueError("Malformed universe or unknown instrument")
    for name, group in m.sort_values("start").groupby("symbol"):
        if (group.until.shift() > group.start).any():
            raise ValueError(f"Overlapping membership for {name}")


def calendar(p, m):
    # Sweep effective changes. Future membership never screens today's names.
    changes = {}
    for row in m.itertuples():
        changes.setdefault(max(row.start, row.known), []).append((1, row.symbol, row.sector))
        changes.setdefault(row.until, []).append((0, row.symbol, row.sector))
    scheduled = iter(sorted(changes))
    change = next(scheduled, None)
    active = {}
    for day in p.index:
        while change is not None and change <= day:
            for add, name, group in sorted(changes[change]):
                if add:
                    active[name] = group
                else:
                    active.pop(name, None)
            change = next(scheduled, None)
        yield active.copy()
