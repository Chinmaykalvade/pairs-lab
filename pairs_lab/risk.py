"""Optional, decision-time risk inputs. A missing record cannot authorise entry."""
from dataclasses import dataclass
from math import isfinite

import pandas as pd


@dataclass(frozen=True)
class Capacity:
    """One row per decision close and ticker, dollar limits in the book currency."""
    limits: dict

    @classmethod
    def load(cls, path):
        frame = pd.read_csv(path, dtype={"symbol": str}, keep_default_na=False)
        records = {}
        for row in frame.itertuples():
            day, known = pd.Timestamp(row.date), pd.Timestamp(row.known)
            key = (day, row.symbol)
            adv, locate = float(row.adv), float(row.new_short)
            if (pd.isna(day) or pd.isna(known) or day.tz or known.tz or
                    not row.symbol or day.normalize()!=day or known.normalize()!=known
                    or known > day or key in records or
                    not isfinite(adv+locate) or min(adv,locate)<0):
                raise ValueError(f"Invalid or duplicate capacity record {key}")
            records[key] = (adv, locate)
        return cls(records)

    def veto(self, date, x, y, signed_a, signed_b, cfg):
        for name, amount in ((x,signed_a),(y,signed_b)):
            limit = self.limits.get((date,name))
            if limit is None:
                return "missing_capacity"
            adv, locate = limit
            if abs(amount)>adv*cfg.adv_fraction:
                return "liquidity_limit"
            if -amount>locate:
                return "borrow_unavailable"
        return ""
