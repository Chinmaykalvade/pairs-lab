"""Walk-forward close-to-close simulator in fractional adjusted-price units."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings, calendar, validate
from .models import Models, features, select, EPS, ols as _default_ols


@dataclass
class Run:
    selector: str
    selected: list = field(default_factory=list)
    signals: list = field(default_factory=list)
    fills: list = field(default_factory=list)
    positions: list = field(default_factory=list)
    trades: list = field(default_factory=list)
    daily: list = field(default_factory=list)


@dataclass
class Study:
    settings: Settings
    runs: dict
    folds: list = field(default_factory=list)
    candidates: list = field(default_factory=list)


def _costs(values):
    first, second = map(float, values)
    if min(first, second) < 0 or not np.isfinite(first + second):
        raise ValueError("Invalid cost")
    return first, second


class Book:
    def __init__(self, run, cfg, models):
        self.output, self.cfg, self.models = run, cfg, models
        self.nav = self.cash = self.peak = cfg.capital
        self.long = self.short = 0.
        self.open = {}
        self.basket = []
        self.retired = set()
        self.serial = 0
        self.halted = False

    def reset(self, rows, date):
        if self.open:
            raise RuntimeError("Unliquidated positions at fold change")
        self.basket = select(rows, self.output.selector, self.cfg, self.models)
        self.retired.clear()
        for row in self.basket:
            self.output.selected.append(dict(row, formation=date))

    def decide(self, t, date, prices, logs, active, boundary):
        """No next-session quotes available to the decision path."""
        cfg, models = self.cfg, self.models
        gross = self.long + self.short
        risk_off = gross >= cfg.gross_stop*self.nav
        if cfg.drawdown_halt and self.nav <= self.peak*(1-cfg.drawdown_halt):
            self.halted = True
        room = max(0., cfg.gross_target*self.nav-gross)
        orders = []
        for row in self.basket:
            x, y = row["x"], row["y"]
            key = (x,y)
            pos = self.open.get(key)
            if active.get(x) != row["sector_x"] or active.get(y) != row["sector_y"]:
                self.retired.add(key)
            forced = ("drawdown_halt" if self.halted else "boundary" if boundary else "membership" if key in self.retired
                      else "gross_stop" if risk_off else "")
            action, reason, z = "flat", forced, np.nan
            beta = center = scale = np.nan
            if pos:
                beta, center, scale = pos["beta"], pos["center"], pos["scale"]
                z = (logs[x][-1]-beta*logs[y][-1]-center)/scale
                reason = forced or models.exit(pos["side"], z, t+1-pos["start"], cfg)
                action = "exit" if reason else "hold"
            elif not forced:
                hx, hy = logs[x][:-1], logs[y][:-1]
                if not np.isfinite(hx).all() or not np.isfinite(hy).all():
                    raise ValueError(f"Missing historical prices for {key} at {date}")
                beta = (row["formation_beta"] if cfg.hedge == "ols" and
                        models.hedges["ols"] is _default_ols else
                        models.hedges[cfg.hedge](hx, hy, cfg))
                if not (EPS < beta <= cfg.max_beta):
                    reason = "invalid_beta"
                else:
                    past = (hx-beta*hy)[-cfg.lookback:]
                    center, scale = models.signals[cfg.signal](past)
                    if scale <= EPS or not np.isfinite(center+scale):
                        reason = "invalid_scale"
                    else:
                        z = (logs[x][-1]-beta*logs[y][-1]-center)/scale
                        if abs(z) >= cfg.stop:
                            reason = "beyond_stop"
                        elif abs(z) >= cfg.entry:
                            budget = row["weight"]*self.nav
                            side = 1 if z < 0 else -1
                            leg = side*budget/(1+beta)
                            if budget > room + 1e-8:
                                reason = "gross_limit"
                            elif cfg.max_name and max(abs(leg),abs(leg*beta)) > cfg.max_name*self.nav:
                                reason = "name_limit"
                            elif models.capacity is not None:
                                reason = models.capacity.veto(date,x,y,leg,-leg*beta,cfg)
                            if not reason:
                                room -= budget
                                self.serial += 1
                                pos = dict(id=self.serial, x=x, y=y, side=side, beta=beta,
                                           center=center, scale=scale, entry_z=z, budget=budget,
                                           qx=leg/prices[x], qy=-leg*beta/prices[y],
                                           sector_x=row["sector_x"], sector_y=row["sector_y"])
                                action, reason = "enter", "divergence"
            if pos or not forced:
                if not np.isfinite(prices[x]+prices[y]):
                    raise ValueError(f"Missing decision quote for {key} at {date}")
            self.output.signals.append(dict(date=date, x=x, y=y, z=z, beta=beta, center=center,
                                            scale=scale, action=action, reason=reason,
                                            id=pos["id"] if pos else 0))
            if action in ("enter", "exit"):
                orders.append((key, action, reason, pos, z))
        return orders

    def settle(self, t, prev, date, px, orders):
        cfg, out = self.cfg, self.output
        elapsed = (date-prev).days
        borrow, funding = _costs(self.models.financing(
            self.long, self.short, self.nav, elapsed, cfg))
        self.cash -= borrow+funding
        for p in self.open.values():
            p["borrow"] += borrow*p["short"]/self.short
            p["funding"] += funding*p["long"]/self.long
        volume = fees = slip = 0.
        for key, action, reason, p, z in orders:
            entry = action == "enter"
            sign = 1 if entry else -1
            value = costs = 0.
            for name, units in zip(key, (p["qx"], p["qy"])):
                price = px[name]
                if not np.isfinite(price):
                    raise ValueError(f"Missing fill quote {name} at {date}")
                qty = sign*units
                notional = abs(qty*price)
                fee, slippage = _costs(self.models.execution(notional, cfg))
                self.cash -= qty*price+fee+slippage
                volume += notional
                fees += fee
                slip += slippage
                value += units*price
                costs += fee+slippage
                out.fills.append(dict(date=date, decision=prev, id=p["id"], action=action,
                                      reason=reason, symbol=name, qty=qty, price=price,
                                      notional=notional, fee=fee, slippage=slippage))
            if entry:
                p.update(start=t, entered=date, entry_value=value, entry_cost=costs,
                         borrow=0., funding=0., fill_spread=np.log(px[key[0]])-p["beta"]*np.log(px[key[1]]))
                self.open[key] = p
            else:
                gross_pnl = value-p["entry_value"]
                paid = costs+p["entry_cost"]+p["borrow"]+p["funding"]
                end_spread = np.log(px[key[0]])-p["beta"]*np.log(px[key[1]])
                out.trades.append(dict(id=p["id"], x=key[0], y=key[1], entered=p["entered"],
                    exited=date, side=p["side"], beta=p["beta"], entry_z=p["entry_z"], exit_z=z,
                    sessions=t-p["start"], reason=reason, gross_pnl=gross_pnl, total_cost=paid,
                    net_pnl=gross_pnl-paid, signed_correction=p["side"]*(end_spread-p["fill_spread"]),
                    borrow=p["borrow"], funding=p["funding"], budget=p["budget"]))
                del self.open[key]
        self.long = self.short = 0.
        largest = 0.
        for (x,y), p in self.open.items():
            legs = []
            for s, q in ((x,p["qx"]), (y,p["qy"])):
                if not np.isfinite(px[s]):
                    raise ValueError(f"Missing mark {s} at {date}")
                legs.append(q*px[s])
                out.positions.append(dict(date=date, id=p["id"], symbol=s, qty=q, mark=px[s],
                                          value=q*px[s], beta=p["beta"]))
            p["long"], p["short"] = max(legs), -min(legs)
            self.long += p["long"]
            self.short += p["short"]
            largest = max(largest, p["long"], p["short"])
        nav = self.cash+self.long-self.short
        if nav <= 0 or not np.isfinite(nav):
            raise ValueError(f"Invalid NAV at {date}")
        self.peak = max(self.peak, nav)
        out.daily.append(dict(date=date, cash=self.cash, nav=nav, net_return=nav/self.nav-1,
            gross_return=(nav-self.nav+fees+slip+borrow+funding)/self.nav,
            long=self.long, short=self.short, gross=(self.long+self.short)/nav,
            net=(self.long-self.short)/nav, largest_name=largest/nav, turnover=volume/self.nav,
            fee=fees, slippage=slip, borrow=borrow, funding=funding,
            drawdown=nav/self.peak-1, open_pairs=len(self.open)))
        self.nav = nav


def run(prices, members, cfg=Settings(), selectors=("correlation","eg","joint","jaccard","esabo"),
        models=None, *, observe_last=False):
    """One pass across a shared session calendar. Returns inspectable records for every stage."""
    validate(prices, members)
    models = models or Models()
    if bool(cfg.adv_fraction) != (models.capacity is not None):
        raise ValueError("Supply both a capacity file and positive adv_fraction, or neither")
    if not selectors or len(set(selectors)) != len(selectors) or not set(selectors) <= models.scores.keys():
        raise ValueError("Require unique registered selectors")
    if cfg.hedge not in models.hedges or cfg.signal not in models.signals or cfg.sizing not in models.sizing:
        raise ValueError("Unknown hedge, signal or sizing model")
    if cfg.end:
        if pd.Timestamp(cfg.end) not in prices.index:
            raise ValueError("Planned liquidation date is missing")
        prices = prices.loc[:pd.Timestamp(cfg.end)]
    if observe_last and cfg.end:
        raise ValueError("Cannot observe a pending order after planned liquidation")
    if not observe_last and len(prices) < cfg.warmup + 2:
        raise ValueError("History too short for formation and one fill")
    dates = prices.index
    memberships = list(calendar(prices, members))
    quotes = {s: prices[s].to_numpy(float) for s in prices}
    logs = {s: np.log(v) for s,v in quotes.items()}
    study = Study(cfg, {s: Run(s) for s in selectors})
    books = [Book(result, cfg, models) for result in study.runs.values()]
    for t in range(cfg.warmup, len(prices)-1+int(observe_last)):
        pending = t == len(prices)-1
        offset = (t-cfg.warmup) % cfg.rebalance
        date = dates[t]
        if offset == 0:
            h = prices.iloc[t-cfg.warmup:t]
            rows, eligible = features(h, memberships[t], cfg)
            for book in books:
                book.reset(rows, date)
            study.folds.append(dict(formation=date, fit_through=dates[t-1],
                first_fill=None if pending else dates[t+1],
                members=len(memberships[t]), eligible=len(eligible),
                missing=" ".join(sorted(set(memberships[t])-set(eligible))),
                candidates=len(rows), valid=sum(not r["exclusion"] for r in rows)))
            study.candidates.extend(dict(row, formation=date) for row in rows)
        boundary = offset == cfg.rebalance-1 or (bool(cfg.end) and t == len(prices)-2)
        today = {s: v[t] for s,v in quotes.items()}
        window = {s: v[t-cfg.formation:t+1] for s,v in logs.items()}
        batches = [book.decide(t,date,today,window,memberships[t],boundary) for book in books]
        if not pending:
            next_marks = {s: v[t+1] for s,v in quotes.items()}
            for book,orders in zip(books,batches):
                book.settle(t+1, date, dates[t+1], next_marks, orders)
    return study
