"""Independent audit of next-close, two-leg research books against the input marks."""
from collections import defaultdict
from math import isclose

import numpy as np

from .config import calendar
from .engine import run
from .models import Models, features, select, leg_cost, carry, ols, rolling, zscore, EPS


class AuditError(ValueError):
    pass


def require(test, message):
    if not test:
        raise AuditError(message)


def near(actual, expected, label):
    require(isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-7),
            f"{label}: found {actual}, expected {expected}")


def by(records, key):
    result = defaultdict(list)
    for record in records:
        result[record[key]].append(record)
    return result


def check_basket(actual, rows, selector, cfg, models):
    # Regenerate the experiment from raw history. This checks pipeline consistency,
    # while the mathematical tests of individual score formulas live in test_lab.
    expected = select(rows,selector,cfg,models)
    require(len(actual)==len(expected), "Missing or extra selected pair")
    for saved, target in zip(actual,expected):
        for key, value in target.items():
            if key == "exclusion":
                require(not saved[key], "Excluded pair in basket")
            elif isinstance(value,str):
                require(saved[key] == value, f"Wrong selected {key}")
            else:
                near(saved[key],value,f"Selected {key}")


def check_decisions(sigs, basket, active, retired, holdings, entries, quotes,
                    t, date, boundary, halted, nav, gross, cfg, models):
    """Reconstruct the evidence available at close t-1. No access to fill prices."""
    room = max(0., nav*cfg.gross_target-gross)
    require([(s["x"],s["y"]) for s in sigs] == list(basket), "Decision order")
    for sig in sigs:
        pair = x,y = sig["x"],sig["y"]
        row = basket[pair]
        if active.get(x)!=row["sector_x"] or active.get(y)!=row["sector_y"]:
            retired.add(pair)
        forced = ("drawdown_halt" if halted else "boundary" if boundary else "membership" if pair in retired
                  else "gross_stop" if gross >= cfg.gross_stop*nav else "")
        if x in holdings:
            ident = holdings[x][1]
            require(sig["id"]==ident and holdings[y][1]==ident, "Live position changed ID")
            entry = entries[ident]
            beta, mu, sd = entry["beta"], entry["center"], entry["scale"]
        elif forced:
            require(sig["action"]=="flat" and sig["reason"]==forced and sig["id"]==0,
                    "Entry while restricted")
            continue
        else:
            stop = t-1
            hedge = models.hedges[cfg.hedge]
            if cfg.hedge=="ols" and hedge is ols:
                stop -= (t-1-cfg.warmup)%cfg.rebalance
            hx,hy = (np.log(quotes[s][stop-cfg.formation:stop]) for s in pair)
            if hedge in (ols,rolling):
                k = cfg.hedge_window if hedge is rolling else cfg.formation
                yy = hy[-k:]
                ss = np.sum((yy-yy.mean())**2)
                beta = np.cov(hx[-k:],yy)[0,1]/np.var(yy,ddof=1) if ss>EPS else np.nan
            else:
                beta = hedge(hx,hy,cfg)
            if not EPS < beta <= cfg.max_beta:
                require(sig["action"]=="flat" and sig["reason"]=="invalid_beta","Invalid hedge")
                continue
            prior = slice(t-1-cfg.lookback,t-1)
            spread = np.log(quotes[x][prior])-beta*np.log(quotes[y][prior])
            metric = models.signals[cfg.signal]
            if metric is zscore:
                mu = sum(spread)/len(spread)
                sd = np.sqrt(sum((spread-mu)**2)/(len(spread)-1))
            else:
                mu,sd = metric(spread)
            if sd <= EPS or not np.isfinite(mu+sd):
                require(sig["action"]=="flat" and sig["reason"]=="invalid_scale","Invalid scale")
                continue
        z = (np.log(quotes[x][t-1])-beta*np.log(quotes[y][t-1])-mu)/sd
        for key, value in dict(beta=beta,center=mu,scale=sd,z=z).items():
            near(sig[key],value,"Signal "+key)
        # Use the checked stored z at discontinuous thresholds to avoid rounding ties.
        if x in holdings:
            reason = forced or models.exit(entry["side"],sig["z"],t-entry["t"],cfg)
            action = "exit" if reason else "hold"
        else:
            level = abs(sig["z"])
            size = nav*row["weight"]
            reason = ("beyond_stop" if level >= cfg.stop else "" if level < cfg.entry else
                      "gross_limit" if size>room+1e-8 else "divergence")
            if reason == "divergence":
                w = size/(1+sig["beta"])
                legs = [(x, w, sig["z"]>0), (y, w*sig["beta"], sig["z"]<0)]
                if cfg.max_name and max(v for _,v,_ in legs)>cfg.max_name*nav:
                    reason = "name_limit"
                elif models.capacity is not None:
                    for symbol,amount,short_leg in legs:
                        limits = models.capacity.limits.get((date,symbol))
                        if limits is None:
                            reason = "missing_capacity"
                        elif limits[0]*cfg.adv_fraction < amount:
                            reason = "liquidity_limit"
                        elif short_leg and limits[1]<amount:
                            reason = "borrow_unavailable"
                        if reason != "divergence":
                            break
            action = "enter" if reason=="divergence" else "flat"
            if action=="enter":
                room -= size
            else:
                require(sig["id"]==0,"Spurious trade ID")
        require(sig["action"]==action and sig["reason"]==reason,"Action or reason mismatch")


def reconcile(study, prices, members, models=None):
    """Rebuild NAV using lagged holdings and price differences, independently of cash flows."""
    c = study.settings
    days = prices.index[:prices.index.get_loc(c.end)+1] if c.end else prices.index
    active = list(calendar(prices, members))
    expected = days[c.warmup+1:]
    quotes = {name: series.to_numpy() for name,series in prices.items()}
    models = models or Models()
    require(bool(c.adv_fraction)==(models.capacity is not None),"Inconsistent capacity settings")
    universe = {days[i]:features(prices.iloc[i-c.warmup:i],active[i],c)[0]
                for i in range(c.warmup,len(days)-1,c.rebalance)}
    checks = {}
    for name, result in study.runs.items():
        require([r["date"] for r in result.daily] == list(expected), "Missing or duplicate session")
        fills, marks = by(result.fills, "date"), by(result.positions, "date")
        decisions = by(result.signals, "date")
        require(set(fills) <= set(expected) and set(marks) <= set(expected), "Off-calendar records")
        require(set(decisions) <= set(days[c.warmup:-1]), "Off-calendar decision")
        selected = by(result.selected, "formation")
        require(set(selected)<=set(universe),"Off-calendar formation")
        entries = {}
        trades = {r["id"]: r for r in result.trades}
        require(len(trades) == len(result.trades), "Duplicate trade")
        nav = peak = c.capital
        halted = False
        long = short = 0.
        holdings, opened = {}, {}
        used, closed = set(), set()
        for t, row in enumerate(result.daily, start=c.warmup+1):
            day, prev = days[t], days[t-1]
            j = (t-c.warmup-1) % c.rebalance
            if j == 0:
                check_basket(selected[prev],universe[prev],name,c,models)
                retired = set()
                basket = {(r["x"], r["y"]):r for r in selected[prev]}
                symbols = [s for pair in basket for s in pair]
                require(len(set(symbols)) == len(symbols) and len(basket) <= c.max_pairs,
                        "Overlapping positions or pair limit exceeded")
            sigs = decisions[prev]
            require(len(sigs) == len(basket) and set(basket) == {(s["x"],s["y"]) for s in sigs},
                    "Decision coverage")
            boundary = j == c.rebalance-1 or (c.end and day == days[-1])
            if c.drawdown_halt and nav <= peak*(1-c.drawdown_halt):
                halted = True
            check_decisions(sigs,basket,active[t-1],retired,holdings,entries,quotes,t,prev,
                            boundary,halted,nav,long+short,c,models)
            intervals = (day-prev).days
            if models.financing is carry:
                borrow = intervals * short * c.borrow_bps / 3650000
                funding = intervals * max(0, long-nav) * c.funding_bps / 3650000
            else:
                borrow, funding = models.financing(long,short,nav,intervals,c)
            mark_gain = sum(q*(quotes[s][t]-quotes[s][t-1]) for s,(q,_) in holdings.items())
            for s,(q,ident) in holdings.items():
                if q < 0:
                    entries[ident]["borrow"] += borrow*(-q*quotes[s][t-1])/short
                else:
                    entries[ident]["funding"] += funding*q*quotes[s][t-1]/long
            orders = by(fills[day], "id")
            changes = [s for s in sigs if s["action"] in ("enter", "exit")]
            require(len(changes) == len(orders) and set(orders) == {s["id"] for s in changes},
                    "Unmatched fills")
            fees = slip = traded = 0.
            for sig in changes:
                ident = sig["id"]
                pair = sig["x"], sig["y"]
                legs = orders[ident]
                require(len(legs)==2 and {f["symbol"] for f in legs}==set(pair), "Missing leg")
                amounts = {}
                for f in legs:
                    s, q = f["symbol"], f["qty"]
                    require(f["decision"] == prev and f["action"] == sig["action"]
                            and f["reason"] == sig["reason"], "Execution timing or reason")
                    near(f["price"], quotes[s][t], "Fill price")
                    volume = abs(q)*quotes[s][t]
                    near(f["notional"], volume, "Fill volume")
                    if models.execution is leg_cost:
                        fee, impact = c.fee_bps*volume/10000, c.slip_bps*volume/10000
                    else:
                        fee, impact = models.execution(volume,c)
                    near(f["fee"], fee, "Fee")
                    near(f["slippage"], impact, "Slippage")
                    fees += fee
                    slip += impact
                    traded += volume
                    amounts[s] = q*quotes[s][t-1]
                    if sig["action"] == "enter":
                        require(s not in holdings and s in active[t-1], "Duplicate or ineligible entry")
                        holdings[s] = q, ident
                    else:
                        require(s in holdings and holdings[s][1] == ident, "Phantom exit")
                        near(holdings.pop(s)[0], -q, "Exit size")
                a, b = (amounts[s] for s in pair)
                leg_costs = sum(f["fee"]+f["slippage"] for f in legs)
                spread = np.log(quotes[pair[0]][t])-sig["beta"]*np.log(quotes[pair[1]][t])
                if sig["action"] == "enter":
                    require(ident not in used and c.entry <= abs(sig["z"]) < c.stop
                            and a*sig["z"] < 0 and a*b < 0, "Entry side or threshold")
                    near(-b/a, sig["beta"], "Decision hedge")
                    near(abs(a)+abs(b), nav*basket[pair]["weight"], "Decision sizing")
                    used.add(ident)
                    entries[ident] = dict(sig,t=t,side=int(np.sign(a)),budget=abs(a)+abs(b),
                                          borrow=0.,funding=0.,fees=leg_costs,spread=spread)
                    opened[ident] = (t, pair, sum(f["qty"]*f["price"] for f in legs))
                else:
                    require(ident in trades and ident in opened, "No round trip")
                    start, old_pair, value = opened.pop(ident)
                    trade = trades[ident]
                    entry = entries.pop(ident)
                    for field in ("beta","side","budget","borrow","funding"):
                        near(trade[field],entry[field],"Trade "+field)
                    near(trade["entry_z"],entry["z"],"Entry score")
                    near(trade["exit_z"],sig["z"],"Exit score")
                    near(trade["signed_correction"],entry["side"]*(spread-entry["spread"]),"Spread move")
                    near(trade["total_cost"],entry["fees"]+leg_costs+entry["borrow"]+entry["funding"],
                         "Allocated costs")
                    require(pair == old_pair == (trade["x"],trade["y"]) and
                            trade["entered"] == days[start] and trade["exited"] == day and
                            trade["sessions"] == t-start and trade["reason"] == sig["reason"],
                            "Round trip mismatch")
                    near(trade["gross_pnl"], -sum(f["qty"]*f["price"] for f in legs)-value,
                         "Trade P&L")
                    near(trade["net_pnl"], trade["gross_pnl"]-trade["total_cost"], "Trade costs")
                    closed.add(ident)
            if j == c.rebalance-1 or (c.end and day == days[-1]):
                require(not holdings, "Positions crossed mandatory liquidation")
            stored = {p["symbol"]:p for p in marks[day]}
            require(len(marks[day])==len(holdings) and set(stored)==set(holdings), "Position set")
            values = []
            for s,(q,ident) in holdings.items():
                require(stored[s]["id"] == ident, "Position id")
                near(stored[s]["beta"],entries[ident]["beta"],"Frozen hedge")
                near(stored[s]["qty"],q,"Quantity")
                near(stored[s]["mark"],quotes[s][t],"Mark")
                values.append(q*quotes[s][t])
                near(stored[s]["value"],values[-1],"Position value")
            long, short = sum(max(0,v) for v in values), sum(max(0,-v) for v in values)
            old = nav
            nav += mark_gain - fees - slip - borrow - funding
            peak = max(peak,nav)
            checks_daily = dict(nav=nav, cash=nav-sum(values), fee=fees, slippage=slip,
                borrow=borrow, funding=funding, turnover=traded/old, net_return=nav/old-1,
                gross_return=mark_gain/old, drawdown=nav/peak-1, long=long, short=short,
                gross=(long+short)/nav, net=sum(values)/nav, open_pairs=len(holdings)/2,
                largest_name=max(map(abs,values),default=0.)/nav)
            for k,v in checks_daily.items():
                near(row[k],v,f"{name} {day.date()} {k}")
        require(closed == set(trades), "Extra trade")
        if not holdings:
            near(sum(r["net_pnl"] for r in result.trades), nav-c.capital, "Terminal P&L")
        checks[name] = dict(sessions=len(expected), fills=len(result.fills),
                            closed=len(closed), open=len(opened), reconciled=True)
    return checks


def future_check(study, prices, members, cut, models=None):
    """Shock every quote and remove all memberships strictly after a decision date."""
    import pandas as pd
    c = study.settings
    t = prices.index.get_loc(cut)
    if t < c.warmup or t >= prices.index.get_loc(study.runs[next(iter(study.runs))].daily[-1]["date"])-1:
        raise ValueError("Cut must be inside the experiment")
    shifted = prices.copy().astype(float)
    shifted.iloc[t+1:] *= np.random.default_rng(c.seed).uniform(.85,1.15,shifted.iloc[t+1:].shape)
    m = members[members.start <= cut].copy()
    m = m[m.known <= cut].copy()
    m["until"] = m.until.clip(upper=prices.index[t+1])
    other = run(shifted,m,c,list(study.runs),models)
    def same(left,right,field):
        a,b = (pd.DataFrame([r for r in rows if r[field] <= cut]) for rows in (left,right))
        try:
            pd.testing.assert_frame_equal(a,b,rtol=1e-12,atol=1e-12)
        except AssertionError as e:
            raise AuditError(f"Future sensitivity in {field} before {cut}: {e}") from e
    for key in ("folds","candidates"):
        same(getattr(study,key), getattr(other,key), "formation")
    for name,a in study.runs.items():
        b = other.runs[name]
        for key,field in [("signals","date"),("selected","formation"),("daily","date"),
                          ("positions","date"),("fills","date"),("trades","exited")]:
            same(getattr(a,key),getattr(b,key),field)
    return str(cut.date())
