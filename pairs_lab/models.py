"""Pure historical models. Log prices throughout. Custom selectors receive one metrics dict."""
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from math import lgamma, sqrt
from typing import Callable
from .risk import Capacity

import numpy as np

EPS = 1e-10


def entropy(p):
    p = np.asarray(p, float)
    q = np.clip(p, 1e-300, 1)
    r = np.clip(1-p, 1e-300, 1)
    return -p*np.log(q) - (1-p)*np.log(r)


@lru_cache(maxsize=16384)
def moments(n, a, b):
    """Hypergeometric support and log weights normalised in float64."""
    k = np.arange(max(0, a+b-n), min(a, b)+1)
    if k.size < 2:
        return float(entropy(k[0]/n)), 0.
    logw = np.array([-lgamma(i+1)-lgamma(a-i+1)-lgamma(b-i+1)-lgamma(n-a-b+i+1)
                     for i in k])
    w = np.exp(logw - logw.max())
    w /= w.sum()
    h = entropy(k/n)
    mu = w @ h
    return mu, sqrt(w @ ((h-mu)**2))


def ols(x, y, cfg):
    """Slope of x on y with intercept."""
    z = y - y.mean()
    ss = z @ z
    return (x-x.mean()) @ z / ss if ss > EPS else np.nan


def rolling(x, y, cfg):
    return ols(x[-cfg.hedge_window:], y[-cfg.hedge_window:], cfg)


def kalman(x, y, cfg):
    """Random walk intercept/slope on rebased logs. Fixed research priors."""
    state, cov = np.array([0., 1.]), np.diag([.01, .25])
    process = np.diag([1e-6, 1e-5])
    for a, b in zip(x-x[0], y-y[0]):
        h = np.array([1., b])
        cov += process
        v = cov @ h
        gain = v / (h @ v + 1e-4)
        state += gain * (a - h @ state)
        cov -= np.outer(gain, v)
    return state[1]


def eg_score(residual):
    """Negative t on lagged residual, one lag of differences, no constant.
    Used as an Engle-Granger ranking only. No critical values or p-values.
    """
    dy = np.diff(residual)
    target, level, lag = dy[1:], residual[1:-1], dy[:-1]
    denom = lag @ lag
    if denom < EPS:
        return np.nan
    partial = level - lag * ((lag @ level)/denom)
    ss = partial @ partial
    if ss < EPS:
        return np.nan
    theta = partial @ target / ss
    error = target - theta*partial
    error -= lag * ((lag @ error)/denom)
    variance = error @ error / (len(target)-2)
    return -theta * sqrt(ss / variance) if variance > 1e-16 else np.nan


def zscore(past):
    return past.mean(), past.std(ddof=1)


def ewma(past):
    # Faster adjustment to changes in volatility. Half-life is one quarter window.
    w = 2. ** (np.arange(1-len(past), 1)/(len(past)/4))
    w /= w.sum()
    mu = w @ past
    return mu, np.sqrt(w @ ((past-mu)**2)/(1-w@w))


def equal(vols):
    return np.ones_like(vols)


def inverse_vol(vols):
    return 1. / vols


def leg_cost(notional, cfg):
    """Commission and cash equivalent of adverse slippage, in account currency."""
    return notional*cfg.fee_bps/1e4, notional*cfg.slip_bps/1e4


def carry(long, short, nav, days, cfg):
    """Segregated short proceeds. No cash yield or short rebate."""
    return (short*cfg.borrow_bps*days/3650000,
            max(long-nav, 0)*cfg.funding_bps*days/3650000)


def exit_rule(side, z, age, cfg):
    if side*z >= -cfg.exit:
        return "reversion"
    if side*z <= -cfg.stop:
        return "stop"
    if age >= cfg.max_hold:
        return "timeout"
    return ""


@dataclass
class Models:
    """Plug-ins may only consume information available at decision time."""
    scores: dict = field(default_factory=lambda: {
        name: (lambda row, key=name: row[key])
        for name in ("correlation", "eg", "jaccard", "joint", "esabo")
    })
    hedges: dict = field(default_factory=lambda: {"ols": ols, "rolling": rolling, "kalman": kalman})
    signals: dict = field(default_factory=lambda: {"zscore": zscore, "ewma": ewma})
    sizing: dict = field(default_factory=lambda: {"equal": equal, "inverse_vol": inverse_vol})
    execution: Callable = leg_cost
    financing: Callable = carry
    exit: Callable = exit_rule
    capacity: Capacity | None = None


def features(history, groups, cfg):
    """All candidate metrics computed once per fold. History excludes signal date."""
    eligible = sorted(s for s in groups if history[s].notna().all())
    if len(eligible) < 2:
        return [], eligible
    logs = np.log(history[eligible])
    returns = logs.diff().iloc[1:]
    vol = returns.rolling(cfg.event_window).std().shift()
    flags = (returns < -cfg.event_sigma*vol).iloc[-cfg.formation:].to_numpy(dtype=int).T
    r = returns.iloc[-cfg.formation:].to_numpy().T
    levels = logs.iloc[-cfg.formation:].to_numpy().T
    counts, joint = flags.sum(axis=1), flags @ flags.T
    centered = r - r.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    corr = centered @ centered.T / np.maximum(np.outer(norms, norms), 1e-24)
    rows = []
    for i, j in combinations(range(len(eligible)), 2):
        x, y = eligible[i], eligible[j]
        if cfg.same_sector and groups[x] != groups[y]:
            continue
        a, b, k = int(counts[i]), int(counts[j]), int(joint[i,j])
        mu, sd = moments(cfg.formation, min(a,b), max(a,b))
        beta = ols(levels[i], levels[j], cfg)
        spread = levels[i] - beta*levels[j]
        eg = eg_score(spread-spread.mean())
        risk = np.std((r[i]-beta*r[j])/(1+abs(beta)), ddof=1)
        failure = ""
        if not (EPS < beta <= cfg.max_beta):
            failure = "ols_beta"
        elif min(norms[i], norms[j], sd, risk) <= EPS or not np.isfinite(eg):
            failure = "degenerate"
        rows.append(dict(x=x, y=y, sector_x=groups[x], sector_y=groups[y],
                         a=a, b=b, joint=k, correlation=round(float(corr[i,j]), 14), eg=eg,
                         jaccard=k/(a+b-k) if a+b else np.nan,
                         esabo=(entropy(k/cfg.formation)-mu)/sd if sd>EPS else np.nan,
                         formation_beta=beta, pair_vol=risk, exclusion=failure))
    return rows, eligible


def select(rows, selector, cfg, models):
    """Disjoint instruments. Sector budgets count each represented sector once per pair."""
    ranked = []
    for row in rows:
        if not row["exclusion"]:
            score = float(models.scores[selector](row.copy()))
            if not np.isfinite(score):
                raise ValueError(f"Non-finite score for {selector}")
            ranked.append(dict(row, score=score))
    ranked.sort(key=lambda r: (-r["score"], r["x"], r["y"]))
    basket, seen, sectors = [], set(), {}
    for rank, row in enumerate(ranked, 1):
        names = {row["x"], row["y"]}
        tags = {row["sector_x"], row["sector_y"]}
        if seen & names or any(sectors.get(t, 0) >= cfg.max_per_sector for t in tags):
            continue
        seen |= names
        for tag in tags:
            sectors[tag] = sectors.get(tag, 0) + 1
        basket.append(dict(row, rank=rank))
        if len(basket) == cfg.max_pairs:
            break
    if basket:
        v = np.array([r["pair_vol"] for r in basket])
        w = np.asarray(models.sizing[cfg.sizing](v), float)
        if w.shape != v.shape or not np.isfinite(w).all() or min(w) <= 0:
            raise ValueError("Invalid sizing weights")
        # Unfilled slots stay in cash. Do not lever up the survivors.
        for row, size in zip(basket, w/w.sum()):
            row["weight"] = min(cfg.pair_cap, cfg.gross_target*size*len(basket)/cfg.max_pairs)
    return basket
