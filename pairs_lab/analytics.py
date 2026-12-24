"""Descriptive portfolio metrics and paired, circular-block uncertainty."""
import numpy as np
import pandas as pd


def summary(run, cfg):
    d = pd.DataFrame(run.daily)
    r = d.net_return
    trades = pd.DataFrame(run.trades)
    v = r.std(ddof=1)
    cost = d[["fee","slippage","funding","borrow"]].sum()
    return dict(selector=run.selector, net=d.nav.iloc[-1]/cfg.capital-1,
        cagr=(d.nav.iloc[-1]/cfg.capital)**(252/len(r))-1,
        vol=v*np.sqrt(252), sharpe=r.mean()/v*np.sqrt(252) if v>1e-12 else np.nan,
        drawdown=d.drawdown.min(), gross=d.gross.mean(), peak_gross=d.gross.max(),
        peak_abs_net=d.net.abs().max(), peak_name=d.largest_name.max(),
        active=(d.open_pairs>0).mean(), annual_turnover=d.turnover.mean()*252,
        closed=len(trades), open=int(d.open_pairs.iloc[-1]),
        win_rate=(trades.net_pnl>0).mean() if len(trades) else np.nan,
        average_hold=trades.sessions.mean() if len(trades) else np.nan,
        correction=trades.signed_correction.mean() if len(trades) else np.nan,
        gross_pnl=d.nav.iloc[-1]-cfg.capital+cost.sum(), cost=cost.sum(),
        net_pnl=d.nav.iloc[-1]-cfg.capital, **cost.to_dict())


def paired_intervals(study, baseline, block=None):
    """Moving-block circular resampling of the mean difference, common starts for every method."""
    c = study.settings
    block = c.block if block is None else block
    returns = pd.DataFrame({k:[r["net_return"] for r in v.daily] for k,v in study.runs.items()})
    x = returns.sub(returns[baseline],axis=0).to_numpy()
    n = len(x)
    if block < 1 or n < 2*block or c.bootstrap_draws < 100:
        raise ValueError("Bootstrap needs at least 2 blocks and 100 draws")
    rng = np.random.default_rng(c.seed)
    cumulative = np.vstack((np.zeros(x.shape[1]), np.cumsum(np.tile(x,(2,1)),axis=0)))
    full, rest = divmod(n, block)
    samples = []
    for i in range(0,c.bootstrap_draws,128):
        starts = rng.integers(n, size=(min(128,c.bootstrap_draws-i),full+1))
        ix, last = starts[:,:full], starts[:,-1]
        sums = (cumulative[ix+block]-cumulative[ix]).sum(axis=1)
        samples.append((sums+cumulative[last+rest]-cumulative[last])*252/n)
    lo,hi = np.quantile(np.vstack(samples), [.025,.975],axis=0)
    return pd.DataFrame(dict(selector=returns.columns,baseline=baseline,block=block,
                             delta=x.mean(axis=0)*252,low=lo,high=hi))


def factors(run, prices, market, sector_etfs):
    """Net daily return regression. Market plus sector-minus-market spreads."""
    d = pd.DataFrame(run.daily).set_index("date")
    f = prices[[market,*sector_etfs]].pct_change(fill_method=None).loc[d.index]
    if f.isna().any().any():
        raise ValueError("Missing factor observation")
    for col in sector_etfs:
        f[col] -= f[market]
    a = np.column_stack((np.ones(len(f)), f.values))
    y = d.net_return.to_numpy()
    beta,_,rank,_ = np.linalg.lstsq(a,y,rcond=None)
    if rank != a.shape[1] or len(y) <= rank:
        raise ValueError("Factor model not identified")
    fitted = a @ beta
    contribution = f.mul(beta[1:],axis=1)
    contribution["unexplained"] = y - contribution.sum(axis=1)
    contribution = contribution.mul(d.nav/(1+y),axis=0).sum()
    table = pd.DataFrame(dict(factor=list(f)+["unexplained"],
                              beta=list(beta[1:])+[np.nan], pnl=contribution.values))
    table["selector"] = run.selector
    table["r_squared"] = 1-np.var(y-fitted)/np.var(y) if np.var(y)>1e-20 else np.nan
    return table


def years(run):
    d = pd.DataFrame(run.daily)
    return pd.DataFrame([dict(year=year, selector=run.selector,
         sessions=len(group), net=(1+group.net_return).prod()-1, gross=group.gross.mean(),
         turnover=group.turnover.sum(), cost=group[["fee","slippage","funding","borrow"]].sum().sum())
         for year,group in d.groupby(d.date.dt.year)])


def diagnostics(study, baseline):
    """Count repeated formation slots. Exclude contributions from matching empty baskets."""
    def slots(book):
        return {(r["formation"], r["x"], r["y"]) for r in book.selected}

    base = slots(study.runs[baseline])
    records = []
    for key,book in study.runs.items():
        selected = slots(book)
        common = len(base & selected)
        overlap = common / len(base) if base else np.nan
        trades = pd.DataFrame(book.trades)
        total = sum(t["net_pnl"] for t in book.trades)
        best = (trades.groupby(["x","y"]).net_pnl.sum().nlargest(3).sum()
                if len(trades) else 0.)
        records.append(dict(selector=key, baseline=baseline, selected=len(selected),
            baseline_slots=len(base), common=common, baseline_retained=overlap,
            distinct_pairs=len({(x,y) for _,x,y in selected}),
            inactive_folds=len(study.folds)-len({d for d,_,_ in selected}),
            entry_count=sum(s["action"]=="enter" for s in book.signals),
            stops=sum(t["reason"]=="stop" for t in book.trades),
            boundary_exits=sum(t["reason"]=="boundary" for t in book.trades),
            gross_rejections=sum(s["reason"]=="gross_limit" for s in book.signals),
            closed_net=total, top_three_net=best, rest_net=total-best))
    return pd.DataFrame(records)
