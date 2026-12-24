"""Replay the real Python engine through the sibling Node backtest-integrity suite."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from .config import Settings
from .engine import run
from .audit import require


def bridge(**request):
    cmd = ["node", str(Path(__file__).with_name("bridge.mjs"))]
    res = subprocess.run(cmd, text=True, encoding="utf-8", capture_output=True,
                         input=json.dumps(request, allow_nan=False), timeout=60)
    require(res.returncode == 0, f"Integrity evaluator failed: {res.stderr[:1500]}")
    return json.loads(res.stdout)


def fold_check(prices, cfg, folds, sessions):
    """All estimators use trailing data, no future labels. Testing begins at first fill."""
    tests = []
    start = cfg.warmup
    days = prices.index
    require(len(folds) == (sessions+cfg.rebalance-1)//cfg.rebalance, "Fold count")
    for row in folds:
        fit = days.get_loc(pd.Timestamp(row["formation"]))
        last = days.get_loc(pd.Timestamp(row["fit_through"]))
        fill = days.get_loc(pd.Timestamp(row["first_fill"]))
        require((fit,last,fill) == (start,start-1,start+1), "Wrong formation clock")
        tests.append(dict(trainStart=fit-cfg.warmup, trainEnd=last, labelEnd=last,
                          fitAt=fit, testStart=fill,
                          testEnd=min(start+cfg.rebalance, cfg.warmup+sessions)))
        start += cfg.rebalance
    result = bridge(mode="folds", folds=tests, embargo=0)
    require(result["ok"], str(result))
    return result


def trace(study, days, names):
    """One pair per book in this probe. Include the final decision even without a fill."""
    actions = {"flat":1,"hold":2,"enter":3,"exit":4}
    def value(x):
        return round(float(x),9) if np.isfinite(x) else 0.
    out = []
    for book in study.runs.values():
        block = np.zeros((len(days),8))
        for s in book.signals:
            i = days.get_loc(s["date"])
            pair = 1+names.index(s["x"])*len(names)+names.index(s["y"])
            block[i,:4] = [pair, actions[s["action"]],value(s["z"]),value(s["beta"])]
        for r in book.daily:
            block[days.get_loc(r["date"]),4:7] = [round(r["nav"],6),round(r["cash"],6),r["open_pairs"]]
        for f in book.fills:
            block[days.get_loc(f["date"]),7] += value(f["qty"])*(names.index(f["symbol"])+1)
        out.append(block)
    return np.column_stack(out).tolist()


def exhaustive():
    """Deterministic, fully disclosed fixture independent of the market data provider."""
    n = 55
    rng = np.random.default_rng(189)
    days = pd.bdate_range("2020-01-02",periods=n)
    names = ["A","B","C","D"]
    common = np.cumsum(rng.normal(0,.02,(n,1)),axis=0)
    tape = np.rint(100_000_000*np.exp(common+rng.normal(0,.012,(n,4)))).astype(int).tolist()
    members = pd.DataFrame(dict(symbol=names,sector="S",known=days[0],start=days[0],
                                until=days[-1]+pd.Timedelta(days=1)))
    cfg = Settings(formation=20,event_window=5,event_sigma=.65,rebalance=10,lookback=8,
                   hedge_window=12,max_pairs=1,max_hold=4,entry=1.,stop=5.,pair_cap=.25)
    requests = bridge(mode="requests", prices=tape)
    responses = []
    for matrix in requests:
        dates = days[:len(matrix)]
        panel = pd.DataFrame(matrix,index=dates,columns=names)/1e6
        study = run(panel,members,cfg,observe_last=True)
        if not responses:
            activity = {key:sum(s["action"]=="enter" for s in book.signals)
                        for key,book in study.runs.items()}
            require(min(activity.values()) > 0, f"Inactive book: {activity}")
        responses.append(dict(matrix=matrix,trace=trace(study,dates,names)))
    cols = list(range(8*len(activity)))
    result = bridge(mode="compare", prices=tape, responses=responses, required=cols)
    require(result["status"] == "pass" and result["cuts"] == n-1, "Incomplete replay")
    return dict(**result, assets=names, entries=activity, trace_columns=len(cols))


if __name__ == "__main__":
    print(json.dumps(exhaustive(), indent=2))
