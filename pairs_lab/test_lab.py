"""Run with python -m unittest pairs_lab.test_lab -v."""
import unittest
import tempfile
from pathlib import Path
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd

from . import (Settings, Models, run, reconcile, future_check, AuditError, summary,
               paired_intervals, factors)
from .models import moments, entropy, eg_score
from .config import validate
from .analytics import years
from .risk import Capacity


def fixture():
    cfg = Settings(formation=40, hedge_window=15, event_window=6, event_sigma=.65,
                   rebalance=7, lookback=10, max_hold=4, max_pairs=1,
                   pair_cap=1, capital=10000, fee_bps=1, slip_bps=4,
                   borrow_bps=365, funding_bps=0, block=2, bootstrap_draws=200)
    rng = np.random.default_rng(27)
    n = cfg.warmup+22
    index = pd.bdate_range("2020-01-01",periods=n)
    y = np.cumsum(rng.normal(0,.022,n))
    # Keep a positive formation beta, but avoid perfect collinearity.
    prices = pd.DataFrame({"X":100*np.exp(y+rng.normal(0,.01,n)), "Y":100*np.exp(y)},index=index)
    prices.iloc[cfg.warmup:,:] = 100.
    prices.iloc[cfg.warmup:cfg.warmup+2,0] = 103.
    members = pd.DataFrame(dict(symbol=["X","Y"],sector="G",known=index[0],
                                start=index[0],until=index[-1]+pd.Timedelta(days=1)))
    mods = Models()
    mods.signals["fixed"] = lambda past: (0.,.01)
    mods.hedges["unit"] = lambda x,y,c: 1.
    return prices,members,replace(cfg,hedge="unit",signal="fixed"),mods


class LabTest(unittest.TestCase):
    def setUp(self):
        self.p, self.m, self.c, self.mods = fixture()
        self.t = self.c.warmup

    def simulate(self, **changes):
        c = replace(self.c,**changes)
        a = run(self.p,self.m,c,["correlation"],self.mods)
        reconcile(a,self.p,self.m,self.mods)
        return a.runs["correlation"]

    def test_hand_calculated_short_roundtrip(self):
        r = self.simulate()
        t = self.t
        self.assertEqual(len(r.trades),1)
        f = r.fills
        self.assertEqual(f[0]["decision"], self.p.index[t])
        self.assertEqual(f[0]["date"], self.p.index[t+1])
        self.assertEqual(f[2]["date"], self.p.index[t+3])
        self.assertAlmostEqual(f[0]["qty"],-5000/103)
        self.assertAlmostEqual(f[1]["qty"],50)
        self.assertAlmostEqual(r.daily[0]["cash"],9995.)
        self.assertAlmostEqual(r.daily[0]["nav"],9995.)
        self.assertEqual(r.trades[0]["reason"],"reversion")
        self.assertEqual(r.signals[1]["action"],"hold")
        exit_value = 5000*100/103
        borrow = .0001*sum(short*(self.p.index[t+i+1]-self.p.index[t+i]).days
                           for i,short in [(1,5000),(2,exit_value)])
        pnl = 5000-exit_value-5-.0005*(5000+exit_value)-borrow
        self.assertAlmostEqual(r.daily[-1]["nav"],10000+pnl)
        self.assertAlmostEqual(r.trades[0]["net_pnl"],pnl)
        self.assertAlmostEqual(summary(r,self.c)["gross_pnl"],5000-exit_value)
        self.assertAlmostEqual(years(r).net.iloc[0],pnl/10000)

    def test_long_and_overshoot(self):
        self.p.iloc[self.t:self.t+2,0]=97
        self.p.iloc[self.t+2,0]=101
        r = self.simulate()
        self.assertGreater(r.fills[0]["qty"],0)
        self.assertLess(r.fills[1]["qty"],0)
        self.assertEqual(r.trades[0]["reason"],"reversion")
        self.assertGreater(r.trades[0]["signed_correction"],0)

    def test_no_fill_price_sizing(self):
        self.p.iloc[self.t+1,0] = 109.
        r = self.simulate()
        self.assertAlmostEqual(r.fills[0]["qty"],-5000/103)
        self.assertEqual(r.trades[0]["reason"],"stop")

    def test_fixed_hedge_and_timeout(self):
        self.p.iloc[self.t:self.t+7,0] = 103.
        r = self.simulate(max_hold=3)
        self.assertEqual(r.trades[0]["sessions"],3)
        self.assertEqual(r.trades[0]["reason"],"timeout")
        self.assertAlmostEqual(r.trades[0]["gross_pnl"],0.)
        self.assertLess(r.trades[0]["net_pnl"],0.)

    def test_liquidation(self):
        self.p.iloc[self.t:self.t+7,0] = 103.
        r = self.simulate(max_hold=20)
        self.assertEqual(r.trades[0]["reason"],"boundary")
        self.assertEqual(r.trades[0]["sessions"],6)
        self.assertEqual(r.daily[6]["open_pairs"],0)
        r = self.simulate(end=str(self.p.index[self.t+2].date()))
        self.assertEqual(r.daily[-1]["open_pairs"],0)
        self.assertEqual(r.trades[0]["reason"],"boundary")

    def test_mark_partial_and_exit_on_membership_loss(self):
        self.m.loc[0,"until"] = self.p.index[self.t+1]
        r = self.simulate()
        self.assertEqual(r.trades[0]["reason"],"membership")
        self.p = self.p.iloc[:self.t+2]
        r = self.simulate()
        self.assertEqual(len(r.trades),0)
        self.assertEqual(r.daily[-1]["open_pairs"],1)

    def test_known_date_and_sector_filter(self):
        self.m.loc[0,"known"] = self.p.index[self.t+1]
        self.assertFalse(self.simulate().fills)
        self.m.loc[0,"known"] = self.p.index[0]
        self.m.loc[0,"sector"]="H"
        self.assertFalse(self.simulate().fills)
        self.assertTrue(self.simulate(same_sector=False).fills)

    def test_risk_limits_and_financing(self):
        r = self.simulate(gross_stop=1.0001)
        self.assertEqual(r.trades[0]["reason"],"gross_stop")
        r = self.simulate(gross_target=2.2,pair_cap=2.2,gross_stop=3,funding_bps=365)
        self.assertGreater(r.trades[0]["funding"],0)
        r = self.simulate(pair_cap=.2)
        self.assertAlmostEqual(r.fills[0]["notional"],1000.)

    def test_reject_bad_quotes(self):
        self.p.iloc[self.t+1,0] = np.nan
        with self.assertRaisesRegex(ValueError,"Missing fill"):
            self.simulate()
        self.p.iloc[self.t+1,0] = 0
        with self.assertRaises(ValueError):
            self.simulate()
        with self.assertRaises(ValueError):
            validate(self.p.iloc[::-1],self.m)

    def test_reject_malformed_config(self):
        for changes in (dict(fee_bps=-1),dict(entry=.2),dict(max_hold=0),
                        dict(rebalance=1),dict(signal="typo"),dict(lookback=41)):
            with self.assertRaises(ValueError):
                self.simulate(**changes)

    def test_no_signal_when_spread_constant(self):
        self.p.iloc[self.t:,0] = 100.
        r = self.simulate()
        self.assertFalse(r.trades)
        self.assertTrue(np.isnan(summary(r,self.c)["sharpe"]))
        self.assertEqual(r.daily[-1]["nav"],10000.)

    def test_hypergeom_against_combinations(self):
        for n,a,b in ((9,3,4),(10,8,7),(12,0,6),(11,3,11)):
            h = [entropy(sum(i<a for i in sample)/n) for sample in combinations(range(n),b)]
            mu,sd = moments(n,a,b)
            self.assertAlmostEqual(mu,np.mean(h))
            self.assertAlmostEqual(sd,np.std(h))

    def test_eg_partial_regression(self):
        e = np.random.default_rng(2).standard_normal(60)
        e -= e.mean()
        x = np.column_stack([e[1:-1],np.diff(e)[:-1]])
        y = np.diff(e)[1:]
        theta,ss,_,_ = np.linalg.lstsq(x,y,rcond=None)
        se = np.sqrt(ss[0]/(len(y)-2)*np.linalg.inv(x.T@x)[0,0])
        self.assertAlmostEqual(eg_score(e),-theta[0]/se)

    def test_future_and_prefix(self):
        a = run(self.p,self.m,self.c,models=self.mods)
        future_check(a,self.p,self.m,self.p.index[self.t+1],self.mods)
        b = run(self.p.iloc[:self.t+3],self.m,self.c,models=self.mods)
        for name,r in b.runs.items():
            self.assertEqual(r.daily,a.runs[name].daily[:2])
        for r in a.runs.values():
            self.assertEqual(r.daily,a.runs["correlation"].daily)
        ci = paired_intervals(a,"correlation")
        self.assertTrue((ci[["low","high","delta"]]==0).all().all())

    def test_mutations(self):
        for table,key,bad in [("fills","qty",1.),("daily","nav",500.),("positions","value",0.),
                              ("trades","net_pnl",900.),("fills","decision",self.p.index[self.t+1]),
                              ("signals","beta",2.),("selected","score",99.),("signals","z",3.5),
                              ("trades","beta",7.),("trades","borrow",500.),("positions","beta",6.),
                              ("selected","rank",10),("signals","center",1.),("trades","exit_z",50.),
                              ("trades","signed_correction",1.),("signals","action","flat")]:
            a=run(self.p,self.m,self.c,["correlation"],self.mods)
            getattr(a.runs["correlation"],table)[0][key]=bad
            with self.assertRaises(AuditError):
                reconcile(a,self.p,self.m,self.mods)

    def test_halt_latches_even_after_recovery(self):
        self.p.iloc[self.t+2,0] = 110
        self.p.iloc[self.t+4,0] = 103
        r = self.simulate(drawdown_halt=.01)
        self.assertEqual(r.trades[0]["reason"],"drawdown_halt")
        self.assertEqual(r.trades[0]["exited"],self.p.index[self.t+3])
        self.assertEqual(r.signals[4]["reason"],"drawdown_halt")
        self.assertEqual(len(r.fills),4)

    def test_entry_concentration_limit(self):
        result = self.simulate(max_name=.49)
        self.assertEqual(result.signals[0]["reason"],"name_limit")
        self.assertFalse(result.fills)
        self.assertTrue(self.simulate(max_name=.50).fills)

    def test_short_capacity_and_liquidity(self):
        with self.assertRaises(ValueError):
            self.simulate(adv_fraction=.01)
        day = self.p.index[self.t]
        for record,reason in [(None,"missing_capacity"),((100.,5000.),"liquidity_limit"),
                              ((1e6,4999.),"borrow_unavailable"),((1e6,5000.),"divergence")]:
            limits = {(day,"Y"):(1e6,0.)}
            if record:
                limits[day,"X"] = record
            self.mods.capacity = Capacity(limits)
            r = self.simulate(adv_fraction=.01)
            self.assertEqual(r.signals[0]["reason"],reason)
            self.assertEqual(bool(r.trades),reason=="divergence")
        self.p.iloc[self.t:self.t+2,0] = 97
        self.assertEqual(self.simulate(adv_fraction=.01).signals[0]["reason"],"borrow_unavailable")

    def test_capacity_timestamp_and_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"capacity.csv"
            head = "date,known,symbol,adv,new_short\n"
            good = "2023-02-02,2023-02-01,X,2000,1000\n"
            p.write_text(head+good)
            self.assertEqual(len(Capacity.load(p).limits),1)
            for bad in (good+good,good.replace("02-01","02-03"),good.replace("2000","-1")):
                p.write_text(head+bad)
                with self.assertRaises(ValueError):
                    Capacity.load(p)

    def test_pending_decision_has_no_fill(self):
        pending = run(self.p.iloc[:self.t+1],self.m,self.c,["eg"],self.mods,observe_last=True)
        book = pending.runs["eg"]
        self.assertEqual(book.signals[-1]["action"],"enter")
        self.assertFalse(book.fills)
        self.assertFalse(book.daily)

    def test_plugins_portfolio_and_attribution(self):
        rng = np.random.default_rng(84)
        dates = pd.bdate_range("2019-01-01",periods=202)
        common = np.cumsum(rng.normal(0,.012,(len(dates),1)),axis=0)
        panel = pd.DataFrame(100*np.exp(common+rng.normal(0,.012,(len(dates),8))),
                             index=dates,columns=list("ABCDEFGH"))
        m = pd.DataFrame(dict(symbol=list(panel),sector=list("SSSSTTTT"),known=dates[0],
                              start=dates[0],until=dates[-1]+pd.Timedelta(days=1)))
        self.mods.scores["custom"] = lambda r: r["correlation"]+r["jaccard"]
        for hedge in ("ols","rolling","kalman"):
            c = replace(self.c,hedge=hedge,signal="ewma",sizing="inverse_vol",
                        max_pairs=3,max_per_sector=1,entry=1.25)
            a = run(panel,m,c,["custom","eg"],self.mods)
            reconcile(a,panel,m,self.mods)
            r = a.runs["custom"]
            self.assertTrue(r.trades)
            self.assertTrue(max(d["open_pairs"] for d in r.daily)<=2)
            self.assertAlmostEqual(factors(r,panel,"A",["C","E"]).pnl.sum(),
                                   r.daily[-1]["nav"]-c.capital)
            ci = paired_intervals(a,"eg")
            self.assertTrue(ci.equals(paired_intervals(a,"eg")))


if __name__ == "__main__":
    unittest.main()
