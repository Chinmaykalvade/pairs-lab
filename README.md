# Pairs Lab

A daily research simulator for isolating the effect of pair selection. Five books share formation dates, eligible candidates, capital, signals, exit rules and costs. The self-contained example uses 16 synthetic instruments across four groups, with persistent deviations around group random walks. Its returns illustrate mechanics only. No historical data, research archives or brokerage credentials are included.

## Run from the repository root

The Windows launcher uses Python on PATH or the bundled Codex Python if discoverable. No market download or API key is needed. Use a fresh output directory for each study.

~~~powershell
./pairs_lab/run.ps1 -Test
./pairs_lab/run.ps1 -Out pairs_lab/runs/next -CheckFuture -Stress
./pairs_lab/run.ps1 -Verify -Out pairs_lab/runs/next
./pairs_lab/run.ps1 -Evaluate -Out pairs_lab/runs/next
~~~

Alternatively, in a Python 3.12 environment with the versions in requirements.txt:

~~~sh
python -m pip install -r pairs_lab/requirements.txt
python -m unittest pairs_lab.test_lab -v
python -m pairs_lab --config pairs_lab/study.json --out pairs_lab/runs/next --check-future --stress
python -m pairs_lab.verify pairs_lab/runs/next --config pairs_lab/study.json
python -m pairs_lab.evaluate pairs_lab/runs/next --save pairs_lab/runs/next.evaluation.json
~~~

Start with report.html. Toggle a curve, open the daily CSV, then join a trade ID to signals, fills and positions within the same book. The manifest records inputs, code hashes, versions, checks, resolved settings and output hashes. Verification rereads all baseline books from disk, checks inputs and outputs, recalculates NAV and recomputes summary statistics. It cannot certify source data provenance or detect a jointly altered manifest and files. Stress ledgers are reconciled in memory and only the stress summary is persisted.

Evaluate requires Node 24 and the sibling backtest-integrity folder. It runs both test suites, reopens the archived book, checks the actual fold calendar and runs the five built-in selectors through a fixed four-asset replay fixture. It reports changed Python sources, economic flags and the limits of the evidence. Use the original config with -Config or --config. A pass is a software result. Check the research flags separately.

## Optional risk controls

All are disabled in the demo. In settings, set max_name to limit a single leg's absolute proposed dollars as a fraction of NAV. A drawdown_halt of 0.10 triggers on a 10% peak-to-close decline, orders liquidation at the next close and permanently blocks re-entry for that run. Neither limits losses during gaps. Check signals.csv for vetoes.

For capacity checks supply a top-level capacity CSV path relative to the plan and set settings.adv_fraction to a positive fraction up to one. Its columns are date, known, symbol, adv, new_short. Dates use YYYY-MM-DD. One row per decision date and ticker must describe trailing average daily dollar volume and additional short dollars available at that close, known no later than that date. No forward fill. Missing information blocks the pair. Both legs must fit the volume limit and the short leg must have sufficient availability. This models entry only. Recalls, exit liquidity, broker confirmation, intra-session timestamps and fill impacts are outside scope. Python callers can supply Models(capacity=Capacity.load(path)) using Capacity from pairs_lab.risk.

## Change one assumption

Copy study.json beside the original, give it a new name and change a single setting. Paths to data are relative to the plan. Pass the new path via -Config or --config. The selectors are correlation, eg, joint, jaccard and esabo. Keep the baseline among them. If there are no factor data, omit market and sector_etfs. Use settings.end only for a scheduled final close that exists in the panel. Omit it to mark open positions at the end of an unfinished fold.

| Setting | Choices or units |
|---|---|
| hedge | ols frozen at formation, rolling over hedge_window, kalman refiltered over formation history at each prospective entry |
| signal | zscore using a lagged sample mean and sample SD, ewma using exponentially weighted levels and volatility |
| sizing | equal gross, inverse_vol using formation OLS pair risk |
| same_sector | true restricts pairs to a single sector, false counts each represented sector against the limit |
| gross_target, pair_cap, gross_stop | Fractions of NAV. The last is a next-close liquidation trigger, not an intraday guarantee |
| fee_bps, slip_bps | One-way charge on each leg's actual fill notional |
| borrow_bps, funding_bps | Annual rate per short dollar and long dollar above equity, ACT/365 |
| block, bootstrap_draws, seed | Circular moving-block estimation of paired annualised mean daily return differences |

For a custom metric, use the Python API. This example changes only selection. Scores are ranked high to low.

~~~python
from pairs_lab import Models, Settings, load, run, reconcile, paired_intervals

prices, members = load("pairs_lab/synthetic.csv", "pairs_lab/universe.csv")
models = Models()
models.scores["hybrid"] = lambda row: 0.5 * (row["correlation"] + row["jaccard"])
cfg = Settings(formation=126, rebalance=42, max_pairs=4, max_per_sector=1)
study = run(prices, members, cfg, ["hybrid", "correlation"], models)
print(reconcile(study, prices, members, models))
print(paired_intervals(study, "correlation"))
~~~

Models also exposes named hedges (past log arrays x,y and settings → beta), signals (past spread → centre, scale), sizing (risk vector → positive relative weights), execution (absolute notional and settings → fee, slippage), financing (long, short, NAV, days, settings → borrow, funding) and exit (side, z, sessions, settings → reason or empty string). Keep extensions pure. The verifier reuses injected cost functions, so new cost conventions need their own independent tests. CLI reports use built-in selectors. The engine does not simulate arbitrary execution delays or an order book.

## Input contracts

- Prices CSV has Date and one column per symbol, unique ISO dates in increasing order, and positive adjusted prices in one currency. The session calendar is the row order. Validate exchange holidays and missing entire sessions upstream. An absent training quote excludes that name for that formation. Missing required decision, fill or mark quotes abort the run. No stale valuation or fabricated delisting return.
- Universe CSV has symbol, sector, known, start, until. Membership is available when known and effective on [start, until). Use non-overlapping dated rows and stable identifiers. Loss of membership or a sector change retires the pair at the decision close and triggers an exit at the next close. Pending orders are assumed executable. Supply through-exit prices.
- The bundled universe and close panel are synthetic. To run private data, keep a separate config with its inputs under ignored data/ and use --config data/study.json. Use point-in-time membership, dated borrow and liquidity inputs before interpreting portfolio results.

## Clock, scores and accounting

1. At decision close t the model uses formation returns through t−1. An additional event_window of prior returns estimates each date's sample volatility. Events are downside log returns below minus event_sigma times that prior volatility. A is the alphabetically earlier name. Correlation uses log returns. Engle–Granger ranks the negative lagged-level t-statistic of demeaned OLS residuals with one lag of differences, no constant in the second stage. This is an ordering, with no unit-root screening or cointegration significance claim.
2. Joint count and Jaccard use simultaneous events. ESABO standardises binary AND entropy under exact uniform fixed-count permutation moments in floating point. It is a ranking feature, not a Markov p-value. The shared filter requires usable scores, nondegenerate spread risk and a positive formation slope no larger than max_beta. This deliberately excludes some candidates even for correlation. Ties break alphabetically. Greedy selection prevents repeated names. Unfilled slots and clipped weights stay in cash.
3. At close t form log A − beta log B. Centre and scale come from the prior lookback closes at the current beta. Beta, centre and scale freeze at entry decision until exit. Kalman uses rebased log prices, intercept and slope random walks, fixed noise variances in models.py, and no smoothing with future observations. The intercept is absorbed by centring. The signal enters at entry ≤ |z| < stop. Positive z shorts A. Negative z buys A. For side s the exit tests are s×z ≥ −exit or s×z ≤ −stop. Overshoots count. Maximum hold counts fill-to-fill session intervals.
4. At t allocate gross G using current NAV. Submit fractional quantities sG/[(1+beta)Aₜ] and −s beta G/[(1+beta)Bₜ]. The next close executes those exact quantities. Exit signals also fill one close later. No same-decision reuse of pending exit capacity. Gap moves can breach target weights. No automatic rehedging. Fold boundaries flatten all positions by scheduled orders one session before the boundary close.
5. Cash changes by signed trade proceeds less commission and cash slippage. Prior marked exposures accrue borrow and funding over calendar days. NAV equals cash plus signed marked holdings. Zero interest on free cash and no short rebate. Adjusted units approximate total returns. Explicit dividends, splits, taxes, margin calls, borrow recalls and impact need separate modelling with raw data.
6. Reported returns include idle sessions. Sharpe uses zero cash return and 252 sessions. Turnover counts both sides. Exposure uses marked NAV. Market and sector-minus-market regression coefficients describe the sample. Dollar attribution uses lagged NAV and an unexplained remainder including intercept and residual. Bootstrap intervals are pointwise, reuse common blocks across books and do not correct search bias or establish a holdout.

## Where to inspect results

| File | Question answered |
|---|---|
| folds.csv, candidates.csv | What was available, fitted, scored and excluded? |
| selected.csv, signals.csv | What was chosen and why was an order placed or skipped? |
| fills.csv, positions.csv, trades.csv | Which quantities changed, what was held, how did each round trip end? |
| daily.csv, summary.csv, annual.csv | Did gains survive costs and adverse periods? |
| diagnostics.csv, paired.csv | Are selectors choosing different pairs? Is the measured difference stable across block lengths? |
| factors.csv, double_cost.csv | What systematic exposures and cost sensitivity remain? |

Per-book files appear when there are records. Python verifies the daily ledger. Node evaluates replay and fold timing. No historical order tape is implied. The optional panel shock is sampled at one cut. The synthetic replay checks all cuts, including pending last-close decisions through observe_last=True. That mode is reserved for replay and has no final fill. Passing these checks cannot eliminate every source of leakage.

## Integrity dependency

The offline evaluator includes a subset of [backtest-integrity](https://github.com/Chinmaykalvade/backtest-integrity/tree/0bdf574bca70e611d3ac8a8c99ebdd4a6ce6b133) at commit 0bdf574. Its [MIT licence](backtest-integrity/LICENSE) applies to the files in that directory.
