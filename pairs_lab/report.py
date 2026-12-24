"""Portable offline research report, no external resources."""
from html import escape
from math import isfinite

import numpy as np
from .analytics import diagnostics


COLORS = ["#266797","#ae512d","#8466ac","#ac8312","#007760"]
LABELS = dict(correlation="Correlation",eg="Engle–Granger",joint="Joint count",
              jaccard="Jaccard",esabo="ESABO")


def fmt(x, code=".1%"):
    return format(x,code).replace("-","−") if isfinite(x) else "—"


def graph(study, column):
    runs = list(study.runs.values())
    dates = [r["date"] for r in runs[0].daily]
    data = np.array([[v[column] for v in r.daily] for r in runs])
    if column=="nav":
        data = data/study.settings.capital-1
    low, high = min(0.,data.min()), max(0.,data.max())
    if low == high:
        high = .01
    def x(i):
        return 75+934*i/(len(dates)-1)
    def y(v):
        return 18+222*(high-v)/(high-low)
    out = ['<svg role="img" aria-label="Portfolio paths" viewBox="0 0 1030 282">']
    for tick in np.linspace(low,high,5):
        out.append(f'<path d="M75 {y(tick)}h934" stroke="#dde4e7"/><text x="65" y="{y(tick)+5}" text-anchor="end">{tick:.1%}</text>')
    out.append(f'<path d="M75 {y(0)}h934" stroke="#81939b" stroke-dasharray="4 3"/>')
    for i in np.linspace(0,len(dates)-1,min(7,len(dates)),dtype=int):
        out.append(f'<text x="{x(i)-10}" y="266" text-anchor="middle">{dates[i]:%b %y}</text>')
    for j,series in enumerate(data):
        pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i,v in enumerate(series))
        out.append(f'<polyline class="s{j}" points="{pts}" stroke="{COLORS[j]}" stroke-width="1.65" fill="none"/>')
    return "".join(out)+"</svg>"


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def write_report(out,study,stats,ci,manifest):
    c = study.settings
    runs = list(study.runs.values())
    d = runs[0].daily
    plan = manifest["plan"]
    labels = {r.selector:f'<b style="color:{COLORS[i]}">● &nbsp;{LABELS[r.selector]}</b>'
              for i,r in enumerate(runs)}
    performance, risk, uncertainty, links, legend = [],[],[],[],[]
    stress = "double_cost_net" in stats
    for i,r in stats.iterrows():
        k = r.selector
        legend.append(f'<label><input type="checkbox" checked onchange="document.querySelectorAll(\'.s{i}\').forEach(el=>el.style.display=this.checked?\'\':\'none\')"> {labels[k]}</label>')
        performance.append([labels[k],fmt(r.net),fmt(r.cagr),fmt(r.vol),fmt(r.sharpe,".2f"),
            fmt(r.drawdown),f"{r.closed:,}",fmt(r.win_rate)] + ([fmt(r.double_cost_net)] if stress else []))
        risk.append([labels[k],fmt(r.gross),fmt(r.peak_gross),fmt(r.peak_abs_net),fmt(r.peak_name),
                     fmt(r.annual_turnover,".1f")+"×",f"{r.gross_pnl:,.0f}",f"{r.cost:,.0f}",f"{r.net_pnl:,.0f}"])
        q = ci[(ci.selector==k)&(ci.block==c.block)].iloc[0]
        if k != plan["baseline"]:
            uncertainty.append([labels[k],fmt(q.delta,".2%"),fmt(q.low,".2%"),fmt(q.high,".2%"),
                                "Includes zero" if q.low<=0<=q.high else "Excludes zero"])
        links.append([labels[k]]+[f'<a href="{k}/{v}.csv">{v}</a>' if (out/k/(v+".csv")).exists() else "—"
                                  for v in ("selected","signals","fills","positions","trades","daily")])
    diag = diagnostics(study,plan["baseline"])
    concentration = [[labels[x.selector],f"{x.common} / {x.baseline_slots}",
                      fmt(x.baseline_retained),x.distinct_pairs,x.stops,x.boundary_exits,
                      f"{x.top_three_net:,.0f}",f"{x.rest_net:,.0f}"] for x in diag.itertuples()]
    files = ["summary","annual","paired","diagnostics","factors","folds","candidates","double_cost"]
    exports = " · ".join(f'<a href="{f}.csv">{f.replace("_"," ").title()}</a>' for f in files if (out/(f+".csv")).exists())
    title = f'{d[0]["date"]:%d %b %Y} – {d[-1]["date"]:%d %b %Y}'
    shock = "Future shock passed at "+manifest["shock_cut"] if "shock_cut" in manifest else "Future shock not run"
    cohort = escape(plan.get("cohort","Membership provenance unspecified."))
    limits = " · ".join([
        f'Name entry cap {c.max_name:.1%}' if c.max_name else "No additional name cap",
        f'Drawdown halt {c.drawdown_halt:.1%}' if c.drawdown_halt else "Drawdown halt off",
        f'New short and ADV limits ({c.adv_fraction:.2%})' if c.adv_fraction else "No liquidity or borrow gate"
    ])
    open_count = int(stats.open.sum())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pairs research | {title}</title>
<style>
*{{box-sizing:border-box}}body{{background:#f3f5f4;color:#172f3b;font:15px/1.5 'Segoe UI',sans-serif;margin:0}}
main{{max-width:1170px;margin:auto;padding:34px 4%}}header{{border-top:4px solid #16776c;padding:22px 0 8px}}
small{{font-size:12px;font-weight:700;color:#146859;letter-spacing:1.5px}}
h1,h2{{letter-spacing:-.04em;margin:6px 0}}h1{{font-size:clamp(26px,4vw,40px)}}h2{{font-size:22px}}
p{{color:#46616b;margin:6px 0 14px}}section{{background:white;border:1px solid #dbe3e2;border-radius:12px;padding:18px 24px;margin:18px 0;break-inside:avoid}}
.wrap{{overflow:auto}}table{{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}}
td,th{{text-align:right;padding:10px 9px;border-bottom:1px solid #e5ebea}}tr:last-child td{{border:none}}
th{{font-size:12px;color:#526771}}td:first-child,th:first-child{{text-align:left;padding-left:0}}tr:hover td{{background:#f7faf9}}
label{{white-space:nowrap;cursor:pointer;margin-right:18px}}input{{accent-color:#147468}}svg{{width:100%;min-width:610px;display:block;margin-top:12px}}text{{font:13px 'Segoe UI',sans-serif;fill:#445e69}}
a{{color:#11665d}}aside{{background:#f9efda;padding:12px 16px;border-left:3px solid #ac8312}}
@media print{{body{{background:white}}main{{padding:0}}td,th{{font-size:10px;padding:6px}}}}
</style><main><header><small>PAIRS LAB &nbsp; / &nbsp; WALK-FORWARD STUDY</small>
<h1>Pair selection under common trading rules</h1><p>{title} &nbsp; · &nbsp; {len(d):,} sessions &nbsp; · &nbsp; {len(study.folds)} formations &nbsp; · &nbsp; {c.capital:,.0f} initial capital per book</p>
<aside>Exploratory simulation. {cohort} Adjusted closes approximate fills. {limits}.</aside></header>
<section><h2>Performance after costs</h2>
<p>Zero cash benchmark. Sharpe uses all sessions. Drawdown includes initial capital. {open_count} pair positions remain open across books.</p>
{table(["Selector","Total","CAGR","Ann. vol","Sharpe","Max DD","Trades","Win rate"]+(["Total at 2× costs"] if stress else []),performance)}
</section>
<section><h2>Cumulative net return</h2><p>Toggle a selector to isolate paths on both charts.</p>{"".join(legend)}
<div class="wrap">{graph(study,"nav")}</div><h2>Drawdown</h2><div class="wrap">{graph(study,"drawdown")}</div></section>
<section><h2>Exposure and trading costs</h2><p>Exposure is measured against closing NAV. Annual turnover counts both legs on entry and exit. P&amp;L is in account currency.</p>
{table(["Selector","Avg gross","Peak gross","Peak |net|","Peak name","Turnover","Gross P&amp;L","Costs","Net P&amp;L"],risk)}</section>
<section><h2>Selection overlap and profit concentration</h2>
<p>Shared slots count the same pair chosen on the same formation date as {LABELS[plan["baseline"]]}. The final columns split closed net P&amp;L between each book’s three highest P&amp;L pairs and all remaining pairs. This is a retrospective breakdown.</p>
{table(["Selector","Shared slots","Overlap","Unique pairs","Stops","Fold exits","Top 3","Rest"],concentration)}</section>
<section><h2>Annualised mean return difference vs {LABELS[plan["baseline"]]}</h2>
<p>Paired circular bootstrap with {c.block}-session blocks and {c.bootstrap_draws:,} draws. Pointwise 95% intervals assume representative blocks. They omit model search and universe uncertainty.</p>
{table(["Selector","Difference","Lower","Upper","Interval"],uncertainty)}</section>
<section><h2>Audit and exports</h2><p>All ledgers reconciled. {shock}. <a href="manifest.json">Run manifest</a></p>
<p>{exports}</p>{table(["Book","Formation","Decisions","Execution","Holdings","Round trips","Ledger"],links)}</section>
<p>{c.formation} training returns · {c.rebalance} sessions per fold · {escape(c.hedge)} · {escape(c.signal)} · {escape(c.sizing)} sizing · next-close execution · {c.fee_bps+c.slip_bps:g} bps each way · {c.borrow_bps:g} bps annual borrow · {c.funding_bps:g} bps annual funding</p></main></html>"""
    (out/"report.html").write_text(html,encoding="utf-8")
