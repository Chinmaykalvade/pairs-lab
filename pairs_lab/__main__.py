"""Run one config from the workspace root with python -m pairs_lab."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .config import Settings, load
from .engine import run
from .models import Models
from .risk import Capacity
from .analytics import summary, paired_intervals, years, factors, diagnostics
from .audit import reconcile, future_check

HERE = Path(__file__).resolve().parent


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(frame, path):
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"study.json")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--stress", action="store_true", help="Repeat with twice all costs")
    parser.add_argument("--check-future", action="store_true", help="Perturb future at midpoint")
    args = parser.parse_args()
    out = args.out
    if out.exists():
        parser.error(f"{out} exists. Choose a fresh directory.")
    plan = json.loads(args.config.read_text(encoding="utf-8-sig"))
    unknown = set(plan)-{"prices","membership","cohort","settings","selectors","baseline","market","sector_etfs","capacity"}
    if unknown:
        parser.error(f"Unexpected config keys {unknown}")
    cfg = Settings(**plan.get("settings",{}))
    paths = [args.config.parent/plan[key] for key in ("prices","membership")]
    prices, members = load(*paths)
    models = Models()
    if "capacity" in plan:
        paths.append(args.config.parent/plan["capacity"])
        models.capacity = Capacity.load(paths[-1])
    baseline = plan["baseline"]
    if baseline not in plan["selectors"]:
        parser.error("Baseline must be one of the selectors")
    if plan.get("sector_etfs") and not plan.get("market"):
        parser.error("Sector spreads require a market series")
    manifest = dict(plan=plan, resolved=asdict(cfg), python=platform.python_version(),
                    pandas=pd.__version__, numpy=np.__version__,
                    sha256={p.name:fingerprint(p) for p in [args.config,*paths,*sorted(HERE.glob("*.py"))]})
    print("Running shared walk-forward study ...",flush=True)
    study = run(prices,members,cfg,plan["selectors"],models)
    manifest["checks"] = reconcile(study,prices,members,models)
    runs = list(study.runs.values())
    if args.check_future:
        print("Replaying with perturbed quotes and membership ...",flush=True)
        cut = runs[0].daily[len(runs[0].daily)//2]["date"]
        manifest["shock_cut"] = future_check(study,prices,members,cut,models)
    stats = pd.DataFrame([summary(r,cfg) for r in runs])
    blocks = sorted({max(1,cfg.block//2),cfg.block,2*cfg.block})
    ci = pd.concat([paired_intervals(study,baseline,b) for b in blocks if
                    b == cfg.block or 2*b <= len(runs[0].daily)], ignore_index=True)
    attribution = None
    if plan.get("market"):
        attribution = pd.concat([factors(r,prices,plan["market"],plan.get("sector_etfs",[]))
                                 for r in runs],ignore_index=True)
    if args.stress:
        print("Replaying at double costs ...",flush=True)
        c2 = replace(cfg,**{k:2*v for k,v in asdict(cfg).items() if k.endswith("_bps")})
        stress = run(prices,members,c2,plan["selectors"],models)
        manifest["stress_checks"] = reconcile(stress,prices,members,models)
        stress_stats = pd.DataFrame([summary(r,c2) for r in stress.runs.values()])
        stats["double_cost_net"] = stress_stats.net
        del stress
    from .report import write_report
    out.mkdir(parents=True)
    write_csv(stats,out/"summary.csv")
    if args.stress:
        write_csv(stress_stats,out/"double_cost.csv")
    write_csv(ci,out/"paired.csv")
    write_csv(diagnostics(study,baseline),out/"diagnostics.csv")
    write_csv(pd.concat([years(r) for r in runs]),out/"annual.csv")
    if attribution is not None:
        write_csv(attribution,out/"factors.csv")
    write_csv(pd.DataFrame(study.folds),out/"folds.csv")
    write_csv(pd.DataFrame(study.candidates),out/"candidates.csv")
    for result in runs:
        folder = out/result.selector
        folder.mkdir()
        for key in ("selected","signals","fills","positions","trades","daily"):
            records = getattr(result,key)
            if records:
                write_csv(pd.DataFrame(records),folder/(key+".csv"))
    write_report(out,study,stats,ci,manifest)
    manifest["outputs"] = {p.relative_to(out).as_posix(): fingerprint(p)
                           for p in sorted(out.rglob("*")) if p.is_file()}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(stats[["selector","net","sharpe","drawdown","closed","cost"]].round(4).to_string(index=False))
    print(out.resolve()/"report.html")


if __name__ == "__main__":
    main()
