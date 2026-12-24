"""Reload exported CSVs, verify input/output checksums and reconstruct the ledgers."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .__main__ import fingerprint, HERE
from . import Settings, load, Run, Study, reconcile, summary, Models
from .risk import Capacity
from .audit import require


def verify(out, config):
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    plan = json.loads(config.read_text(encoding="utf-8-sig"))
    require(plan == manifest["plan"], "Use the original study plan")
    paths = [config.parent/plan[k] for k in ("prices","membership")]
    if "capacity" in plan:
        paths.append(config.parent/plan["capacity"])
    for file in [config,*paths]:
        require(fingerprint(file) == manifest["sha256"][file.name], f"Changed input {file.name}")
    actual = {p.relative_to(out).as_posix():fingerprint(p) for p in out.rglob("*")
              if p.is_file() and p.suffix in (".csv",".html")}
    require(actual==manifest["outputs"], "Changed, missing or extra CSV / HTML output")
    prices,members = load(*paths[:2])
    models = Models(capacity=Capacity.load(paths[2]) if len(paths)>2 else None)
    cfg = Settings(**manifest["resolved"])
    require(cfg == Settings(**plan.get("settings",{})), "Resolved settings differ from the plan")
    books = {}
    for k in plan["selectors"]:
        require(k in ("correlation","eg","joint","jaccard","esabo"), "Unknown selector")
        book = Run(k)
        for key in ("selected","signals","positions","daily","trades","fills"):
            file = out/k/(key+".csv")
            if not file.exists():
                continue
            table = pd.read_csv(file, float_precision="round_trip",keep_default_na=False,
                                na_values={f:[""] for f in ("beta","center","scale","z")},
                                dtype={v:str for v in ("symbol","x","y","sector_x","sector_y")})
            for col in ("date","decision","formation","entered","exited"):
                if col in table:
                    table[col] = pd.to_datetime(table[col])
            setattr(book,key,table.to_dict("records"))
        books[k] = book
    checks = reconcile(Study(cfg,books),prices,members,models)
    require(checks == manifest["checks"],"Different reconciliation totals")
    stats = pd.DataFrame([summary(r,cfg) for r in books.values()])
    saved = pd.read_csv(out/"summary.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(stats,saved[stats.columns],check_dtype=False,rtol=1e-10,atol=1e-8)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--config",type=Path,default=HERE/"study.json")
    args = parser.parse_args()
    print(json.dumps(verify(args.out,args.config),indent=2))
