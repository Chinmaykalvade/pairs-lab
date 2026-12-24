"""One-command validation of an exported run and the current research engine."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import unittest

import pandas as pd

from .__main__ import HERE, fingerprint
from .audit import require
from .config import Settings, load
from .integrity import exhaustive, fold_check
from .verify import verify


def evaluate(out, config):
    suite = HERE.parent/"backtest-integrity"
    test = unittest.defaultTestLoader.loadTestsFromName("pairs_lab.test_lab")
    result = unittest.TextTestRunner(stream=sys.stderr,verbosity=0).run(test)
    require(result.wasSuccessful() and result.testsRun>0 and not result.skipped, "Python tests failed")
    proc = subprocess.run(["node","--test","--test-reporter=tap","test.mjs"], cwd=suite,
                          text=True,capture_output=True,timeout=120)
    require(proc.returncode==0,proc.stdout[-2500:]+proc.stderr[-1500:])
    counts = {s.split()[1]:int(s.split()[2]) for s in proc.stdout.splitlines()
              if s.startswith(("# pass ","# fail ","# skipped ","# todo "))}
    require(counts["pass"]>0 and counts["skipped"]==counts["todo"]==counts["fail"]==0,
            "Incomplete Node checks")
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    plan = manifest["plan"]
    archived = manifest["sha256"]
    code = {f.name:fingerprint(f) for f in HERE.glob("*.py")}
    changes = [k for k in sorted(set(code)|{s for s in archived if s.endswith(".py")})
               if archived.get(k)!=code.get(k)]
    checked = verify(out,config)
    prices,_ = load(config.parent/plan["prices"],config.parent/plan["membership"])
    cfg = Settings(**manifest["resolved"])
    sessions = next(iter(checked.values()))["sessions"]
    folds = pd.read_csv(out/"folds.csv").to_dict("records")
    timing = fold_check(prices,cfg,folds,sessions)
    replay = exhaustive()
    summary = pd.read_csv(out/"summary.csv").set_index("selector")
    diagnostics = pd.read_csv(out/"diagnostics.csv").set_index("selector")
    flags = {}
    for name, row in summary.iterrows():
        notes = []
        if not row.closed:
            notes.append("no_closed_trades")
        if row.net<=0:
            notes.append("nonpositive_net")
        if "double_cost_net" not in row:
            notes.append("cost_stress_untested")
        elif row.double_cost_net<=0:
            notes.append("nonpositive_double_cost")
        if diagnostics.loc[name,"rest_net"]<=0:
            notes.append("nonpositive_outside_best_three_pairs")
        flags[name] = notes
    return dict(status="checks_passed_with_source_changes" if changes else "checks_passed",
        manifest_sha256=fingerprint(out/"manifest.json"),changed_python_files=changes,
        evaluation_sources={p.name:fingerprint(p) for p in
                            (HERE/"bridge.mjs",suite/"replay.mjs",suite/"policy.mjs",
                             suite/"audit.mjs",suite/"test.mjs")},
        python_tests=result.testsRun,node_tests=counts,fixture_replay=replay,
        historical_fold_timing=timing,ledgers=checked,archived_future_shock=manifest.get("shock_cut"),
        research_flags=flags,capacity_file_supplied="capacity" in plan,
        holdout_status="unverified",historical_membership="unverified",
        scope="Synthetic exhaustive replay. Historical session audit. No live execution certification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, default=HERE/"study.json")
    parser.add_argument("--save", type=Path, help="New JSON path outside the audited output folder")
    args = parser.parse_args()
    if args.save and (args.save.exists() or args.save.resolve().is_relative_to(args.out.resolve())):
        parser.error("Choose a new evidence file outside the run being verified")
    evidence = json.dumps(evaluate(args.out,args.config),indent=2,allow_nan=False)
    if args.save:
        with args.save.open("x",encoding="utf-8") as f:
            f.write(evidence+"\n")
    print(evidence)


if __name__=="__main__":
    main()
