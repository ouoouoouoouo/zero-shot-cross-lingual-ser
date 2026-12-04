"""Main results next to a re-run (e.g. the sensitivity analysis), cell by cell.

    python scripts/compare_runs.py runs runs_sens            # UAR
    python scripts/compare_runs.py runs runs_sens --metric f1
    python scripts/compare_runs.py runs_sens runs_sens+runs_grl   # GRL warm-up (re-ran P and w/o SupCLR only)

For every task and system: the re-run's mean ± std over seeds and, in brackets, its change from
the main run (re-run minus main); then the averages over the nine tasks and "Proposed - Baseline 2"
for the main run, the re-run and the paper. Runs are read as in latex_table.py (same protocol
hash, Table 2 systems, a warning when a directory mixes hyper-parameters). "a+b" overlays b on a:
b's cells replace a's, so a re-run of some systems is compared with the other systems of a.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from latex_table import PAPER, PAPER_AVG, SYSTEMS, TASKS, from_runs, r1  # noqa: E402

SHORT = ["B1", "B2", "P", "w/o SpkAdv", "w/o SupCLR", "UB"]


def feature_layers(runs_dir):
    for f in sorted(Path(runs_dir).glob("*/*/run.json")):
        return json.loads(f.read_text())["hparams"].get("feature_layer")


def describe(spec):
    """One line per directory of a (possibly overlaid) spec: its feature layers."""
    return "\n".join(f"{d}: feature_layer {feature_layers(d)}" for d in str(spec).split("+"))


def signed(x):
    return ("+" if x >= 0 else "-") + r1(abs(x))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main", help="runs directory of the main results, e.g. runs")
    ap.add_argument("other", help="runs directory to compare, e.g. runs_sens")
    ap.add_argument("--metric", choices=["uar", "f1"], default="uar")
    a = ap.parse_args(argv)
    A, B = from_runs(a.main), from_runs(a.other)
    m, mi = a.metric, 0 if a.metric == "uar" else 1
    get = lambda S, t, s: S.get(t, {}).get(s, {}).get(m)

    print(describe(a.main))
    print(describe(a.other))
    print(f"\n{m.upper()} (%) of {a.other}: mean ± std over seeds (change vs {a.main})")
    print("| Task | " + " | ".join(SHORT) + " | seeds |")
    print("|---" * (len(SHORT) + 2) + "|")
    for task in TASKS:
        cells, ns = [], set()
        for s in SYSTEMS:
            x, y = get(A, task, s), get(B, task, s)
            if y is None:
                cells.append("-")
                continue
            ns.add(y[2])
            cells.append(f"{r1(y[0])}±{r1(y[1])}" + (f" ({signed(y[0] - x[0])})" if x else ""))
        print(f"| {task.replace('-', '→')} | " + " | ".join(cells) + f" | {','.join(map(str, sorted(ns))) or '-'} |")

    print(f"\nAverage over the tasks present in both directories ({m.upper()}, %)")
    print("| | " + " | ".join(SHORT) + " |")
    print("|---" * (len(SHORT) + 1) + "|")
    avg = {}
    for name, S in ((a.main, A), (a.other, B)):
        vals = []
        for s in SYSTEMS:
            both = [t for t in TASKS if get(A, t, s) and get(B, t, s)]
            vals.append(np.mean([get(S, t, s)[0] for t in both]) if both else None)
        avg[name] = vals
        print(f"| {name} | " + " | ".join(r1(v) if v is not None else "-" for v in vals) + " |")
    print("| change | " + " | ".join(signed(y - x) if x is not None and y is not None else "-"
                                     for x, y in zip(avg[a.main], avg[a.other])) + " |")
    print("| paper | " + " | ".join(r1(p[mi]) for p in PAPER_AVG) + " |")

    print(f"\nProposed - Baseline 2 ({m.upper()}, %): the paper's main claim")
    print(f"| Task | {a.main} | {a.other} | paper |")
    print("|---|---|---|---|")
    for task in TASKS:
        diff = lambda S: (f"{signed(get(S, task, 'proposed')[0] - get(S, task, 'baseline2')[0])}"
                          if get(S, task, "proposed") and get(S, task, "baseline2") else "-")
        print(f"| {task.replace('-', '→')} | {diff(A)} | {diff(B)} | {signed(PAPER[task][2][mi] - PAPER[task][1][mi])} |")


if __name__ == "__main__":
    main()
