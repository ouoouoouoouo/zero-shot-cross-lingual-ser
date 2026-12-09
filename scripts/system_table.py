"""Any systems side by side, analysis systems (e.g. xclap) included, with seed-paired differences.

    python scripts/system_table.py runs_sens+runs_grl+runs_xclap \\
        --systems baseline2 proposed proposed_no_supcon xclap --diff xclap-proposed xclap-baseline2
    ... --on all        # the whole target corpus (supplementary) instead of the target test split
    ... --on val        # the training-language val UAR that picked each checkpoint (no target data)
    ... --metric f1

Reads <dir>/<task>/<system>_seed<k>/run.json with the current protocol hash (dev runs left out).
"a+b" overlays b on a: b's (task, system) cells replace a's. stderr says, per directory, which
systems it holds, in which hyper-parameters it differs from the first directory, and its GPUs.
A difference A-B is paired by seed: the mean over the seeds both have of (A - B), and on how
many of those seeds A is higher. It is marked * when A and B ran on different GPU types: the same
seed then gives different numerics, so the pairing is not exact and the means are what to compare. The target test splits of DE / FR hold 38 / 42 utterances;
--on all scores the whole target corpus (never trained on in a zero-shot task), which is less noisy.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from latex_table import PAPER, PAPER_AVG, ROOT, TASKS, differing, r1  # noqa: E402
from latex_table import SYSTEMS as TABLE2  # noqa: E402

KEY = {"test": "target_test", "all": "target_all_supplementary", "val": "best_val_mean_uar"}


GPU = {}  # (task, system) -> GPU names recorded in its run.json files (filled by read)


def read(spec, on="test", metric="uar"):
    """{(task, system): {seed: value}} over the (possibly overlaid) directories."""
    sys.path.insert(0, str(ROOT))
    from xlser.protocol import load_protocol
    sha = load_protocol(ROOT / "configs/protocol.yaml")["_sha256"]
    cells, first_hps, dirs = {}, None, str(spec).split("+")
    for d in dirs:
        vals, hps, gpus, cell_gpus = defaultdict(dict), [], set(), defaultdict(set)
        for f in sorted(Path(d).glob("*/*/run.json")):
            r = json.loads(f.read_text())
            if r["protocol_sha256"] != sha or r.get("dev") or KEY[on] not in r:
                continue
            vals[(r["task"], r["system"])][r["hparams"]["seed"]] = r[KEY[on]] if on == "val" else r[KEY[on]][metric]
            if r.get("device_name"):
                cell_gpus[(r["task"], r["system"])].add(r["device_name"])
            hps.append({k: v for k, v in r["hparams"].items() if k != "seed"})
            gpus.add(r.get("device_name") or "GPU not recorded")
        if not vals:
            sys.exit(f"no run.json under {d} with the current protocol hash")
        if len(dirs) > 1:
            replaced = sum(c in cells for c in vals)
            diff = "" if first_hps is None else \
                f"; differs from {dirs[0]} in: {', '.join(differing(first_hps + hps)) or 'nothing'}"
            print(f"note: {d}: {', '.join(sorted({s for _, s in vals}))}"
                  + (f" (replaces {replaced} cells)" if replaced else "") + diff
                  + f"; ran on: {', '.join(sorted(gpus))}", file=sys.stderr)
        first_hps = hps if first_hps is None else first_hps
        cells.update(vals)
        for c in vals:
            GPU[c] = cell_gpus.get(c, set())
    return cells


def stats(cells, task, system):
    v = cells.get((task, system))
    if not v:
        return None
    x = np.array(list(v.values()))
    return x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0, len(x)


def paired(cells, task, a, b):
    va, vb = cells.get((task, a), {}), cells.get((task, b), {})
    seeds = sorted(set(va) & set(vb))
    if not seeds:
        return None
    d = np.array([va[s] - vb[s] for s in seeds])
    return d.mean(), int((d > 0).sum()), len(seeds)


def signed(x):
    return ("+" if x >= 0 else "-") + r1(abs(x))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", help='runs directory, or several joined by "+" (later ones replace cells)')
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--diff", nargs="*", default=[], metavar="A-B", help="seed-paired differences, e.g. xclap-proposed")
    ap.add_argument("--on", choices=["test", "all", "val"], default="test")
    ap.add_argument("--metric", choices=["uar", "f1"], default="uar")
    a = ap.parse_args(argv)
    cells = read(a.runs, a.on, a.metric)
    diffs = [tuple(d.split("-", 1)) for d in a.diff]
    for x, y in diffs:
        for s in (x, y):
            if s not in a.systems:
                sys.exit(f"--diff {x}-{y}: {s} is not among --systems")

    where = {"test": "the target test split", "all": "the whole target corpus (supplementary)",
             "val": "the training languages' val splits (best checkpoint; no target data)"}[a.on]
    name = "UAR" if a.on == "val" else a.metric.upper()
    print(f"{name} (%) on {where}: mean ± std over seeds (n seeds)")
    print("| Task | " + " | ".join(a.systems) + " |")
    print("|---" * (len(a.systems) + 1) + "|")
    for task in TASKS:
        row = [stats(cells, task, s) for s in a.systems]
        print(f"| {task.replace('-', '→')} | "
              + " | ".join(f"{r1(m)}±{r1(sd)} ({n})" if m is not None else "-" for m, sd, n in
                           (r or (None, None, None) for r in row)) + " |")
    full = [t for t in TASKS if all(stats(cells, t, s) for s in a.systems)]
    print(f"| Average ({len(full)} tasks) | "
          + " | ".join(r1(np.mean([stats(cells, t, s)[0] for t in full])) if full else "-" for s in a.systems) + " |")
    if a.on == "test":
        mi = 0 if a.metric == "uar" else 1
        print("| Paper (9 tasks) | " + " | ".join(r1(PAPER_AVG[TABLE2.index(s)][mi]) if s in TABLE2 else "-"
                                                for s in a.systems) + " |")

    if diffs:
        print(f"\nSeed-paired differences A - B ({name}, %): mean over seeds (seeds where A is higher)")
        print("| Task | " + " | ".join(f"{x} - {y}" for x, y in diffs) + " |")
        print("|---" * (len(diffs) + 1) + "|")
        per, starred = {d: [] for d in diffs}, False
        for task in TASKS:
            out = []
            for x, y in diffs:
                p = paired(cells, task, x, y)
                if p is None:
                    out.append("-")
                    continue
                per[(x, y)].append(p[0])
                gx, gy = GPU.get((task, x), set()), GPU.get((task, y), set())
                star = "*" if gx and gy and gx != gy else ""   # unrecorded GPU names count as unknown
                starred |= bool(star)
                out.append(f"{signed(p[0])} ({p[1]}/{p[2]}){star}")
            print(f"| {task.replace('-', '→')} | " + " | ".join(out) + " |")
        print("| Average (tasks higher) | " + " | ".join(
            f"{signed(np.mean(v))} ({sum(x > 0 for x in v)}/{len(v)})" if v else "-" for v in per.values()) + " |")
        if a.on == "test":
            mi = 0 if a.metric == "uar" else 1
            paper = []
            for x, y in diffs:
                if x in TABLE2 and y in TABLE2:
                    paper.append(signed(np.mean([PAPER[t][TABLE2.index(x)][mi] - PAPER[t][TABLE2.index(y)][mi]
                                                 for t in TASKS])))
                else:
                    paper.append("-")
            print("| Paper | " + " | ".join(paper) + " |")
        if starred:
            print("* the two systems ran on different GPU types: the same seed gives different numerics there, so the "
                  "pairing is not exact; compare the means above")


if __name__ == "__main__":
    main()
