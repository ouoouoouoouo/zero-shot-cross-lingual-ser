"""Seed-paired analysis of all systems for one target language.

    python scripts/analyze_target.py runs --target DE

1. Per task and system: mean ± std over seeds on the target test split and,
   for zero-shot systems, on the whole target corpus (never trained on, so
   also unseen; far more utterances, e.g. EMO-DB 339 vs 38).
2. Seed-paired differences for the paper's claims (same seed = same data
   order and initialisation, so pairing removes much of the seed noise):
       B2 - B1           multilingual training helps
       P  - B2           proposed beats plain multilingual training
       P  - noSupCon     effect of the supervised contrastive loss
       P  - noSpk        effect of speaker-adversarial learning
   and, when the diagnostic system is present (runs_diag/):
       B2hier - B2       effect of the hierarchical sampler alone
       P  - B2hier       effect of the two losses given the hierarchical sampler
   Pair only runs from the same directory / GPU type (different GPU models do not
   reproduce the same trajectory for a seed).
   reported as mean ± std, number of seeds with a positive difference, and a
   paired t-test p-value (n = 5 is small; treat p as a rough guide only).
3. Source-side diagnostics (training languages only): val UAR per training
   language at the selected checkpoint, best step, final losses. These are the
   only numbers that may motivate a change; the target numbers above may not.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xlser.protocol import load_protocol  # noqa: E402

SYSTEMS = ["baseline1", "baseline2", "baseline2_hier", "proposed", "proposed_no_spk", "proposed_no_supcon",
           "upper_bound"]
SHORT = {"baseline1": "B1", "baseline2": "B2", "baseline2_hier": "B2hier", "proposed": "P",
         "proposed_no_spk": "noSpk", "proposed_no_supcon": "noSupCon", "upper_bound": "UB"}
CLAIMS = [("baseline2", "baseline1"), ("proposed", "baseline2"),
          ("proposed", "proposed_no_supcon"), ("proposed", "proposed_no_spk"),
          ("baseline2_hier", "baseline2"),      # diagnostic: effect of the hierarchical sampler alone
          ("proposed", "baseline2_hier")]       # diagnostic: effect of the two losses given that sampler


def hp_hash(hp):
    return hashlib.sha256(json.dumps({k: v for k, v in hp.items() if k != "seed"}, sort_keys=True).encode()).hexdigest()


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():6.2f} ± {xs.std(ddof=1):4.1f}" if len(xs) > 1 else f"{xs.mean():6.2f}       "


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", default="runs")
    ap.add_argument("--target", required=True)
    a = ap.parse_args()

    protocol = load_protocol("configs/protocol.yaml")
    tasks = [t for t, v in protocol["tasks"].items() if v["target"] == a.target]
    runs, hashes = {}, defaultdict(list)
    for f in sorted(Path(a.runs).glob("*/*/run.json")):
        r = json.loads(f.read_text())
        if r.get("dev") or r["task"] not in tasks or r["protocol_sha256"] != protocol["_sha256"]:
            continue
        runs[(r["task"], r["system"], r["hparams"]["seed"])] = r
        hashes[hp_hash(r["hparams"])].append(f"{r['task']}/{r['system']}/s{r['hparams']['seed']}")
    if not runs:
        sys.exit(f"no runs for target {a.target} under {a.runs}")
    if len(hashes) > 1:
        print("WARNING: runs were trained with different hyper-parameters:")
        for h, v in hashes.items():
            print(f"  {h[:12]}: {len(v)} runs, e.g. {v[:3]}")

    def metric(task, system, key, field="uar"):
        out = {}
        for (t, s, seed), r in runs.items():
            if t == task and s == system and r.get(key):
                out[seed] = r[key][field]
        return out

    for task in tasks:
        if not any(t == task for t, _, _ in runs):
            continue
        print(f"\n{'=' * 78}\n{task}\n{'=' * 78}")
        print(f"{'system':10s} {'n':>2s} | {'test UAR':>14s} | {'test F1':>14s} | {'all-target UAR':>14s}")
        for s in SYSTEMS:
            test, f1 = metric(task, s, "target_test"), metric(task, s, "target_test", "f1")
            allt = metric(task, s, "target_all_supplementary")
            if not test:
                continue
            print(f"{SHORT[s]:10s} {len(test):2d} | {fmt(list(test.values()))} | {fmt(list(f1.values()))} | "
                  f"{fmt(list(allt.values())) if allt else '      –       '}")

        print(f"\n  seed-paired differences (positive = first system better)")
        print(f"  {'comparison':18s} | {'test UAR':>24s} | {'all-target UAR':>24s}")
        for x, y in CLAIMS:
            if not (metric(task, x, "target_test") and metric(task, y, "target_test")):
                continue
            cells = []
            for key in ("target_test", "target_all_supplementary"):
                mx, my = metric(task, x, key), metric(task, y, key)
                seeds = sorted(set(mx) & set(my))
                if len(seeds) < 2:
                    cells.append(f"{'–':>24s}")
                    continue
                d = np.array([mx[s] - my[s] for s in seeds])
                p = ttest_rel([mx[s] for s in seeds], [my[s] for s in seeds]).pvalue if d.std() > 0 else float("nan")
                ptxt = "p=  –" if np.isnan(p) else f"p={p:4.2f}"
                cells.append(f"{d.mean():+6.2f} ± {d.std(ddof=1):4.1f} {int((d > 0).sum())}/{len(d)} {ptxt}")
            print(f"  {SHORT[x] + ' - ' + SHORT[y]:18s} | {cells[0]} | {cells[1]}")

        print(f"\n  source side (training languages only; UB trains on the target, so its val is target data:"
              f" shown for completeness, never a basis for a change)")
        print(f"  {'system':10s} | {'val UAR per language at best step':40s} | {'best step':>12s} | final losses")
        for s in SYSTEMS:
            rs = [r for (t, sy, _), r in sorted(runs.items()) if t == task and sy == s]
            if not rs:
                continue
            per_lang = defaultdict(list)
            for r in rs:
                best = next((h for h in r["history"] if h["step"] == r["best_step"]), r["history"][-1])
                for lang, v in best["val_uar"].items():
                    per_lang[lang].append(v)
            langs = "  ".join(f"{l} {np.mean(v):5.1f}" for l, v in sorted(per_lang.items()))
            steps = [r["best_step"] for r in rs]
            last = rs[0]["history"][-1]
            losses = "  ".join(f"{k} {np.mean([r['history'][-1][k] for r in rs]):.3f}"
                               for k in ("ce", "supcon", "spk") if k in last)
            print(f"  {SHORT[s]:10s} | {langs:40s} | {min(steps):4d}–{max(steps):<5d}  | {losses}")


if __name__ == "__main__":
    main()
