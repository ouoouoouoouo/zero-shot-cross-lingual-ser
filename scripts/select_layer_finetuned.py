"""Sensitivity analysis, step 1b: choose feature_layer per backbone from FINE-TUNED dev runs.

    python scripts/select_layer_finetuned.py            # reads runs_dev_layer/

Rule (fixed 2026-12-01, before any FR- or CN-target result was seen; see scripts/jobs.py):
for backbone X and candidate layer L, the upper_bound dev runs X-UR (URDU) and X-EN (MELD)
with every other hyper-parameter frozen; checkpoint chosen on the corpus' val split;
score(L) = 1/2 (URDU test UAR + MELD test UAR), each averaged over the seeds; the highest
score wins, ties -> lower layer. UR and EN are never Table 2 targets.

Writes runs_dev_layer/selection_finetuned.json, which scripts/jobs.py `sensitivity` reads.
The frozen main configuration (configs/train.yaml) is NOT changed by this script.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jobs import BACKBONES, DEV_SEEDS, LAYERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", default="runs_dev_layer", type=Path)
    a = ap.parse_args()

    res = defaultdict(list)                    # (backbone, corpus, layer) -> [(val, test)]
    for f in sorted(a.runs.glob("*/*/run.json")):
        r = json.loads(f.read_text())
        if not r.get("dev") or not r.get("tag", "").startswith("L"):
            continue
        bb, corpus = r["task"].split("-")
        res[(bb, corpus, int(r["tag"][1:]))].append((r["best_val_mean_uar"], r["target_test"]["uar"]))

    frozen = yaml.safe_load(open("configs/train.yaml"))["feature_layer"]
    out, complete = {"rule": __doc__.split("Rule")[1].split("Writes")[0].strip(), "backbones": {}}, True
    for bb in BACKBONES:
        print(f"\n[{bb}] frozen feature_layer {frozen[bb]}")
        print(f"  {'layer':>5s} | {'UR val':>6s} {'UR test':>7s} | {'EN val':>6s} {'EN test':>7s} | {'score':>6s}  seeds")
        scores = {}
        for L in LAYERS:
            ur, en = res.get((bb, "UR", L), []), res.get((bb, "EN", L), [])
            n = (len(ur), len(en))
            if min(n) < len(DEV_SEEDS):
                complete = False
                print(f"  {L:5d} | incomplete: UR {n[0]} / EN {n[1]} of {len(DEV_SEEDS)} seeds")
                continue
            m = lambda xs, i: float(np.mean([x[i] for x in xs]))
            scores[L] = 0.5 * (m(ur, 1) + m(en, 1))
            print(f"  {L:5d} | {m(ur, 0):6.1f} {m(ur, 1):7.1f} | {m(en, 0):6.1f} {m(en, 1):7.1f} | {scores[L]:6.2f}  {n}")
        if scores:
            best = max(scores, key=lambda L: (round(scores[L], 6), -L))   # ties -> lower layer
            mark = "unchanged" if best == frozen[bb] else f"CHANGED from {frozen[bb]}"
            print(f"  -> best layer {best} ({mark})")
            out["backbones"][bb] = {"scores": scores, "best": best, "frozen": frozen[bb]}

    if not complete or set(out["backbones"]) != set(BACKBONES):
        sys.exit("\nincomplete: finish the layer-dev jobs before selecting (no file written)")
    out["feature_layer"] = {bb: v["best"] for bb, v in out["backbones"].items()}
    path = a.runs / "selection_finetuned.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nfine-tuned selection {out['feature_layer']}  (frozen main config: {frozen})\nwrote {path}")


if __name__ == "__main__":
    main()
