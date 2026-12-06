"""Per-seed check of one task: did any run collapse?

    python scripts/seed_check.py runs_grl --task DE-CN
    python scripts/seed_check.py runs_sens --task DE-CN

For every system and seed: the target test UAR and the share of its most predicted class, the
training-language val at the selected step (per language), and the state at the end of training
(val, losses, gradient norm, |h|, GRL coefficient). Only the training languages decide a collapse;
the target numbers play no part (the rule fixed before the GRL warm-up runs, CLAUDE.md):

    !  collapsed: the best training-language val (the model-selection score) is 30 or below
    L  collapsed later: the best val is above 30 but the val at the end of training is 30 or below,
       so the selected checkpoint comes from before the collapse

The collapse counts as fixed only when neither occurs.
"""
import argparse
import json
from pathlib import Path

SYSTEMS = ["baseline1", "baseline2", "baseline2_hier", "proposed_no_spk", "proposed_no_supcon", "proposed",
           "xclap", "upper_bound"]
LABELS = ["neu", "hap", "ang", "sad"]  # configs/protocol.yaml label order
COLLAPSED = 30.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    collapsed, later, n = [], [], 0
    for system in SYSTEMS:
        for f in sorted(Path(a.runs, a.task).glob(f"{system}_seed*/run.json")):
            r = json.loads(f.read_text())
            h, seed = r["history"], f.parent.name.rsplit("_seed", 1)[1]
            if not n:
                hp = r.get("hparams", {})
                print(f"{a.runs}/{a.task}: feature_layer {hp.get('feature_layer')}, "
                      f"grl_schedule {hp.get('grl_schedule', 'constant')}\n")
            best = next((x for x in h if x["step"] == r["best_step"]), h[-1])
            pred = [sum(c) for c in zip(*r["target_test"]["confusion"])]
            top = max(range(len(pred)), key=lambda i: pred[i])
            last = h[-1]
            losses = " ".join(f"{k} {last[k]:.2f}" for k in ("ce", "xclap", "supcon", "spk") if k in last)
            grl = lambda x: f"  grl {x['grl']:.2f}" if "grl" in x else ""
            flag = ("!" if r["best_val_mean_uar"] <= COLLAPSED
                    else "L" if last["val_mean_uar"] <= COLLAPSED else " ")
            n += 1
            if flag != " ":
                (collapsed if flag == "!" else later).append(f"{system} s{seed}")
            print(f"{flag} {system:19s} s{seed}  test {r['target_test']['uar']:5.1f}  most predicted "
                  f"{LABELS[top]} {100 * pred[top] / sum(pred):3.0f}%  | val {r['best_val_mean_uar']:5.1f} @ step "
                  f"{r['best_step']:4d} " + " ".join(f"{k} {v:.0f}" for k, v in best["val_uar"].items())
                  + f"{grl(best)}  | end: val {last['val_mean_uar']:5.1f}  {losses}  grad {last['grad_norm']:.2f}  "
                  f"|h| {last['h_norm']:.1f}{grl(last)}")
    if not n:
        raise SystemExit(f"no run.json under {a.runs}/{a.task}")
    print(f"\n! collapsed (best training-language val <= {COLLAPSED:.0f}): {len(collapsed)} / {n} runs"
          + (": " + ", ".join(collapsed) if collapsed else ""))
    print(f"L collapsed later (best val > {COLLAPSED:.0f}, val at the end <= {COLLAPSED:.0f}): {len(later)} / {n} runs"
          + (": " + ", ".join(later) if later else ""))


if __name__ == "__main__":
    main()
