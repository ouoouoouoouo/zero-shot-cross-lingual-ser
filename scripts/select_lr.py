"""Post-hoc lr analysis, step 2: choose the learning rate of Baseline 2 and of CE + SupCon from the
training languages only, per target language, and apply the verdict.

    python scripts/select_lr.py      # lr 3e-4 = runs_sens / runs_tau0.5; 1e-4 / 1e-3 = runs_lr1e-4 / runs_lr1e-3

Rule (fixed 2026-12-11, before any lr run; see CLAUDE.md): baseline2 and proposed_no_spk (CE + SupCon,
the hierarchical sampler, no speaker adversary; SupCon tau per target DE 0.5 / FR 0.07 / CN 0.5) at
lr 1e-4, 3e-4 and 1e-3, every other setting as in runs_sens, 9 tasks x seeds 0-4 on the 4090s. For each
system and each target language T the chosen lr is the one with the highest mean training-language val
UAR (best_val_mean_uar) over the 15 runs of the three X->T tasks, whose training and val splits never
contain T; ties -> 3e-4, then the smaller lr. Verdict: with each system at its chosen lr, the mean over
the nine tasks of proposed_no_spk minus baseline2 must be >= 0 for the target test UAR and for the whole
target corpus; then lr counts as a cause and scripts/jobs.py lr-proposed runs the full proposed method
at proposed_no_spk's chosen lr and tau. Otherwise lr is ruled out. Steps stay 3000: when more than half
of a system's runs at its chosen lr have best_step >= 2700, the step budget is flagged as the next item.
The target numbers are printed for every lr but play no part in the choice.

Writes runs_lr_selection.json, which scripts/jobs.py `lr-proposed` reads.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jobs import LR_TAU, LRS, SEEDS, tau_dir  # noqa: E402
from latex_table import ROOT, TASKS, differing  # noqa: E402
from select_tau import TARGETS, read  # noqa: E402

CURRENT = "3e-4"                                  # configs/train.yaml
ALL_LRS = sorted(LRS + [CURRENT], key=float)
SYSTEMS = {"baseline2": "B2", "proposed_no_spk": "w/o SpkAdv"}
LATE = 2700                                       # best_step >= LATE: the last 10% of the 3000 steps


def target(task):
    return task.split("-")[1]


def source_dir(system, lr, task):
    """Directory of the (system, lr) runs of a task: the lr-sweep runs, or the existing lr 3e-4 runs."""
    if lr != CURRENT:
        return f"runs_lr{lr}"
    return "runs_sens" if system == "baseline2" else tau_dir(LR_TAU[target(task)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="directory that holds runs_sens, runs_tau0.5 and runs_lr*")
    ap.add_argument("--out", default="runs_lr_selection.json")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from xlser.protocol import load_protocol
    sha = load_protocol(ROOT / "configs/protocol.yaml")["_sha256"]

    cache = {}

    def runs(system, lr, task):
        d = source_dir(system, lr, task)
        if (d, system) not in cache:
            cache[d, system] = read(Path(a.root) / d, system, sha)
        return cache[d, system].get(task, {})

    R, complete, gpus = {}, True, defaultdict(set)
    for s in SYSTEMS:
        for lr in ALL_LRS:
            R[s, lr] = {t: runs(s, lr, t) for t in TASKS}
            missing = [f"{t} s{seed}" for t in TASKS for seed in SEEDS if seed not in R[s, lr][t]]
            n = sum(len(v) for v in R[s, lr].values())
            print(f"{s} lr {lr}: {' + '.join(sorted({source_dir(s, lr, t) for t in TASKS}))} ({n} runs)"
                  + (f"; missing {len(missing)}: {', '.join(missing[:6])}" + (" ..." if len(missing) > 6 else "")
                     if missing else ""))
            complete &= not missing
            for t, by_seed in R[s, lr].items():
                d = source_dir(s, lr, t)
                for r in by_seed.values():
                    gpus[d].add(r.get("device_name", "?"))
                    if abs(r["hparams"]["lr"] - float(lr)) > 1e-12:
                        sys.exit(f"{d}/{t}: a {s} run has lr {r['hparams']['lr']}, not {lr}")
                    if s == "proposed_no_spk" and abs(r["hparams"]["temperature"] - LR_TAU[target(t)]) > 1e-12:
                        sys.exit(f"{d}/{t}: a proposed_no_spk run has temperature {r['hparams']['temperature']}, "
                                 f"not {LR_TAU[target(t)]:g}")
    for s in SYSTEMS:
        for T in TARGETS:
            hps = [{k: v for k, v in r["hparams"].items() if k not in ("seed", "lr")}
                   for lr in ALL_LRS for t in TASKS if target(t) == T for r in R[s, lr][t].values()]
            if hps and differing(hps):
                sys.exit(f"{s}, target {T}: the runs differ in more than lr: {', '.join(differing(hps))}")
    print("GPU: " + "; ".join(f"{d} {', '.join(sorted(g))}" for d, g in sorted(gpus.items())))
    print("tau of proposed_no_spk per target: " + ", ".join(f"{T} {LR_TAU[T]:g}" for T in TARGETS))

    val = lambda r: r["best_val_mean_uar"]                       # noqa: E731
    test = lambda r: r["target_test"]["uar"]                     # noqa: E731
    whole = lambda r: r["target_all_supplementary"]["uar"]       # noqa: E731

    chosen, val_mean = {s: {} for s in SYSTEMS}, {s: {} for s in SYSTEMS}
    print("\nTraining-language val UAR (best_val_mean_uar), mean over the 15 runs of each target's three "
          "tasks: THE SELECTION SCORE")
    print("| System | Target | " + " | ".join(f"lr {lr}" for lr in ALL_LRS) + " | chosen |")
    print("|---" * (len(ALL_LRS) + 3) + "|")
    for s, name in SYSTEMS.items():
        for T in TARGETS:
            v = {lr: [val(r) for t in TASKS if target(t) == T for r in R[s, lr][t].values()] for lr in ALL_LRS}
            m = {lr: float(np.mean(x)) if x else float("nan") for lr, x in v.items()}
            val_mean[s][T] = m
            best = None if any(np.isnan(x) for x in m.values()) else \
                max(ALL_LRS, key=lambda lr: (round(m[lr], 6), lr == CURRENT, -float(lr)))   # ties -> 3e-4, smaller
            chosen[s][T] = best
            print(f"| {name} | {T} | " + " | ".join("-" if np.isnan(m[lr]) else f"{m[lr]:.2f}" for lr in ALL_LRS)
                  + f" | {best or '-'} |")

    cols = [(s, lr) for s in SYSTEMS for lr in ALL_LRS]

    def per_task(title, value):
        print(f"\n{title} (reported only): mean over seeds")
        print("| Task | " + " | ".join(f"{SYSTEMS[s]} {lr}" for s, lr in cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for t in TASKS:
            print(f"| {t.replace('-', '→')} | " + " | ".join(
                f"{np.mean([value(r) for r in R[c][t].values()]):.1f}" if R[c][t] else "-" for c in cols) + " |")
        avg = {c: float(np.mean([np.mean([value(r) for r in R[c][t].values()]) for t in TASKS]))
               if all(R[c][t] for t in TASKS) else float("nan") for c in cols}
        print("| Average | " + " | ".join("-" if np.isnan(avg[c]) else f"{avg[c]:.2f}" for c in cols) + " |")
        print("w/o SpkAdv - B2 at the same lr: " + ", ".join(
            f"lr {lr} {avg['proposed_no_spk', lr] - avg['baseline2', lr]:+.2f}" for lr in ALL_LRS))

    per_task("Target test UAR", test)
    per_task("Whole target corpus UAR", whole)

    if not complete or any(chosen[s][T] is None for s in SYSTEMS for T in TARGETS):
        sys.exit("\nincomplete: finish the lr-sweep jobs before selecting (no file written)")

    print("\nVERDICT: each system at its chosen lr (per target)")
    print("| Task | B2 lr | B2 test | w/o SpkAdv lr | w/o SpkAdv test | diff | B2 all | w/o SpkAdv all | diff |")
    print("|---" * 10 + "|")
    d_test, d_all = [], []
    for t in TASKS:
        lb, lp = chosen["baseline2"][target(t)], chosen["proposed_no_spk"][target(t)]
        b = R["baseline2", lb][t].values()
        p = R["proposed_no_spk", lp][t].values()
        bt, pt = np.mean([test(r) for r in b]), np.mean([test(r) for r in p])
        ba, pa = np.mean([whole(r) for r in b]), np.mean([whole(r) for r in p])
        d_test.append(pt - bt)
        d_all.append(pa - ba)
        print(f"| {t.replace('-', '→')} | {lb} | {bt:.1f} | {lp} | {pt:.1f} | {pt - bt:+.1f} | {ba:.1f} | {pa:.1f} "
              f"| {pa - ba:+.1f} |")
    dt, da = float(np.mean(d_test)), float(np.mean(d_all))
    cause = bool(dt >= 0 and da >= 0)
    print(f"| Average | | | | | {dt:+.2f} | | | {da:+.2f} |")
    print(f"\nw/o SpkAdv - B2, each at its chosen lr: test {dt:+.2f}, whole target corpus {da:+.2f} -> "
          + ("lr counts as a cause: run scripts/jobs.py lr-proposed" if cause else "lr is ruled out"))

    late, flag = {}, False
    print(f"\nSteps (training languages only): share of runs at the chosen lr whose best_step >= {LATE}")
    for s, name in SYSTEMS.items():
        steps = [r["best_step"] for t in TASKS for r in R[s, chosen[s][target(t)]][t].values()]
        late[s] = float(np.mean([x >= LATE for x in steps]))
        flag |= late[s] > 0.5
        print(f"  {name}: {sum(x >= LATE for x in steps)} / {len(steps)} (median best_step {np.median(steps):.0f})")
    print("  -> more than half for a system: the 3000-step budget is the next item" if flag
          else "  -> not more than half for either system: steps are not flagged")

    out = {"rule": __doc__.split("Rule")[1].split("Writes")[0].strip(), "tau": LR_TAU, "lr": chosen,
           "val_mean": val_mean, "diff": {"test": dt, "all": da}, "cause": cause,
           "late_best_step_share": late, "steps_flag": flag}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
