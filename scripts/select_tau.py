"""Post-hoc tau analysis, step 1b: choose the SupCon temperature from the training languages only.

    python scripts/select_tau.py          # tau 0.07 = runs_sens, 0.1 / 0.2 / 0.5 = runs_tau0.1 / 0.2 / 0.5

Rule (fixed 2026-12-09, before any tau run; see CLAUDE.md): proposed_no_spk (CE + SupCon, the
hierarchical sampler, no speaker adversary) at tau 0.07 / 0.1 / 0.2 / 0.5, every other setting as in
runs_sens, 9 tasks x seeds 0-4 on the 4090s. The chosen tau is the one with the highest mean
training-language val UAR (best_val_mean_uar, the score that already picks each run's checkpoint)
over all 45 runs; ties -> the smaller tau. The target numbers are printed for every tau, next to
Baseline 2 of runs_sens, but play no part in the choice.

Writes runs_tau_selection.json, which scripts/jobs.py `tau-proposed` reads.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jobs import SEEDS  # noqa: E402
from latex_table import ROOT, TASKS, differing  # noqa: E402

DEFAULT = ["0.07=runs_sens", "0.1=runs_tau0.1", "0.2=runs_tau0.2", "0.5=runs_tau0.5"]
SYSTEM = "proposed_no_spk"


def read(d, system, sha):
    """{task: {seed: run.json}} of one system in one directory (current protocol hash)."""
    out = defaultdict(dict)
    for f in sorted(Path(d).glob(f"*/{system}_seed*/run.json")):
        r = json.loads(f.read_text())
        if r["protocol_sha256"] == sha and not r.get("dev"):
            out[r["task"]][r["hparams"]["seed"]] = r
    return out


TARGETS = ["DE", "FR", "CN"]


def per_target_tau(specs=DEFAULT, sha=None):
    """The tau rule applied to each target language on its own (CLAUDE.md, 2026-12-11): for target T
    only the three X->T tasks count, whose training and val splits never contain T. Highest mean
    training-language val over their 15 runs; ties -> the smaller tau. The registered choice above pools
    all nine tasks, so a target's data reaches it through the other tasks' training-language val.
    Returns ({target: tau}, {target: {tau: mean val}}); stops when a run is missing."""
    if sha is None:
        sys.path.insert(0, str(ROOT))
        from xlser.protocol import load_protocol
        sha = load_protocol(ROOT / "configs/protocol.yaml")["_sha256"]
    runs = {}
    for spec in specs:
        tau, d = spec.split("=", 1)
        runs[float(tau)] = read(d, SYSTEM, sha)
        for r in (r for v in runs[float(tau)].values() for r in v.values()):
            if abs(r["hparams"]["temperature"] - float(tau)) > 1e-12:
                sys.exit(f"{d}: a run has temperature {r['hparams']['temperature']}, not {float(tau):g}")
    chosen, means = {}, {}
    for target in TARGETS:
        tasks = [t for t in TASKS if t.split("-")[1] == target]
        means[target] = {}
        for tau in sorted(runs):
            v = [runs[tau].get(t, {}).get(s) for t in tasks for s in SEEDS]
            if any(r is None for r in v):
                sys.exit(f"tau {tau:g}: {SYSTEM} runs missing for the {target}-target tasks")
            means[target][tau] = float(np.mean([r["best_val_mean_uar"] for r in v]))
        chosen[target] = max(means[target], key=lambda t: (round(means[target][t], 6), -t))
    return chosen, means


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", default=DEFAULT, metavar="TAU=DIR")
    ap.add_argument("--baseline", default="runs_sens", help="directory with Baseline 2 (reference only)")
    ap.add_argument("--out", default="runs_tau_selection.json")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from xlser.protocol import load_protocol
    sha = load_protocol(ROOT / "configs/protocol.yaml")["_sha256"]

    runs, complete = {}, True
    for spec in a.dirs:
        tau, d = spec.split("=", 1)
        tau = float(tau)
        runs[tau] = read(d, SYSTEM, sha)
        n = sum(len(v) for v in runs[tau].values())
        missing = [f"{t} s{s}" for t in TASKS for s in SEEDS if s not in runs[tau].get(t, {})]
        print(f"tau {tau:g}: {d} ({n} runs of {SYSTEM})" + (f"; missing {len(missing)}: {', '.join(missing[:6])}"
                                                            + (" ..." if len(missing) > 6 else "") if missing else ""))
        complete &= not missing
        for r in (r for v in runs[tau].values() for r in v.values()):
            if abs(r["hparams"]["temperature"] - tau) > 1e-12:
                sys.exit(f"{d}: a run has temperature {r['hparams']['temperature']}, not {tau:g}")
    hps = [{k: v for k, v in r["hparams"].items() if k not in ("seed", "temperature")}
           for v in runs.values() for t in v.values() for r in t.values()]
    if hps and differing(hps):
        sys.exit(f"the tau directories differ in more than the temperature: {', '.join(differing(hps))}")
    taus = sorted(runs)
    b2 = read(a.baseline, "baseline2", sha) if Path(a.baseline).exists() else {}

    def table(title, value, ref=None):
        print(f"\n{title}: mean over seeds")
        print("| Task | " + " | ".join(f"tau {t:g}" for t in taus) + (" | B2 |" if ref else " |"))
        print("|---" * (len(taus) + 1 + bool(ref)) + "|")
        means = {t: [] for t in taus}
        for task in TASKS:
            row = []
            for t in taus:
                v = [value(r) for r in runs[t].get(task, {}).values()]
                means[t].append(np.mean(v) if v else np.nan)
                row.append(f"{np.mean(v):.1f}" if v else "-")
            if ref:
                v = [value(r) for r in ref.get(task, {}).values()]
                row.append(f"{np.mean(v):.1f}" if v else "-")
            print(f"| {task.replace('-', '→')} | " + " | ".join(row) + " |")
        avg = {t: float(np.mean(means[t])) for t in taus}
        ref_avg = float(np.mean([np.mean([value(r) for r in ref[t].values()]) for t in TASKS])) \
            if ref and all(ref.get(t) for t in TASKS) else None
        print("| Average | " + " | ".join(f"{avg[t]:.2f}" for t in taus)
              + (f" | {ref_avg:.2f} |" if ref_avg is not None else (" | - |" if ref else " |")))
        if ref_avg is not None:
            print("| minus B2 | " + " | ".join(f"{avg[t] - ref_avg:+.2f}" for t in taus) + " | |")
        return avg

    val = table("Training-language val UAR (best_val_mean_uar): THE SELECTION SCORE", lambda r: r["best_val_mean_uar"])
    table("Target test UAR (reported only)", lambda r: r["target_test"]["uar"], b2)
    table("Whole target corpus UAR (reported only)", lambda r: r["target_all_supplementary"]["uar"], b2)

    if not complete:
        sys.exit("\nincomplete: finish the tau-sweep jobs before selecting (no file written)")
    best = max(taus, key=lambda t: (round(val[t], 6), -t))          # ties -> smaller tau
    out = {"rule": __doc__.split("Rule")[1].split("Writes")[0].strip(), "system": SYSTEM,
           "val_mean": {f"{t:g}": val[t] for t in taus}, "tau": best}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\nselected tau {best:g} (highest training-language val"
          + ("; the current 0.07: nothing changes)" if best == 0.07 else ")") + f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
