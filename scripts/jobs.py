"""Print training commands, one per line, for scripts/launch.py.

    python scripts/jobs.py target FR target CN sampler-diag DE layer-dev \\
        | python scripts/launch.py --gpus 0 1 2 3 --logdir logs/batch_1201
    python scripts/jobs.py sensitivity --missing | python scripts/launch.py ...   # only runs without run.json

Kinds (jobs are printed in the order given; within a kind, seeds are the outer loop):
  target T        Table 2: the three tasks with target T x 6 systems x seeds 0-4      -> runs/
  sampler-diag T  diagnostic: baseline2 and baseline2_hier (Baseline 2 with the
                  hierarchical sampler) on the tasks with target T, seeds 0-4;
                  both on the same GPU type so the seed pairing is clean          -> runs_diag/
  layer-dev       sensitivity analysis, step 1 (dev data only): every backbone x
                  candidate layer as upper_bound on URDU (X-UR) and MELD (X-EN),
                  seeds 0-1                                                        -> runs_dev_layer/
  sensitivity     sensitivity analysis, step 2: every Table 2 task whose source
                  backbone's layer changed under the fine-tuned selection
                  (runs_dev_layer/selection_finetuned.json), 6 systems x seeds 0-4  -> runs_sens/
  grl-warmup      post-hoc: the two systems with the speaker adversary (proposed,
                  proposed_no_supcon), the sensitivity layers, and the gradient
                  reversal rising from 0 (grl_schedule=dann), 9 tasks x seeds 0-4   -> runs_grl/
  xclap           method comparison: the thesis repository's cross-lingual contrastive
                  method (analysis system xclap) with the sensitivity layers and the
                  proposed method's batches, 9 tasks x seeds 0-4                    -> runs_xclap/
  tau-sweep       post-hoc tau analysis, step 1: proposed_no_spk (CE + SupCon only) at the
                  SupCon temperatures TAUS, the sensitivity layers, 9 tasks x seeds 0-4
                  (tau 0.07 is runs_sens)                                           -> runs_tau<tau>/
  tau-proposed    step 2: proposed with the gradient-reversal warm-up at the tau chosen by
                  scripts/select_tau.py (runs_tau_selection.json); nothing if 0.07  -> runs_tau_proposed/
  lr-sweep        post-hoc lr analysis, step 1: baseline2 and proposed_no_spk at the lrs LRS,
                  proposed_no_spk at its target's tau (LR_TAU, recomputed from the tau runs and
                  checked), the sensitivity layers, 9 tasks x seeds 0-4
                  (lr 3e-4 is runs_sens / runs_tau0.5)                                -> runs_lr<lr>/
  lr-proposed     step 3: proposed with the gradient-reversal warm-up at the lr and tau chosen
                  per target (scripts/select_lr.py, runs_lr_selection.json); nothing
                  unless lr counts as a cause                                         -> runs_lr_proposed/

Fine-tuned layer selection (fixed 2026-12-01, before any FR- or CN-target result was seen):
  candidates LAYERS below; for backbone X and layer L, upper_bound on X-UR and X-EN with
  every other hyper-parameter frozen (lr 3e-4, ...); checkpoint chosen on that corpus' val
  split as always; score(L) = 1/2 (UR test UAR + MELD test UAR), each averaged over the two
  seeds (UR and EN are never Table 2 targets, so their test splits are dev data); pick the
  highest score, ties -> lower layer (scripts/select_layer_finetuned.py).
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

import yaml

SYSTEMS = ["baseline1", "baseline2", "proposed", "proposed_no_spk", "proposed_no_supcon", "upper_bound"]
SEEDS = [0, 1, 2, 3, 4]
TAUS = [0.1, 0.2, 0.5]          # SupCon temperatures of the tau analysis; 0.07 (train.yaml) is runs_sens
LRS = ["1e-4", "1e-3"]          # learning rates of the lr analysis; 3e-4 (train.yaml) is runs_sens / runs_tau0.5
LR_TAU = {"DE": 0.5, "FR": 0.07, "CN": 0.5}   # proposed_no_spk's tau per target (registered 2026-12-11)
LAYERS = [1, 2, 3, 4, 5, 6, 8, 10, 12]
DEV_SEEDS = [0, 1]
BACKBONES = ["EN", "CN", "DE", "FR"]


def cmd(task, system, seed, out, project, extra="", tag="", wandb=True):
    s = f"python -m xlser.train --task {task} --system {system} --out {out} --set seed={seed}{extra}"
    if tag:
        s += f" --tag {tag}"
    if wandb:
        s += f" --wandb --wandb-project {project}"
    return s


def run_json(job):
    """run.json path that a job command writes (same naming as xlser/train.py)."""
    t = shlex.split(job)
    get = lambda flag: t[t.index(flag) + 1]
    seed = next(x.split("=", 1)[1] for x in t if x.startswith("seed="))
    tag = f"_{get('--tag')}" if "--tag" in t else ""
    return Path(get("--out")) / get("--task") / f"{get('--system')}_seed{seed}{tag}" / "run.json"


def tasks_with_target(protocol, target):
    t = [k for k, v in protocol["tasks"].items() if v["target"] == target]
    if not t:
        sys.exit(f"no Table 2 task with target {target}")
    return t


def target_jobs(protocol, target, wandb):
    return [cmd(t, s, seed, "runs", "zero-shot-xling-ser", wandb=wandb)
            for seed in SEEDS for t in tasks_with_target(protocol, target) for s in SYSTEMS]


def sampler_diag_jobs(protocol, target, wandb):
    return [cmd(t, s, seed, "runs_diag", "zero-shot-xling-ser-diag", wandb=wandb)
            for seed in SEEDS for t in tasks_with_target(protocol, target) for s in ("baseline2", "baseline2_hier")]


def layer_dev_jobs(protocol, wandb):
    jobs = []
    for seed in DEV_SEEDS:
        for bb in BACKBONES:
            for layer in LAYERS:
                for corpus in ("UR", "EN"):
                    task = f"{bb}-{corpus}"
                    assert task in protocol["dev_tasks"], task
                    jobs.append(cmd(task, "upper_bound", seed, "runs_dev_layer", "zero-shot-xling-ser-dev",
                                    extra=f" feature_layer={layer}", tag=f"L{layer}", wandb=wandb))
    return jobs


def selected_layers(selection="runs_dev_layer/selection_finetuned.json"):
    path = Path(selection)
    if not path.exists():
        sys.exit(f"{path} missing: run scripts/select_layer_finetuned.py first")
    return json.loads(path.read_text())["feature_layer"]


def layer_mapping(layers):
    """The whole mapping as one --set value, so every run records the same hyper-parameters."""
    return "{" + ", ".join(f"{bb}: {layers[bb]}" for bb in BACKBONES) + "}"


def sensitivity_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json"):
    new = selected_layers(selection)
    frozen = yaml.safe_load(open("configs/train.yaml"))["feature_layer"]
    changed = {bb for bb in BACKBONES if new[bb] != frozen[bb]}
    print(f"# layers frozen {frozen} -> fine-tuned selection {new}; changed: {sorted(changed) or 'none'}",
          file=sys.stderr)
    # pass the whole selected mapping, so every sensitivity run records the same hyper-parameters
    # (each task still uses only its own source backbone's layer)
    return [cmd(t, s, seed, "runs_sens", "zero-shot-xling-ser-sens", extra=f" 'feature_layer={layer_mapping(new)}'",
                wandb=wandb)
            for seed in SEEDS for t, v in protocol["tasks"].items() if v["source"] in changed for s in SYSTEMS]


def grl_warmup_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json"):
    extra = f" 'feature_layer={layer_mapping(selected_layers(selection))}' grl_schedule=dann"
    return [cmd(t, s, seed, "runs_grl", "zero-shot-xling-ser-grl", extra=extra, wandb=wandb)
            for seed in SEEDS for t in protocol["tasks"] for s in ("proposed", "proposed_no_supcon")]


def xclap_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json"):
    """Same layers (and so the same hyper-parameters) as runs_sens / runs_grl: only the system differs."""
    extra = f" 'feature_layer={layer_mapping(selected_layers(selection))}'"
    return [cmd(t, "xclap", seed, "runs_xclap", "zero-shot-xling-ser-xclap", extra=extra, wandb=wandb)
            for seed in SEEDS for t in protocol["tasks"]]


def tau_sweep_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json"):
    """Only the temperature differs from the runs_sens proposed_no_spk runs (seeds outer, so a
    partial batch covers every tau)."""
    layers = layer_mapping(selected_layers(selection))
    return [cmd(t, "proposed_no_spk", seed, f"runs_tau{tau:g}", "zero-shot-xling-ser-tau",
                extra=f" 'feature_layer={layers}' temperature={tau:g}", wandb=wandb)
            for seed in SEEDS for tau in TAUS for t in protocol["tasks"]]


def tau_proposed_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json",
                      tau_selection="runs_tau_selection.json"):
    if not Path(tau_selection).exists():
        sys.exit(f"{tau_selection} missing: run scripts/select_tau.py first")
    tau = json.loads(Path(tau_selection).read_text())["tau"]
    if tau == 0.07:
        print("# the selected tau is 0.07 (configs/train.yaml): runs_grl already has it, nothing to run",
              file=sys.stderr)
        return []
    extra = f" 'feature_layer={layer_mapping(selected_layers(selection))}' temperature={tau:g} grl_schedule=dann"
    return [cmd(t, "proposed", seed, "runs_tau_proposed", "zero-shot-xling-ser-tau", extra=extra, wandb=wandb)
            for seed in SEEDS for t in protocol["tasks"]]


def tau_dir(tau):
    """Where the proposed_no_spk runs at lr 3e-4 and this SupCon temperature are."""
    return "runs_sens" if tau == 0.07 else f"runs_tau{tau:g}"


def lr_tau(tau_specs=None):
    """proposed_no_spk's temperature per target for the lr analysis: recomputed from the tau-sweep runs
    with the per-target rule (select_tau.per_target_tau) and checked against the registered LR_TAU."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from select_tau import DEFAULT, per_target_tau
    got, means = per_target_tau(tau_specs or DEFAULT)
    for target, m in means.items():
        print(f"# tau for target {target}: training-language val " + ", ".join(f"{t:g} {v:.2f}" for t, v in m.items())
              + f" -> {got[target]:g}", file=sys.stderr)
    if got != LR_TAU:
        sys.exit(f"the tau runs give {got} per target, not the registered {LR_TAU}: nothing printed, check CLAUDE.md")
    return got


def lr_sweep_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json", tau_specs=None):
    """Only lr (and, for proposed_no_spk, its target's tau) differs from runs_sens; seeds outer."""
    layers = layer_mapping(selected_layers(selection))
    tau = lr_tau(tau_specs)
    jobs = []
    for seed in SEEDS:
        for lr in LRS:
            for t, v in protocol["tasks"].items():
                base = f" 'feature_layer={layers}' lr={lr}"
                jobs.append(cmd(t, "baseline2", seed, f"runs_lr{lr}", "zero-shot-xling-ser-lr", extra=base,
                                wandb=wandb))
                jobs.append(cmd(t, "proposed_no_spk", seed, f"runs_lr{lr}", "zero-shot-xling-ser-lr",
                                extra=f"{base} temperature={tau[v['target']]:g}", wandb=wandb))
    return jobs


def lr_proposed_jobs(protocol, wandb, selection="runs_dev_layer/selection_finetuned.json",
                     lr_selection="runs_lr_selection.json"):
    if not Path(lr_selection).exists():
        sys.exit(f"{lr_selection} missing: run scripts/select_lr.py first")
    sel = json.loads(Path(lr_selection).read_text())
    if not sel["cause"]:
        print("# lr is ruled out (scripts/select_lr.py): nothing to run", file=sys.stderr)
        return []
    layers = layer_mapping(selected_layers(selection))
    lr, tau = sel["lr"]["proposed_no_spk"], sel["tau"]
    return [cmd(t, "proposed", seed, "runs_lr_proposed", "zero-shot-xling-ser-lr",
                extra=f" 'feature_layer={layers}' lr={lr[v['target']]} temperature={tau[v['target']]:g}"
                      " grl_schedule=dann", wandb=wandb)
            for seed in SEEDS for t, v in protocol["tasks"].items()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="+", help="target T | sampler-diag T | layer-dev | sensitivity | grl-warmup | xclap | "
                                            "tau-sweep | tau-proposed | lr-sweep | lr-proposed")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--missing", action="store_true", help="only jobs whose run.json does not exist yet")
    ap.add_argument("--task", nargs="+", help="only these tasks, e.g. --task DE-CN")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xlser.protocol import load_protocol
    protocol = load_protocol("configs/protocol.yaml")
    wandb = not a.no_wandb

    jobs, spec = [], list(a.spec)
    while spec:
        kind = spec.pop(0)
        if kind == "target":
            jobs += target_jobs(protocol, spec.pop(0), wandb)
        elif kind == "sampler-diag":
            jobs += sampler_diag_jobs(protocol, spec.pop(0), wandb)
        elif kind == "layer-dev":
            jobs += layer_dev_jobs(protocol, wandb)
        elif kind == "sensitivity":
            jobs += sensitivity_jobs(protocol, wandb)
        elif kind == "grl-warmup":
            jobs += grl_warmup_jobs(protocol, wandb)
        elif kind == "xclap":
            jobs += xclap_jobs(protocol, wandb)
        elif kind == "tau-sweep":
            jobs += tau_sweep_jobs(protocol, wandb)
        elif kind == "tau-proposed":
            jobs += tau_proposed_jobs(protocol, wandb)
        elif kind == "lr-sweep":
            jobs += lr_sweep_jobs(protocol, wandb)
        elif kind == "lr-proposed":
            jobs += lr_proposed_jobs(protocol, wandb)
        else:
            sys.exit(f"unknown job kind {kind}")
    if a.task:
        jobs = [j for j in jobs if shlex.split(j)[shlex.split(j).index("--task") + 1] in a.task]
    if a.missing:
        n = len(jobs)
        jobs = [j for j in jobs if not run_json(j).exists()]
        print(f"# --missing: skipped {n - len(jobs)} jobs that already have run.json", file=sys.stderr)
    print("\n".join(jobs))
    print(f"# {len(jobs)} jobs", file=sys.stderr)


if __name__ == "__main__":
    main()
