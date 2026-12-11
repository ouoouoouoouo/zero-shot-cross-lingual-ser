import json
import subprocess
import sys

import yaml

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import jobs  # noqa: E402


def test_job_counts(protocol):
    assert len(jobs.target_jobs(protocol, "DE", False)) == 3 * 6 * 5
    diag = jobs.sampler_diag_jobs(protocol, "DE", False)
    assert len(diag) == 3 * 2 * 5 and all("--out runs_diag" in j for j in diag)
    dev = jobs.layer_dev_jobs(protocol, False)
    assert len(dev) == 4 * len(jobs.LAYERS) * 2 * len(jobs.DEV_SEEDS)
    assert all("--system upper_bound" in j and "--out runs_dev_layer" in j for j in dev)
    # dev jobs only ever train / evaluate on UR or EN, never a Table 2 target
    targets = {v["target"] for v in protocol["tasks"].values()}
    assert not any(f"-{t} " in j.split("--task ")[1][:6] + " " for j in dev for t in targets)


def test_sensitivity_reruns_only_changed_backbones(protocol, tmp_path):
    frozen = yaml.safe_load(open(ROOT / "configs/train.yaml"))["feature_layer"]
    new = dict(frozen, FR=frozen["FR"] + 3)
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"feature_layer": new}))
    js = jobs.sensitivity_jobs(protocol, False, selection=sel)
    fr_tasks = [t for t, v in protocol["tasks"].items() if v["source"] == "FR"]
    assert len(js) == len(fr_tasks) * 6 * 5
    import shlex
    for j in js:
        args = shlex.split(j)
        assert args[args.index("--task") + 1] in fr_tasks and "--out" in args and "runs_sens" in args
        fl = next(a for a in args if a.startswith("feature_layer="))
        assert yaml.safe_load(fl.split("=", 1)[1]) == new          # the whole mapping, same for every run


def test_finetuned_layer_selection_rule(tmp_path):
    """score = mean(UR test, MELD test); highest wins; ties -> lower layer."""
    best = {"EN": 6, "CN": 3, "DE": 3, "FR": 4}
    for bb in jobs.BACKBONES:
        for L in jobs.LAYERS:
            for corpus in ("UR", "EN"):
                for seed in jobs.DEV_SEEDS:
                    score = 80.0 if L == best[bb] else 60.0
                    if bb == "DE" and L == 5:
                        score = 80.0                      # tie with layer 3 -> 3 must win
                    d = tmp_path / f"{bb}-{corpus}" / f"upper_bound_seed{seed}_L{L}"
                    d.mkdir(parents=True)
                    (d / "run.json").write_text(json.dumps({
                        "task": f"{bb}-{corpus}", "dev": True, "tag": f"L{L}",
                        "best_val_mean_uar": 50.0, "target_test": {"uar": score}}))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_layer_finetuned.py"), str(tmp_path)],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    sel = json.loads((tmp_path / "selection_finetuned.json").read_text())
    assert sel["feature_layer"] == best


def test_finetuned_layer_selection_refuses_incomplete(tmp_path):
    d = tmp_path / "EN-UR" / "upper_bound_seed0_L1"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"task": "EN-UR", "dev": True, "tag": "L1",
                                            "best_val_mean_uar": 50.0, "target_test": {"uar": 50.0}}))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_layer_finetuned.py"), str(tmp_path)],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode != 0 and not (tmp_path / "selection_finetuned.json").exists()


def test_missing_skips_jobs_with_run_json(tmp_path, monkeypatch, capsys):
    """--missing drops exactly the jobs whose run.json exists (path as written by xlser/train.py)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    jobs.main(["target", "DE", "layer-dev", "--no-wandb"])
    all_jobs = capsys.readouterr().out.splitlines()
    dev = [j for j in all_jobs if "runs_dev_layer" in j]
    assert str(jobs.run_json(all_jobs[0])) == "runs/EN-DE/baseline1_seed0/run.json"
    assert str(jobs.run_json(dev[0])) == "runs_dev_layer/EN-UR/upper_bound_seed0_L1/run.json"
    for j in (all_jobs[0], dev[0]):
        jobs.run_json(j).parent.mkdir(parents=True)
        jobs.run_json(j).write_text("{}")
    jobs.main(["target", "DE", "layer-dev", "--no-wandb", "--missing"])
    left = capsys.readouterr().out.splitlines()
    assert len(left) == len(all_jobs) - 2 and all_jobs[0] not in left and dev[0] not in left


def test_launch_tracks_every_job_with_repeated_gpu_ids(tmp_path):
    """--gpus 5 5: two slots on one GPU; every job gets an end record and failures are reported."""
    cmds = ["true", "true", "false", "true", "true"]
    out = subprocess.run([sys.executable, str(ROOT / "scripts/launch.py"), "--gpus", "5", "5",
                          "--logdir", str(tmp_path)], input="\n".join(cmds), capture_output=True, text=True)
    assert out.returncode == 1 and "done: 4 ok, 1 failed" in out.stdout
    rows = [l.split("\t") for l in (tmp_path / "ledger.tsv").read_text().splitlines()]
    ends = {int(r[1]): r for r in rows if r[0] == "end"}
    assert sorted(ends) == list(range(len(cmds)))
    assert {r[2] for r in rows} == {"5.0", "5.1"} and ends[2][4] != "0"


def test_grl_warmup_jobs(protocol, tmp_path, monkeypatch, capsys):
    import shlex
    layers = {"EN": 5, "CN": 8, "DE": 8, "FR": 4}
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"feature_layer": layers}))
    js = jobs.grl_warmup_jobs(protocol, False, selection=sel)
    assert len(js) == len(protocol["tasks"]) * 2 * len(jobs.SEEDS)
    for j in js:
        args = shlex.split(j)
        assert args[args.index("--system") + 1] in ("proposed", "proposed_no_supcon")
        assert args[args.index("--out") + 1] == "runs_grl" and "grl_schedule=dann" in args
        fl = next(a for a in args if a.startswith("feature_layer="))
        assert yaml.safe_load(fl.split("=", 1)[1]) == layers      # same mapping as the sensitivity runs
    # --task keeps only the named tasks
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    (tmp_path / "runs_dev_layer").mkdir()
    (tmp_path / "runs_dev_layer" / "selection_finetuned.json").write_text(sel.read_text())
    jobs.main(["grl-warmup", "--task", "DE-CN", "--no-wandb"])
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 * len(jobs.SEEDS) and all("--task DE-CN " in j for j in out)


def test_xclap_jobs(protocol, tmp_path):
    import shlex
    layers = {"EN": 5, "CN": 8, "DE": 8, "FR": 4}
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"feature_layer": layers}))
    js = jobs.xclap_jobs(protocol, False, selection=sel)
    assert len(js) == len(protocol["tasks"]) * len(jobs.SEEDS)
    for j in js:
        args = shlex.split(j)
        assert args[args.index("--system") + 1] == "xclap" and args[args.index("--out") + 1] == "runs_xclap"
        fl = next(a for a in args if a.startswith("feature_layer="))
        assert yaml.safe_load(fl.split("=", 1)[1]) == layers      # the same layers as runs_sens / runs_grl
        assert not any(a.startswith(("grl_schedule", "xclap_")) for a in args)


def test_launch_waits_for_free_memory(tmp_path):
    """--wait-minutes: nothing starts while someone else is on the GPUs; a GPU opens only after it has been idle
    for --wait-minutes, and jobs then run only there (with nvidia-smi's GPU numbering)."""
    import os
    import stat
    import time
    mem = tmp_path / "mem.txt"
    mem.write_text("4, 46000, 2900\n5, 89000, 8400\n")                     # MiB used, free: both GPUs taken
    fake = tmp_path / "bin" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text(f"#!/bin/sh\ncat {mem}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_DEVICE_ORDER"}
    env["PATH"] = f"{fake.parent}{os.pathsep}{env['PATH']}"
    cmds = [f'echo "$CUDA_VISIBLE_DEVICES $CUDA_DEVICE_ORDER" > {tmp_path}/job{i}.txt' for i in range(4)]
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts/launch.py"), "--gpus", "4", "5", "5",
                          "--logdir", str(tmp_path / "logs"), "--wait-minutes", "0.02", "--need-gb", "10",
                          "--start-gap", "0", "--poll", "0.1"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    p.stdin.write("\n".join(cmds))
    p.stdin.close()
    time.sleep(1.5)
    assert not list(tmp_path.glob("job*.txt"))                            # still queued
    mem.write_text("4, 46000, 2900\n5, 300, 97000\n")                      # GPU 5 frees up, GPU 4 stays busy
    out = p.stdout.read()
    p.wait(timeout=60)
    assert p.returncode == 0 and "GPU 5 idle (0.3 GB used)" in out and "done: 4 ok, 0 failed" in out
    assert {(tmp_path / f"job{i}.txt").read_text().strip() for i in range(4)} == {"5 PCI_BUS_ID"}


def test_launch_need_gb_alone_waits_only_for_room(tmp_path):
    """--need-gb without --wait-minutes: no idle wait, but no start while there is too little free memory."""
    import os
    import stat
    import time
    mem = tmp_path / "mem.txt"
    mem.write_text("5, 89000, 8400\n")                                     # 8.2 GB free < 10
    fake = tmp_path / "bin" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text(f"#!/bin/sh\ncat {mem}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts/launch.py"), "--gpus", "5", "--logdir", str(tmp_path / "logs"),
                          "--need-gb", "10", "--start-gap", "0", "--poll", "0.1"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    p.stdin.write(f"touch {tmp_path}/ran")
    p.stdin.close()
    time.sleep(1.0)
    assert not (tmp_path / "ran").exists()
    mem.write_text("5, 60000, 37400\n")                                    # someone else still there, but room now
    out = p.stdout.read()
    p.wait(timeout=60)
    assert p.returncode == 0 and (tmp_path / "ran").exists() and "done: 1 ok" in out


def test_tau_jobs(protocol, tmp_path, monkeypatch):
    import shlex
    import pytest
    layers = {"EN": 5, "CN": 8, "DE": 8, "FR": 4}
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"feature_layer": layers}))
    js = jobs.tau_sweep_jobs(protocol, False, selection=sel)
    assert len(js) == len(jobs.TAUS) * len(protocol["tasks"]) * len(jobs.SEEDS) == 135
    for j in js:
        args = shlex.split(j)
        tau = next(a for a in args if a.startswith("temperature=")).split("=")[1]
        assert args[args.index("--system") + 1] == "proposed_no_spk"
        assert args[args.index("--out") + 1] == f"runs_tau{tau}" and float(tau) in jobs.TAUS
        fl = next(a for a in args if a.startswith("feature_layer="))
        assert yaml.safe_load(fl.split("=", 1)[1]) == layers and "grl_schedule=dann" not in args
    tau_sel = tmp_path / "tau.json"
    tau_sel.write_text(json.dumps({"tau": 0.2}))
    js = jobs.tau_proposed_jobs(protocol, False, selection=sel, tau_selection=tau_sel)
    assert len(js) == len(protocol["tasks"]) * len(jobs.SEEDS)
    args = shlex.split(js[0])
    assert args[args.index("--system") + 1] == "proposed" and args[args.index("--out") + 1] == "runs_tau_proposed"
    assert "temperature=0.2" in args and "grl_schedule=dann" in args
    tau_sel.write_text(json.dumps({"tau": 0.07}))
    assert jobs.tau_proposed_jobs(protocol, False, selection=sel, tau_selection=tau_sel) == []
    with pytest.raises(SystemExit):
        jobs.tau_proposed_jobs(protocol, False, selection=sel, tau_selection=tmp_path / "none.json")


def write_tau_runs(root, sha, best):
    """proposed_no_spk runs of the tau sweep whose per-target training-language val peaks at best[target]."""
    dirs = []
    for tau in (0.07, 0.1, 0.2, 0.5):
        d = root / ("runs_sens" if tau == 0.07 else f"runs_tau{tau:g}")
        for task in ("EN-DE", "CN-DE", "FR-DE", "EN-FR", "CN-FR", "DE-FR", "EN-CN", "DE-CN", "FR-CN"):
            for seed in jobs.SEEDS:
                run = d / task / f"proposed_no_spk_seed{seed}"
                run.mkdir(parents=True, exist_ok=True)
                run.joinpath("run.json").write_text(json.dumps({
                    "task": task, "system": "proposed_no_spk", "protocol_sha256": sha, "dev": False,
                    "hparams": {"seed": seed, "temperature": tau},
                    "best_val_mean_uar": 80.0 if tau == best[task.split("-")[1]] else 70.0}))
        dirs.append(f"{tau:g}={d}")
    return dirs


def test_lr_jobs(protocol, tmp_path):
    import shlex
    import pytest
    layers = {"EN": 5, "CN": 8, "DE": 8, "FR": 4}
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"feature_layer": layers}))
    specs = write_tau_runs(tmp_path / "ok", protocol["_sha256"], jobs.LR_TAU)
    js = jobs.lr_sweep_jobs(protocol, False, selection=sel, tau_specs=specs)
    assert len(js) == 2 * len(jobs.LRS) * len(protocol["tasks"]) * len(jobs.SEEDS) == 180
    for j in js:
        args = shlex.split(j)
        system, task = args[args.index("--system") + 1], args[args.index("--task") + 1]
        lr = next(a for a in args if a.startswith("lr=")).split("=")[1]
        assert lr in jobs.LRS and args[args.index("--out") + 1] == f"runs_lr{lr}"
        fl = next(a for a in args if a.startswith("feature_layer="))
        assert yaml.safe_load(fl.split("=", 1)[1]) == layers and "grl_schedule=dann" not in args
        tau = [a for a in args if a.startswith("temperature=")]
        if system == "baseline2":
            assert tau == []                                     # B2 has no SupCon: default settings
        else:
            assert system == "proposed_no_spk" and tau == [f"temperature={jobs.LR_TAU[task[-2:]]:g}"]
    # the per-target tau recomputed from the tau runs must be the registered one
    bad = write_tau_runs(tmp_path / "bad", protocol["_sha256"], {"DE": 0.5, "FR": 0.5, "CN": 0.5})
    with pytest.raises(SystemExit, match="registered"):
        jobs.lr_sweep_jobs(protocol, False, selection=sel, tau_specs=bad)

    lr_sel = tmp_path / "lr.json"
    lr_sel.write_text(json.dumps({"cause": False, "tau": jobs.LR_TAU, "lr": {}}))
    assert jobs.lr_proposed_jobs(protocol, False, selection=sel, lr_selection=lr_sel) == []
    chosen = {"DE": "1e-3", "FR": "3e-4", "CN": "1e-4"}
    lr_sel.write_text(json.dumps({"cause": True, "tau": jobs.LR_TAU,
                                  "lr": {"proposed_no_spk": chosen, "baseline2": {"DE": "3e-4"}}}))
    js = jobs.lr_proposed_jobs(protocol, False, selection=sel, lr_selection=lr_sel)
    assert len(js) == len(protocol["tasks"]) * len(jobs.SEEDS)
    for j in js:
        args = shlex.split(j)
        T = args[args.index("--task") + 1][-2:]
        assert args[args.index("--system") + 1] == "proposed" and args[args.index("--out") + 1] == "runs_lr_proposed"
        assert f"lr={chosen[T]}" in args and f"temperature={jobs.LR_TAU[T]:g}" in args and "grl_schedule=dann" in args
    with pytest.raises(SystemExit):
        jobs.lr_proposed_jobs(protocol, False, selection=sel, lr_selection=tmp_path / "none.json")
