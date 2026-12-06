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
