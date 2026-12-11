import json
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import jobs  # noqa: E402
import latex_table as lt  # noqa: E402
import select_lr  # noqa: E402

LRS = ("1e-4", "3e-4", "1e-3")
VAL_B2 = {"1e-4": 74.0, "3e-4": 75.0, "1e-3": 73.0}                 # B2: 3e-4 is best for every target
VAL_P = {"DE": {"1e-4": 70.0, "3e-4": 71.0, "1e-3": 72.0},          # w/o SpkAdv: best lr differs per target
         "FR": {"1e-4": 70.0, "3e-4": 72.0, "1e-3": 71.0},
         "CN": {"1e-4": 73.0, "3e-4": 72.0, "1e-3": 71.0}}


def write(d, sha, task, system, seed, lr, tau, val, test, whole, step=1500, extra=None):
    run = d / task / f"{system}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    run.joinpath("run.json").write_text(json.dumps({
        "task": task, "system": system, "protocol_sha256": sha, "dev": False, "device_name": "RTX 4090",
        "hparams": {"lr": float(lr), "seed": seed, "temperature": tau, "feature_layer": {"EN": 5}, **(extra or {})},
        "best_val_mean_uar": val, "best_step": step,
        "target_test": {"uar": test, "f1": test}, "target_all_supplementary": {"uar": whole}}))


def make(root, sha, val_p=VAL_P, test_gap=1.0, all_gap=0.5, skip=None, step=1500, bad=None):
    """B2 scores 70 on the target at every lr. w/o SpkAdv scores 70 + gap at its best-val lr and 90 at the
    others: the target numbers point away from the val choice, so they must not steer it."""
    for task in lt.TASKS:
        T = task[-2:]
        tau = jobs.LR_TAU[T]
        best = max(val_p[T], key=lambda lr: (val_p[T][lr], lr == "3e-4", -float(lr)))
        for seed in range(5):
            for lr in LRS:
                b2_dir = root / ("runs_sens" if lr == "3e-4" else f"runs_lr{lr}")
                write(b2_dir, sha, task, "baseline2", seed, lr, 0.07, VAL_B2[lr], 70.0, 70.0)
                if (lr, task, seed) == skip:
                    continue
                p_dir = root / (f"runs_lr{lr}" if lr != "3e-4" else jobs.tau_dir(tau))
                good = lr == best
                write(p_dir, sha, task, "proposed_no_spk", seed, lr, tau, val_p[T][lr] + seed,
                      70.0 + test_gap if good else 90.0, 70.0 + all_gap if good else 90.0, step=step,
                      extra=bad if (lr, task, seed) == ("1e-4", "EN-DE", 0) else None)


def run(tmp_path, protocol, **kw):
    root = tmp_path / "r"
    make(root, protocol["_sha256"], **kw)
    out = tmp_path / "sel.json"
    select_lr.main(["--root", str(root), "--out", str(out)])
    return json.loads(out.read_text())


def test_chooses_per_target_on_training_language_val_only(tmp_path, protocol, capsys):
    sel = run(tmp_path, protocol)
    assert sel["lr"]["baseline2"] == {"DE": "3e-4", "FR": "3e-4", "CN": "3e-4"}
    assert sel["lr"]["proposed_no_spk"] == {"DE": "1e-3", "FR": "3e-4", "CN": "1e-4"}
    assert sel["val_mean"]["proposed_no_spk"]["DE"]["1e-3"] == 74.0       # 72 + mean seed offset 2
    assert sel["diff"] == pytest.approx({"test": 1.0, "all": 0.5}) and sel["cause"] is True
    assert sel["tau"] == jobs.LR_TAU and sel["steps_flag"] is False
    text = capsys.readouterr().out
    assert "lr counts as a cause" in text and "runs_sens + runs_tau0.5" in text


def test_ruled_out_unless_both_differences_are_non_negative(tmp_path, protocol):
    sel = run(tmp_path, protocol, test_gap=2.0, all_gap=-0.1)
    assert sel["cause"] is False and sel["diff"]["all"] == pytest.approx(-0.1)
    assert jobs.lr_proposed_jobs(protocol, False, selection=None, lr_selection=tmp_path / "sel.json") == []


def test_ties_go_to_3e4_then_the_smaller_lr(tmp_path, protocol):
    ties = {"DE": {"1e-4": 72.0, "3e-4": 72.0, "1e-3": 71.0},
            "FR": {"1e-4": 73.0, "3e-4": 72.0, "1e-3": 73.0},
            "CN": {"1e-4": 71.0, "3e-4": 72.0, "1e-3": 72.0}}
    sel = run(tmp_path, protocol, val_p=ties)
    assert sel["lr"]["proposed_no_spk"] == {"DE": "3e-4", "FR": "1e-4", "CN": "3e-4"}


def test_incomplete_or_inconsistent_runs_write_nothing(tmp_path, protocol):
    out = tmp_path / "sel.json"
    for name, kw, match in (("a", {"skip": ("1e-3", "FR-CN", 4)}, "incomplete"),
                            ("b", {"bad": {"temperature": 0.07}}, "temperature"),
                            ("c", {"bad": {"max_steps": 6000}}, "differ in more than lr")):
        make(tmp_path / name, protocol["_sha256"], **kw)
        with pytest.raises(SystemExit, match=match):
            select_lr.main(["--root", str(tmp_path / name), "--out", str(out)])
        assert not out.exists()


def test_flags_late_best_steps(tmp_path, protocol):
    sel = run(tmp_path, protocol, step=2800)
    assert sel["late_best_step_share"] == {"baseline2": 0.0, "proposed_no_spk": 1.0} and sel["steps_flag"] is True
