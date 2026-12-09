import json
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import select_tau  # noqa: E402
import latex_table as lt  # noqa: E402

VAL = {0.07: 70.0, 0.1: 71.0, 0.2: 73.0, 0.5: 69.0}     # training-language val: 0.2 is best
TEST = {0.07: 72.0, 0.1: 74.0, 0.2: 71.0, 0.5: 80.0}    # target: 0.5 looks best, must not matter


def write(d, sha, task, system, seed, tau, val, test):
    run = d / task / f"{system}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    run.joinpath("run.json").write_text(json.dumps({
        "task": task, "system": system, "protocol_sha256": sha, "dev": False,
        "hparams": {"lr": 3e-4, "seed": seed, "temperature": tau, "feature_layer": {"EN": 5}},
        "best_val_mean_uar": val, "target_test": {"uar": test, "f1": test}, "target_all_supplementary": {"uar": test}}))


def make(tmp_path, sha, skip=None, val=VAL):
    dirs = []
    for tau in VAL:
        d = tmp_path / ("runs_sens" if tau == 0.07 else f"runs_tau{tau:g}")
        for task in lt.TASKS:
            for seed in range(5):
                if (tau, task, seed) != skip:
                    write(d, sha, task, "proposed_no_spk", seed, tau, val[tau] + seed, TEST[tau])
                if tau == 0.07:
                    write(d, sha, task, "baseline2", seed, tau, 75.0, 76.0)
        dirs.append(f"{tau:g}={d}")
    return dirs


def test_selects_on_training_language_val_only(tmp_path, protocol, capsys):
    dirs = make(tmp_path, protocol["_sha256"])
    out = tmp_path / "sel.json"
    select_tau.main(dirs + ["--baseline", str(tmp_path / "runs_sens"), "--out", str(out)])
    sel = json.loads(out.read_text())
    assert sel["tau"] == 0.2 and sel["val_mean"]["0.2"] == 75.0     # 73 + mean seed offset 2
    text = capsys.readouterr().out
    assert "| minus B2 | -4.00 | -2.00 | -5.00 | +4.00 | |" in text  # test UAR vs B2 76, printed only


def test_ties_go_to_the_smaller_tau_and_incomplete_writes_nothing(tmp_path, protocol):
    dirs = make(tmp_path, protocol["_sha256"], val={0.07: 70.0, 0.1: 73.0, 0.2: 73.0, 0.5: 69.0})
    out = tmp_path / "sel.json"
    select_tau.main(dirs + ["--out", str(out)])
    assert json.loads(out.read_text())["tau"] == 0.1
    dirs = make(tmp_path / "b", protocol["_sha256"], skip=(0.5, "FR-CN", 4))
    with pytest.raises(SystemExit):
        select_tau.main(dirs + ["--out", str(tmp_path / "b" / "sel.json")])
    assert not (tmp_path / "b" / "sel.json").exists()


def test_refuses_a_directory_with_another_temperature(tmp_path, protocol):
    dirs = make(tmp_path, protocol["_sha256"])
    dirs[1] = dirs[1].replace("0.1=", "0.3=")
    with pytest.raises(SystemExit, match="temperature"):
        select_tau.main(dirs + ["--out", str(tmp_path / "sel.json")])
