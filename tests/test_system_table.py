import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import system_table  # noqa: E402
import latex_table as lt  # noqa: E402


def write(d, sha, task, system, seed, uar, hp=None, device="NVIDIA GeForce RTX 4090"):
    run = d / task / f"{system}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    run.joinpath("run.json").write_text(json.dumps({
        "task": task, "system": system, "protocol_sha256": sha, "dev": False, "device_name": device,
        "hparams": {"lr": 3e-4, "seed": seed, **(hp or {})},
        "target_test": {"uar": uar, "f1": uar - 5}, "target_all_supplementary": {"uar": uar + 1, "f1": uar - 4}}))


def test_overlay_table_and_seed_paired_differences(tmp_path, protocol, capsys):
    sha = protocol["_sha256"]
    sens, grl, xc = tmp_path / "sens", tmp_path / "grl", tmp_path / "xclap"
    for task in lt.TASKS:
        for seed in range(5):
            write(sens, sha, task, "baseline2", seed, 70.0 + seed)
            write(sens, sha, task, "proposed", seed, 0.0)                       # replaced by grl
            write(grl, sha, task, "proposed", seed, 66.0 + seed, {"grl_schedule": "dann"})
            write(xc, sha, task, "xclap", seed, 72.0 + (seed if seed != 4 else -10),  # higher on seeds 0-3
                  device="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")
    system_table.main([f"{sens}+{grl}+{xc}", "--systems", "baseline2", "proposed", "xclap",
                       "--diff", "xclap-proposed", "proposed-baseline2"])
    out, err = capsys.readouterr()
    assert f"note: {grl}: proposed (replaces 9 cells); differs from {sens} in: grl_schedule" in err
    assert f"note: {xc}: xclap; differs from {sens} in: nothing" in err
    assert "| EN→DE | 72.0±1.6 (5) | 68.0±1.6 (5) | 71.2±5.3 (5) |" in out
    assert "| Paper (9 tasks) | 73.2 | 82.3 | - |" in out
    # xclap - proposed per seed: +6 +6 +6 +6 -8 -> +3.2, higher on 4 of 5; proposed - baseline2: -4 every seed
    assert "| EN→DE | +3.2 (4/5)* | -4.0 (0/5) |" in out          # xclap on another GPU type: starred
    assert "* the two systems ran on different GPU types" in out
    assert "| Average (tasks higher) | +3.2 (9/9) | -4.0 (0/9) |" in out
    assert "| Paper | - | +9.1 |" in out
    system_table.main([f"{sens}+{grl}+{xc}", "--systems", "xclap", "--on", "all"])
    assert "whole target corpus" in capsys.readouterr().out
