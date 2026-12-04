import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import compare_runs  # noqa: E402
import latex_table as lt  # noqa: E402


def write_runs(d, sha, base, layers, proposed_bonus=0.0):
    for task in lt.TASKS:
        for system in lt.SYSTEMS:
            for seed in (0, 1):
                run = d / task / f"{system}_seed{seed}"
                run.mkdir(parents=True)
                uar = base + seed + (proposed_bonus if system == "proposed" else 0.0)
                run.joinpath("run.json").write_text(json.dumps({
                    "task": task, "system": system, "protocol_sha256": sha, "dev": False, "analysis": False,
                    "hparams": {"lr": 3e-4, "feature_layer": layers, "seed": seed},
                    "target_test": {"uar": uar, "f1": uar - 5}}))


def test_compare_side_by_side(tmp_path, protocol, capsys):
    write_runs(tmp_path / "main", protocol["_sha256"], 50.0, {"EN": 4, "CN": 5, "DE": 3, "FR": 1})
    write_runs(tmp_path / "sens", protocol["_sha256"], 60.0, {"EN": 5, "CN": 8, "DE": 8, "FR": 4}, proposed_bonus=3.0)
    compare_runs.main([str(tmp_path / "main"), str(tmp_path / "sens")])
    out = capsys.readouterr().out
    assert "feature_layer {'EN': 5, 'CN': 8, 'DE': 8, 'FR': 4}" in out
    # re-run 60/61 -> 60.5 ± 0.7, ten points above the main run's 50.5; proposed three more
    assert "| EN→DE | 60.5±0.7 (+10.0) | 60.5±0.7 (+10.0) | 63.5±0.7 (+13.0) |" in out
    assert "| change | +10.0 | +10.0 | +13.0 | +10.0 | +10.0 | +10.0 |" in out
    # Proposed - Baseline 2: main 0, re-run +3, paper EN-DE 94.64 - 88.19
    assert "| EN→DE | +0.0 | +3.0 | +6.5 |" in out


def test_overlay_takes_the_missing_systems_from_the_base(tmp_path, protocol, capsys):
    layers = {"EN": 5, "CN": 8, "DE": 8, "FR": 4}
    write_runs(tmp_path / "sens", protocol["_sha256"], 60.0, layers)
    for task in lt.TASKS:  # a re-run of Proposed only, three points higher
        for seed in (0, 1):
            run = tmp_path / "grl" / task / f"proposed_seed{seed}"
            run.mkdir(parents=True)
            run.joinpath("run.json").write_text(json.dumps({
                "task": task, "system": "proposed", "protocol_sha256": protocol["_sha256"], "dev": False,
                "analysis": False, "hparams": {"lr": 3e-4, "feature_layer": layers, "grl_schedule": "dann", "seed": seed},
                "target_test": {"uar": 63.0 + seed, "f1": 58.0 + seed}}))
    sens, grl = tmp_path / "sens", tmp_path / "grl"
    compare_runs.main([str(sens), f"{sens}+{grl}"])
    out = capsys.readouterr().out
    assert f"{grl}: feature_layer {layers}" in out
    assert "| EN→DE | 60.5±0.7 (+0.0) | 60.5±0.7 (+0.0) | 63.5±0.7 (+3.0) |" in out
    assert "| EN→DE | +0.0 | +3.0 | +6.5 |" in out  # Proposed - Baseline 2, Baseline 2 from runs_sens
