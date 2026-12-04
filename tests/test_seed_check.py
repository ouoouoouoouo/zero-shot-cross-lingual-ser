import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import seed_check  # noqa: E402


def record(step, val, grl=None):
    rec = {"step": step, "ce": 1.39, "supcon": 3.56, "spk": 3.9, "grad_norm": 0.5, "h_norm": 8.5,
           "val_mean_uar": val, "val_uar": {"EN": val, "UR": val}}
    if grl is not None:
        rec["grl"] = grl
    return rec


def write_run(d, system, seed, best_val, end_val, test, confusion, grl=None):
    """Two evaluations: the best one at step 300, the last at step 3000."""
    run = d / "DE-CN" / f"{system}_seed{seed}"
    run.mkdir(parents=True)
    history = [record(300, best_val, grl and 0.46), record(3000, end_val, grl)]
    run.joinpath("run.json").write_text(json.dumps({
        "hparams": {"feature_layer": {"EN": 5, "CN": 8, "DE": 8, "FR": 4}, **({"grl_schedule": "dann"} if grl else {})},
        "best_val_mean_uar": best_val, "best_step": 300, "history": history,
        "target_test": {"uar": test, "confusion": confusion}}))


def test_flags_collapsed_runs_by_training_language_val(tmp_path, capsys):
    fine = [[300, 20, 20, 10], [20, 300, 20, 10], [20, 20, 300, 10], [10, 10, 30, 300]]
    write_run(tmp_path, "proposed", 0, 25.0, 25.0, 25.0, [[350, 0, 0, 0]] * 4, grl=1.0)  # never learned
    write_run(tmp_path, "proposed", 1, 72.0, 70.0, 70.0, fine, grl=1.0)
    write_run(tmp_path, "proposed", 2, 72.0, 25.0, 70.0, fine, grl=1.0)  # learned, then collapsed
    write_run(tmp_path, "proposed_no_supcon", 0, 31.0, 31.0, 25.0, [[350, 0, 0, 0]] * 4, grl=1.0)  # above 30
    seed_check.main([str(tmp_path), "--task", "DE-CN"])
    out = capsys.readouterr().out
    assert out.startswith(f"{tmp_path}/DE-CN: feature_layer {{'EN': 5, 'CN': 8, 'DE': 8, 'FR': 4}}, "
                          "grl_schedule dann")
    lines = [l for l in out.splitlines() if " s0 " in l or " s1 " in l or " s2 " in l]
    assert [l[:2] for l in lines] == ["  ", "! ", "  ", "L "]
    assert lines[0].startswith("  proposed_no_supcon")
    assert "most predicted neu 100%" in lines[1]
    assert "UR 72  grl 0.46  | end: val  25.0" in lines[3] and lines[3].endswith("grl 1.00")
    assert "! collapsed (best training-language val <= 30): 1 / 4 runs: proposed s0" in out
    assert "L collapsed later (best val > 30, val at the end <= 30): 1 / 4 runs: proposed s2" in out


def test_runs_without_grl_records(tmp_path, capsys):
    write_run(tmp_path, "baseline2", 0, 75.0, 74.0, 72.0, [[350, 0, 0, 0]] * 4)
    seed_check.main([str(tmp_path), "--task", "DE-CN"])
    out = capsys.readouterr().out
    assert "grl_schedule constant" in out and " grl " not in out.split("\n", 2)[2]
    assert "0 / 1 runs" in out
