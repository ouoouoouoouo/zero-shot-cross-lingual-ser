import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import seed_check  # noqa: E402


def write_run(d, system, seed, best_val, test, confusion, grl=None):
    run = d / "DE-CN" / f"{system}_seed{seed}"
    run.mkdir(parents=True)
    last = {"step": 3000, "ce": 1.39, "supcon": 3.56, "spk": 3.9, "grad_norm": 0.5, "h_norm": 8.5,
            "val_mean_uar": best_val, "val_uar": {"EN": best_val, "UR": best_val}}
    if grl is not None:
        last["grl"] = grl
    run.joinpath("run.json").write_text(json.dumps({
        "best_val_mean_uar": best_val, "best_step": 3000, "history": [last],
        "target_test": {"uar": test, "confusion": confusion}}))


def test_flags_collapsed_runs_by_training_language_val(tmp_path, capsys):
    write_run(tmp_path, "proposed", 0, 25.0, 25.0, [[350, 0, 0, 0]] * 4, grl=1.0)
    write_run(tmp_path, "proposed", 1, 72.0, 70.0, [[300, 20, 20, 10], [20, 300, 20, 10], [20, 20, 300, 10],
                                                     [10, 10, 30, 300]])
    write_run(tmp_path, "proposed_no_supcon", 0, 31.0, 25.0, [[350, 0, 0, 0]] * 4)  # val above 30: not collapsed
    seed_check.main([str(tmp_path), "--task", "DE-CN"])
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if " s0 " in l or " s1 " in l]
    assert lines[0].startswith("  proposed_no_supcon") and lines[1].startswith("! proposed")
    assert "most predicted neu 100%" in lines[1] and "grl 1.00" in lines[1]
    assert "collapsed (best training-language val <= 30): 1 / 3 runs: proposed s0" in out
