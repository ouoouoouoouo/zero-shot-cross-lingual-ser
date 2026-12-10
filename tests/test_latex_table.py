import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import latex_table as lt  # noqa: E402


def test_paper_numbers_match_their_average():
    """Guards typos in the transcribed Table 2: each row of PAPER must average to the paper's Avg. row."""
    for i in range(6):
        for m in range(2):
            assert abs(np.mean([lt.PAPER[t][i][m] for t in lt.TASKS]) - lt.PAPER_AVG[i][m]) < 0.006


def test_rounding_half_up():
    assert [lt.r1(x) for x in (60.45, 56.25, 90.5456, 66.3492, 99.96)] == ["60.5", "56.3", "90.5", "66.3", "100.0"]


def test_bold_marks_cells_higher_than_the_paper():
    paper = [50.0, 60.0, 70.0, 80.0, 90.0, 95.0]
    out = lt.cells([50.04, 60.06, None, 79.0, 95.0, 95.04], [1.0, None, None, 2.0, None, 0.5], paper)
    assert out[0] == r"50.0\pmstd{1.0}"   # equal as printed: not bold
    assert out[1] == r"\textbf{60.1}"     # higher: bold
    assert out[2] == "--"
    assert out[3] == r"79.0\pmstd{2.0}"   # lower: not bold
    assert out[4] == r"\textbf{95.0}"     # every column is compared, Upper Bound included
    assert out[5] == r"95.0\pmstd{0.5}"
    assert lt.cells(paper, [None] * 6) == ["50.0", "60.0", "70.0", "80.0", "90.0", "95.0"]  # paper row: never bold


def write_run(d, sha, task, system, seed, uar, f1, **extra):
    run = d / task / f"{system}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    r = {"task": task, "system": system, "protocol_sha256": sha, "dev": False, "analysis": False,
         "hparams": {"lr": 3e-4, "seed": seed}, "target_test": {"uar": uar, "f1": f1}}
    r.update(extra)
    (run / "run.json").write_text(json.dumps(r))


@pytest.fixture
def runs(tmp_path, protocol):
    sha = protocol["_sha256"]
    for task in lt.TASKS:
        for system in lt.SYSTEMS:
            for seed in (0, 1):
                write_run(tmp_path, sha, task, system, seed, 50.0 + seed, 40.0 + 2 * seed)
    # never in the table: another protocol, a dev run, an analysis-only system
    write_run(tmp_path, "0" * 64, "EN-DE", "proposed", 7, 0.0, 0.0)
    write_run(tmp_path, sha, "EN-DE", "upper_bound", 8, 0.0, 0.0, dev=True)
    write_run(tmp_path, sha, "EN-DE", "baseline2_hier", 0, 0.0, 0.0, analysis=True)
    return tmp_path


def test_from_runs_and_document(runs, capsys):
    stats = lt.from_runs(runs)
    uar, f1 = stats["EN-DE"]["proposed"]["uar"], stats["EN-DE"]["proposed"]["f1"]
    assert uar[0] == 50.5 and uar[2] == 2 and abs(uar[1] - np.std([50, 51], ddof=1)) < 1e-9
    assert f1[0] == 41.0
    assert "WARNING" not in capsys.readouterr().err
    doc = lt.document(stats, "test setting", "runs")
    assert doc.count(r"\begin{table}") == 2 and "not run" not in doc
    # a blank line ends the tabular's paragraph, so the footnote is set under the table, not beside it
    assert doc.count("\\end{tabular}\n\n\\vspace{2pt}\n{\\footnotesize ") == 2
    assert r"\multirow{2}{*}{Avg.} & Repro. & 50.5 & 50.5" in doc                    # below the paper's averages
    assert r"\multirow{2}{*}{DE$\to$CN} & Repro. & \textbf{50.5}\pmstd{0.7}" in doc  # above the paper's 48.8
    assert "over 2 seeds" in doc


def test_missing_cells_and_mixed_hyperparameters(runs, protocol, capsys):
    write_run(runs, protocol["_sha256"], "FR-CN", "proposed", 2, 50.0, 40.0, hparams={"lr": 1e-3, "seed": 2})
    stats = lt.from_runs(runs)
    assert "WARNING: runs use different hyper-parameters" in capsys.readouterr().err
    del stats["FR-CN"]["baseline2"]
    doc = lt.document(stats, "test setting", "runs")
    assert r"\multirow{2}{*}{Avg.} & Repro. & 50.5 & -- &" in doc
    assert "-- : not run" in doc and "over 2--3 seeds" in doc


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_document_compiles(runs, tmp_path):
    out = tmp_path / "tex"
    out.mkdir()
    (out / "t.tex").write_text(lt.document(lt.from_runs(runs), "test setting", "runs"), encoding="utf-8")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=out,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    assert "Overfull" not in (out / "t.log").read_text(errors="replace")


def test_overlay_replaces_cells_and_says_how_they_differ(runs, protocol, capsys):
    over = runs / "grl"  # one level too shallow to be read as part of `runs`
    for seed in (0, 1):
        write_run(over, protocol["_sha256"], "EN-DE", "proposed", seed, 70.0, 60.0,
                  hparams={"lr": 3e-4, "grl_schedule": "dann", "seed": seed}, device_name="RTX 4090")
    stats = lt.from_runs(f"{runs}+{over}")
    assert stats["EN-DE"]["proposed"]["uar"][:1] == [70.0] and stats["EN-DE"]["baseline2"]["uar"][0] == 50.5
    assert stats["CN-DE"]["proposed"]["uar"][0] == 50.5
    err = capsys.readouterr().err
    assert f"note: {over} replaces 1 cells of {runs} (proposed); the replaced cells differ in: grl_schedule" in err
    assert f"note: {runs} ran on: GPU not recorded" in err and f"note: {over} ran on: RTX 4090" in err
    assert "WARNING" not in err


def test_extra_column_for_an_analysis_system(runs, protocol):
    for task in lt.TASKS:
        for seed in (0, 1):
            write_run(runs, protocol["_sha256"], task, "xclap", seed, 99.0, 98.0, analysis=True)
    assert "xclap" not in lt.from_runs(runs)["EN-DE"]                      # Table 2 alone: left out
    stats = lt.from_runs(runs, lt.SYSTEMS + ["xclap"])
    assert stats["EN-DE"]["xclap"]["uar"][0] == 99.0
    doc = lt.document(stats, "test setting", "runs", ["xclap"])
    assert r"\begin{tabular}{ll ccccccc}" in doc and r"\textbf{xclap (ours)}" in doc
    assert r"\multirow{2}{*}{EN$\to$DE} & Repro. & 50.5\pmstd{0.7}" in doc
    assert r"& 99.0\pmstd{0.0} \\" in doc and r"\textbf{99.0}" not in doc  # no paper number: never bold
    assert r" & Paper & 52.2 & 88.2 & 94.6 & 92.7 & 90.9 & 97.2 & -- \\" in doc
    assert "xclap (ours): the thesis method" in doc


def test_summary_with_exact_averages():
    stats = {t: {s: {"uar": [60.0, 1.0, 5], "f1": [59.94, 1.0, 5]} for s in lt.SYSTEMS} for t in lt.TASKS}
    stats["_avg"] = {"proposed": {"f1": 59.96}}                  # the rounded means would give 59.9
    doc = lt.document(stats, "", "summary")
    f1 = doc[doc.index(r"\label{tab:f1}"):]
    # Baseline 1 59.9 is above the paper's 58.2, so bold; Proposed takes the exact 59.96 -> 60.0
    assert r"\multirow{2}{*}{Avg.} & Repro. & \textbf{59.9} & 59.9 & 60.0 & 59.9" in f1
