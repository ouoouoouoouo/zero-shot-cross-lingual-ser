"""LaTeX tables (UAR and Macro-F1) comparing the reproduction with Table 2 of the paper.

    python scripts/latex_table.py runs > reports/known_results.tex
    python scripts/latex_table.py runs_sens --setting "fine-tuned layer selection, post hoc" > reports/table_sens.tex
    python scripts/latex_table.py runs_sens+runs_grl \
        --setting "fine-tuned layer selection and GRL warm-up, post hoc" > reports/table_grl.tex
    python scripts/latex_table.py runs_sens+runs_grl+runs_xclap --extra xclap \
        --setting "fine-tuned layers, GRL warm-up; post hoc" > reports/table_xclap.tex

Reads <runs>/<task>/<system>_seed*/run.json (same protocol hash as configs/protocol.yaml,
Table 2 systems only; like collect_results.py it warns when the runs were trained with
different hyper-parameters; "a+b" overlays directory b on a, see from_runs) and writes a
standalone document with two tables. Each task
has two rows, reproduction (mean ± std over seeds) and paper; a reproduction cell is bold
when it is higher than the paper (compared as printed, one decimal rounded half up).

--summary builds the tables from a JSON of already aggregated numbers instead
({task: {system: {uar: [mean, std, n], f1: [...]}}}). Its means are usually rounded
already, so a cell can come out 0.1 off; build the final table from the run files.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["EN-DE", "CN-DE", "FR-DE", "EN-FR", "CN-FR", "DE-FR", "EN-CN", "DE-CN", "FR-CN"]
SYSTEMS = ["baseline1", "baseline2", "proposed", "proposed_no_spk", "proposed_no_supcon", "upper_bound"]
HEADER = ["Baseline 1", "Baseline 2", "Proposed", r"w/o $L_{\mathrm{SpkAdv}}$", r"w/o $L_{\mathrm{SupCLR}}$",
          "Upper Bound"]
# Table 2 of Mi, Ma & Toda (arXiv:2606.06200): (UAR, F1) per task, in SYSTEMS order
PAPER = {
    "EN-DE": [(52.23, 43.11), (88.19, 88.68), (94.64, 94.36), (92.66, 93.00), (90.87, 91.81), (97.22, 97.67)],
    "CN-DE": [(85.42, 86.66), (88.54, 89.25), (94.44, 95.21), (91.67, 92.58), (88.89, 89.73), (97.22, 97.06)],
    "FR-DE": [(73.91, 75.17), (80.95, 80.29), (88.89, 89.73), (86.31, 86.31), (83.53, 83.67), (95.44, 95.44)],
    "EN-FR": [(45.83, 39.81), (70.83, 68.04), (77.08, 75.35), (75.00, 74.41), (72.92, 70.59), (87.50, 84.42)],
    "CN-FR": [(72.92, 75.74), (79.17, 77.21), (85.42, 86.86), (83.33, 85.08), (79.17, 80.43), (89.58, 91.14)],
    "DE-FR": [(47.92, 47.96), (68.75, 68.81), (75.00, 72.84), (72.92, 71.64), (70.83, 70.49), (81.25, 78.00)],
    "EN-CN": [(58.36, 56.19), (71.14, 70.90), (78.07, 77.92), (76.21, 75.17), (73.21, 72.48), (97.07, 97.08)],
    "DE-CN": [(48.79, 50.11), (53.64, 53.07), (73.86, 73.48), (71.71, 71.98), (64.93, 64.18), (91.79, 91.70)],
    "FR-CN": [(50.07, 49.38), (57.64, 56.98), (72.93, 71.87), (71.21, 71.09), (67.36, 66.89), (90.21, 90.21)],
}
PAPER_AVG = [(59.49, 58.24), (73.21, 72.58), (82.26, 81.96), (80.11, 80.14), (76.86, 76.70), (91.92, 91.41)]
# analysis systems that --extra can add as columns after the six of Table 2 (no paper numbers)
EXTRA_HEADER = {"xclap": "xclap (ours)"}
EXTRA_NOTE = {"xclap": r"xclap (ours): the thesis method (KL contrastive loss over cross-language pairs on a projection "
                       r"head, nearest class centroid, no CE), with the data, splits, batches and backbone of Proposed."}


def r1(x):
    """One decimal, half up (avoids binary round-half-even surprises such as 60.45 -> 60.4)."""
    return str(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def differing(hps):
    """Names of the hyper-parameters whose values are not the same in all the dicts `hps`."""
    return sorted(k for k in set().union(*hps) if len({json.dumps(h.get(k), sort_keys=True) for h in hps}) > 1)


def read_runs(runs_dir, systems=SYSTEMS):
    """One directory: ({(task, system): {uar|f1: [one value per seed]}}, {(task, system): [hparams
    without the seed]}, {GPU names}). Warns when the runs use different hyper-parameters."""
    sys.path.insert(0, str(ROOT))
    from xlser.protocol import load_protocol
    sha = load_protocol(ROOT / "configs/protocol.yaml")["_sha256"]
    vals, hps, gpus = defaultdict(lambda: defaultdict(list)), defaultdict(list), set()
    for f in sorted(Path(runs_dir).glob("*/*/run.json")):
        r = json.loads(f.read_text())
        if r["protocol_sha256"] != sha or r.get("dev") or r["system"] not in systems:
            continue
        for m in ("uar", "f1"):
            vals[(r["task"], r["system"])][m].append(r["target_test"][m])
        hps[(r["task"], r["system"])].append({k: v for k, v in r["hparams"].items() if k != "seed"})
        gpus.add(r.get("device_name") or "GPU not recorded")
    if not vals:
        sys.exit(f"no Table 2 run.json under {runs_dir} with the current protocol hash")
    keys = differing([h for hs in hps.values() for h in hs])
    if keys:
        groups = defaultdict(set)
        for (task, system), hs in hps.items():
            for h in hs:
                groups[hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()].add(f"{task}/{system}")
        print(f"WARNING: runs use different hyper-parameters (differ in: {', '.join(keys)}):", file=sys.stderr)
        for h, runs in groups.items():
            print(f"  {h[:12]}: {sorted(runs)}", file=sys.stderr)
    return vals, hps, gpus


def from_runs(spec, systems=SYSTEMS):
    """{task: {system: {uar|f1: [mean, std (ddof 1), n]}}} over the seeds in a runs directory.

    `spec` may join directories with '+': a later directory replaces the cells (task, system) it
    has, e.g. runs_sens+runs_grl, where the GRL warm-up re-ran only the two systems with a speaker
    adversary and the others come from runs_sens. A note on stderr names the replaced cells, the
    hyper-parameters in which they differ from the cells they replace, and each directory's GPUs."""
    vals, hps, dirs = {}, {}, str(spec).split("+")
    for i, d in enumerate(dirs):
        v, h, gpus = read_runs(d, systems)
        if i:
            replaced, added = [c for c in v if c in vals], [c for c in v if c not in vals]
            keys = sorted({k for c in replaced for k in differing(hps[c] + h[c])})
            print(f"note: {d} replaces {len(replaced)} cells of {'+'.join(dirs[:i])} "
                  f"({', '.join(sorted({s for _, s in replaced})) or '-'})" + (f" and adds {len(added)}" if added else "")
                  + f"; the replaced cells differ in: {', '.join(keys) or 'nothing'}", file=sys.stderr)
        if len(dirs) > 1:
            print(f"note: {d} ran on: {', '.join(sorted(gpus))}", file=sys.stderr)
        vals.update(v)
        hps.update(h)
    out = defaultdict(dict)
    for (task, system), v in vals.items():
        for m in ("uar", "f1"):
            x = np.array(v[m])
            out[task].setdefault(system, {})[m] = [x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0, len(x)]
    return out


def cells(means, stds, paper=None):
    """Formatted cells of one row; None -> --. With `paper`, a cell is bold when it is higher
    than the paper's number in the same column, compared as printed (so equal-looking cells
    are never bold)."""
    out = []
    for i, (m, sd) in enumerate(zip(means, stds)):
        if m is None:
            out.append("--")
            continue
        higher = paper is not None and paper[i] is not None and Decimal(r1(m)) > Decimal(r1(paper[i]))
        txt = rf"\textbf{{{r1(m)}}}" if higher else r1(m)
        out.append(txt + (rf"\pmstd{{{r1(sd)}}}" if sd is not None else ""))
    return out


def notes(n_seeds, extras=()):
    """Footnote lines of the UAR table (the F1 table refers to them)."""
    return [EXTRA_NOTE[e] for e in extras if e in EXTRA_NOTE] + [
        rf"Repro.: mean$\pm$std over {n_seeds} seeds; test sets: EMO-DB (DE) 38, CaFE (FR) 42, "
        r"ESD (CN) 1{,}400 utterances.",
        r"Bold: reproduction higher than the paper; Upper Bound is trained on the target language (not zero-shot).",
        r"MELD: 2 corrupt/missing files of the official release excluded (train 8{,}244, dev 896 utterances).",
        r"\#Speakers of the multilingual training sets differ from the paper "
        r"(e.g.\ 298 vs.\ 288 for $\ast\!\to$DE; cause unknown).",
    ]


def table(stats, metric, setting, footnotes, extras=()):
    mi = 0 if metric == "uar" else 1
    name = "UAR" if metric == "uar" else "Macro-F1"
    what = f"reproduction ({setting})" if setting else "reproduction"
    systems, n = SYSTEMS + list(extras), len(SYSTEMS) + len(extras)
    headers = HEADER + [EXTRA_HEADER.get(e, e) for e in extras]
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{{name} on the target-language test sets: {what} vs.\ paper (\%).}}",
             rf"\label{{tab:{metric}}}", r"\small", rf"\setlength{{\tabcolsep}}{{{4 if n <= 6 else 3}pt}}",
             r"\begin{tabular}{ll " + "c" * n + "}", r"\toprule",
             r"\textbf{Task} & & " + " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\", r"\midrule"]
    per_system, missing = defaultdict(list), False
    for k, task in enumerate(TASKS):
        src, tgt = task.split("-")
        means, stds = [], []
        for s in systems:
            c = stats.get(task, {}).get(s, {}).get(metric)
            missing |= c is None
            means.append(None if c is None else c[0])
            stds.append(None if c is None or c[2] < 2 else c[1])
            if c is not None:
                per_system[s].append(c[0])
        paper = [p[mi] for p in PAPER[task]] + [None] * len(extras)
        lines.append(rf"\multirow{{2}}{{*}}{{{src}$\to${tgt}}} & Repro. & " + " & ".join(cells(means, stds, paper))
                     + r" \\")
        lines.append(r" & Paper & " + " & ".join(cells(paper, [None] * n)) + r" \\")
        if k in (2, 5):
            lines.append(r"\midrule")
        elif k < len(TASKS) - 1:
            lines.append(r"\addlinespace[2pt]")
    avg = [np.mean(per_system[s]) if len(per_system[s]) == len(TASKS) else None for s in systems]
    if "_avg" in stats:  # --summary with exact averages (the means above are rounded already)
        avg = [stats["_avg"].get(s, {}).get(metric, a) for s, a in zip(systems, avg)]
    footnotes = footnotes + ([r"-- : not run (Avg.\ needs all nine tasks)."] if missing else [])
    paper_avg = [p[mi] for p in PAPER_AVG] + [None] * len(extras)
    lines += [r"\midrule",
              r"\multirow{2}{*}{Avg.} & Repro. & " + " & ".join(cells(avg, [None] * n, paper_avg)) + r" \\",
              r" & Paper & " + " & ".join(cells(paper_avg, [None] * n)) + r" \\",
              r"\bottomrule", r"\end{tabular}",
              "",  # paragraph break: the footnote goes under the table, not beside it
              r"\vspace{2pt}",
              r"{\footnotesize " + "\\\\\n".join(footnotes) + "}",
              r"\end{table}"]
    return "\n".join(lines)


def document(stats, setting, source, extras=(), extra_notes=()):
    ns = sorted({c[m][2] for k, t in stats.items() if k != "_avg" for c in t.values() for m in c})
    n_seeds = str(ns[0]) if len(ns) == 1 else f"{ns[0]}--{ns[-1]}" if ns else "0"
    return "\n".join([
        r"\documentclass{article}",
        r"\usepackage[margin=2cm]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage{multirow}",
        "",
        "% 小字的標準差",
        r"\newcommand{\pmstd}[1]{{\scriptsize$\pm$#1}}",
        "",
        r"\begin{document}",
        "",
        "% " + "=" * 64,
        "% Zero-shot cross-lingual SER (Mi, Ma & Toda, arXiv:2606.06200)",
        f"% Table 2：復現 vs 論文，9 個 task × {6 + len(extras)} 個系統（UAR、Macro-F1 各一張）"
        + (f"，{setting}" if setting else ""),
        f"% 復現為 {n_seeds.replace('--', '-')} seeds 平均；由 scripts/latex_table.py 產生，來源：{source}",
        "% " + "=" * 64,
        table(stats, "uar", setting, list(extra_notes) + notes(n_seeds, extras), extras),
        "",
        table(stats, "f1", setting, [r"Same runs and notes as Table~\ref{tab:uar}."], extras),
        "",
        r"\end{document}",
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", default="runs")
    ap.add_argument("--summary", help="JSON {task: {system: {uar: [mean, std, n], f1: [...]}}} instead of run files")
    ap.add_argument("--setting", default="", help='shown in the captions, e.g. "fine-tuned layer selection, post hoc"')
    ap.add_argument("--extra", nargs="*", default=[], help="analysis systems added as columns, e.g. xclap")
    ap.add_argument("--note", action="append", default=[], help="a footnote line put first (LaTeX); repeatable")
    a = ap.parse_args()
    if a.summary:
        stats = json.loads(Path(a.summary).read_text())
        source = f"{a.summary}（伺服器印出的彙總值" + ("；Avg. 為 run.json 算出的平均）" if "_avg" in stats
                                                     else "，平均已四捨五入）")
    else:
        stats = from_runs(a.runs, SYSTEMS + a.extra)
        source = " + ".join(f"{d}/*/*/run.json" for d in a.runs.split("+"))
    print(document(stats, a.setting, source, a.extra, a.note))


if __name__ == "__main__":
    main()
