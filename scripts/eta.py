"""Progress and estimated time to finish for a scripts/launch.py batch.

    python scripts/eta.py logs/batch_1201
    python scripts/eta.py logs/batch_1201 --spec sampler-diag DE layer-dev target FR target CN   # older batches

The job list comes from <logdir>/jobs.txt (written by launch.py) or, for a batch
started before launch.py saved it, from --spec (the same arguments given to
scripts/jobs.py). Durations of finished jobs come from <logdir>/ledger.tsv when
present, otherwise from the per-evaluation `sec` fields in each job's log (this
leaves out model loading and the final target evaluation, so it underestimates
slightly). Unfinished jobs are estimated from finished jobs of the same kind
(same output directory, task, system and layer tag, falling back to coarser
groups), and the queue is simulated over the GPUs in job order.
"""
import argparse
import heapq
import json
import re
import shlex
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml


def parse(cmd):
    t = shlex.split(cmd)
    get = lambda flag, default="": t[t.index(flag) + 1] if flag in t else default
    sets = " ".join(t[t.index("--set") + 1:]) if "--set" in t else ""
    steps = re.search(r"max_steps=(\d+)", sets)
    return {"out": get("--out", "runs"), "task": get("--task"), "system": get("--system"), "tag": get("--tag"),
            "max_steps": int(steps.group(1)) if steps else None}


def log_state(path):
    """(status, seconds from eval records, last step)"""
    if not path.exists():
        return "pending", 0.0, 0
    secs, step, text = 0.0, 0, path.read_text(errors="replace")
    for line in text.splitlines():
        if line.startswith('{"step"'):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            secs += r.get("sec", 0.0)
            step = r["step"]
    if "target test UAR" in text:
        return "done", secs, step
    if "Traceback (most recent call last)" in text:
        return "failed", secs, step
    return "running", secs, step


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logdir", type=Path)
    ap.add_argument("--spec", nargs="+", help="arguments given to scripts/jobs.py (if jobs.txt is missing)")
    ap.add_argument("--gpus", type=int, help="number of GPUs (default: as seen in ledger.tsv, else 4)")
    a = ap.parse_args()

    if (a.logdir / "jobs.txt").exists():
        cmds = [l for l in (a.logdir / "jobs.txt").read_text().splitlines() if l.strip()]
    elif a.spec:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import contextlib, io  # noqa: E401
        import jobs
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            jobs.main(list(a.spec) + ["--no-wandb"])
        cmds = [l for l in buf.getvalue().splitlines() if l.strip()]
    else:
        sys.exit(f"{a.logdir / 'jobs.txt'} missing: pass --spec with the scripts/jobs.py arguments")

    default_steps = yaml.safe_load(open("configs/train.yaml"))["max_steps"]
    ledger, gpus_seen = {}, set()
    if (a.logdir / "ledger.tsv").exists():
        for line in (a.logdir / "ledger.tsv").read_text().splitlines():
            ev, i, gpu, t, rc = (line.split("\t") + [""])[:5]
            ledger.setdefault(int(i), {})[ev] = (float(t), rc)
            gpus_seen.add(gpu)
    n_gpus = a.gpus or len(gpus_seen) or 4
    now = time.time()

    jobs_info = []
    for i, cmd in enumerate(cmds):
        j = parse(cmd)
        status, secs, step = log_state(a.logdir / f"{i:03d}.log")
        led = ledger.get(i, {})
        if "end" in led:
            status = "done" if led["end"][1] in ("0", "") and status != "failed" else "failed"
        elapsed = (led["end"][0] if "end" in led else now) - led["start"][0] if "start" in led else secs
        j.update(i=i, status=status, elapsed=elapsed, progress=step / (j["max_steps"] or default_steps))
        jobs_info.append(j)

    groups = [lambda j: (j["out"], j["task"], j["system"], j["tag"]), lambda j: (j["out"], j["task"], j["system"]),
              lambda j: (j["out"], j["system"]), lambda j: (j["out"],), lambda j: ()]
    done_by = [defaultdict(list) for _ in groups]
    for j in jobs_info:
        if j["status"] == "done":
            for g, key in zip(done_by, groups):
                g[key(j)].append(j["elapsed"])

    def estimate(j):
        for g, key in zip(done_by, groups):
            if g.get(key(j)):
                return sum(g[key(j)]) / len(g[key(j)])
        return None

    counts = defaultdict(lambda: defaultdict(int))
    for j in jobs_info:
        counts[j["out"]][j["status"]] += 1
    print(f"{a.logdir}: {len(jobs_info)} jobs on {n_gpus} GPUs")
    print(f"  {'output dir':16s} {'done':>5s} {'running':>8s} {'pending':>8s} {'failed':>7s}  mean min / finished job")
    for out, c in counts.items():
        d = done_by[3].get((out,), [])
        mean = f"{sum(d) / len(d) / 60:6.1f}" if d else "     –"
        print(f"  {out:16s} {c['done']:5d} {c['running']:8d} {c['pending']:8d} {c['failed']:7d}  {mean}")
    failed = [j for j in jobs_info if j["status"] == "failed"]
    for j in failed[:10]:
        print(f"  FAILED {j['i']:03d}.log  {j['task']} {j['system']} {j['tag']}")

    if not done_by[-1].get(()):
        print("\nno finished job yet: wait until the first jobs finish for an estimate")
        return
    # simulate the queue: running jobs first, then pending jobs in order
    heap = []
    for j in jobs_info:
        if j["status"] == "running":
            heapq.heappush(heap, max(0.0, (estimate(j) or 0) - j["elapsed"]))
    while len(heap) < n_gpus:
        heapq.heappush(heap, 0.0)
    finish_by_out = defaultdict(float)
    for j in jobs_info:
        if j["status"] == "running":
            finish_by_out[j["out"]] = max(finish_by_out[j["out"]], max(0.0, (estimate(j) or 0) - j["elapsed"]))
    for j in jobs_info:
        if j["status"] != "pending":
            continue
        start = heapq.heappop(heap)
        end = start + (estimate(j) or 0)
        heapq.heappush(heap, end)
        finish_by_out[j["out"]] = max(finish_by_out[j["out"]], end)
    total = max(heap)
    fmt = lambda s: time.strftime("%m-%d %H:%M", time.localtime(now + s))
    print(f"\nestimated remaining: {total / 3600:.1f} h  -> all done around {fmt(total)}")
    for out, s in finish_by_out.items():
        print(f"  {out:16s} done around {fmt(s)}  (in {s / 3600:.1f} h)")
    if not ledger:
        print("  (no ledger.tsv: durations from log `sec` fields, slightly underestimated)")


if __name__ == "__main__":
    main()
