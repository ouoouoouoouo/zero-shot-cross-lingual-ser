"""Run a list of shell commands, one at a time per GPU slot.

    python scripts/launch.py --gpus 0 1 2 3 < jobs.txt
    python scripts/launch.py --gpus 5 5 5 < jobs.txt      # three jobs at a time on GPU 5

Each line of stdin is one command; it runs with CUDA_VISIBLE_DEVICES set to the
GPU of a free slot (a GPU id listed n times gives n slots on that GPU). Output
goes to <logdir>/<line number>.log. The job list is saved as <logdir>/jobs.txt
and start / end times as <logdir>/ledger.tsv (used by scripts/eta.py; the GPU
column holds the slot label, e.g. 5.0 / 5.1 / 5.2 when GPU 5 has three slots).
Exits non-zero if any job failed.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", nargs="+", required=True, help="GPU ids; repeat an id to run several jobs on it at once")
ap.add_argument("--logdir", default="logs")
a = ap.parse_args()

jobs = [l.strip() for l in sys.stdin if l.strip() and not l.startswith("#")]
logdir = Path(a.logdir)
logdir.mkdir(parents=True, exist_ok=True)
(logdir / "jobs.txt").write_text("\n".join(jobs) + "\n")
ledger = open(logdir / "ledger.tsv", "a", buffering=1)
labels = [g if a.gpus.count(g) == 1 else f"{g}.{a.gpus[:k].count(g)}" for k, g in enumerate(a.gpus)]
free, running, failed = list(range(len(a.gpus))), {}, []


def note(event, i, slot, rc=""):
    ledger.write(f"{event}\t{i}\t{labels[slot]}\t{time.time():.0f}\t{rc}\n")


def finish(slot, p, cmd, i):
    note("end", i, slot, p.returncode)
    if p.returncode:
        failed.append(cmd)


for i, cmd in enumerate(jobs):
    while not free:
        for slot, (p, c, j) in list(running.items()):
            if p.poll() is not None:
                finish(slot, p, c, j)
                del running[slot]
                free.append(slot)
        time.sleep(2)
    slot = free.pop(0)
    log = open(logdir / f"{i:03d}.log", "w")
    print(f"[gpu {labels[slot]}] ({i + 1}/{len(jobs)}) {cmd}", flush=True)
    note("start", i, slot)
    running[slot] = (subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpus[slot]}), cmd, i)
for slot, (p, c, j) in running.items():
    p.wait()
    finish(slot, p, c, j)
print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed")
for c in failed:
    print("FAILED:", c)
sys.exit(1 if failed else 0)
