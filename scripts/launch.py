"""Run a list of shell commands, one at a time per GPU slot.

    python scripts/launch.py --gpus 0 1 2 3 < jobs.txt
    python scripts/launch.py --gpus 5 5 5 < jobs.txt      # three jobs at a time on GPU 5
    python scripts/launch.py --gpus 4 4 5 5 5 --wait-minutes 10 --need-gb 12 < jobs.txt   # queue behind others

Each line of stdin is one command; it runs with CUDA_VISIBLE_DEVICES set to the
GPU of a free slot (a GPU id listed n times gives n slots on that GPU) and
CUDA_DEVICE_ORDER=PCI_BUS_ID unless already set, so the ids are nvidia-smi's.
Output goes to <logdir>/<line number>.log. The job list is saved as <logdir>/jobs.txt
and start / end times as <logdir>/ledger.tsv (used by scripts/eta.py; the GPU
column holds the slot label, e.g. 5.0 / 5.1 / 5.2 when GPU 5 has three slots).
Exits non-zero if any job failed.

Queueing behind other people's jobs (nvidia-smi is asked every --poll seconds):
  --wait-minutes M  the first job on a GPU starts only after the GPU has been idle (at most
                    --idle-gb used, i.e. nobody else's job on it) for M minutes in a row, so a short
                    gap between someone else's jobs does not count. Each GPU opens on its own.
  --need-gb X       every start on a GPU needs X GB free at that moment, and starts on one GPU are at
                    least --start-gap seconds apart (the memory of a job just started shows up first).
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
ap.add_argument("--wait-minutes", type=float, default=0, help="queue until each GPU has been idle this long")
ap.add_argument("--idle-gb", type=float, default=2, help="a GPU with at most this much memory in use counts as idle")
ap.add_argument("--need-gb", type=float, default=0, help="free memory every start needs (0 = no check)")
ap.add_argument("--start-gap", type=float, default=90, help="seconds between two starts on one GPU when queueing")
ap.add_argument("--poll", type=float, default=30, help="seconds between nvidia-smi checks when queueing")
a = ap.parse_args()

jobs = [l.strip() for l in sys.stdin if l.strip() and not l.startswith("#")]
logdir = Path(a.logdir)
logdir.mkdir(parents=True, exist_ok=True)
(logdir / "jobs.txt").write_text("\n".join(jobs) + "\n")
ledger = open(logdir / "ledger.tsv", "a", buffering=1)
labels = [g if a.gpus.count(g) == 1 else f"{g}.{a.gpus[:k].count(g)}" for k, g in enumerate(a.gpus)]
free, running, failed = list(range(len(a.gpus))), {}, []
since, opened, last_start, last_msg = {}, set(), {}, 0.0


def note(event, i, slot, rc=""):
    ledger.write(f"{event}\t{i}\t{labels[slot]}\t{time.time():.0f}\t{rc}\n")


def finish(slot, p, cmd, i):
    note("end", i, slot, p.returncode)
    if p.returncode:
        failed.append(cmd)


def reap():
    for slot, (p, c, j) in list(running.items()):
        if p.poll() is not None:
            finish(slot, p, c, j)
            del running[slot]
            free.append(slot)


QUEUE = a.wait_minutes > 0 or a.need_gb > 0


def gpu_mem():
    """{nvidia-smi index: (used GB, free GB)}."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {f[0]: (float(f[1]) / 1024, float(f[2]) / 1024)
            for f in ([x.strip() for x in l.split(",")] for l in out.strip().splitlines())}


def ready_slot():
    """A free slot whose GPU may take a job now, or None."""
    global last_msg
    if not QUEUE:
        return free.pop(0) if free else None
    if not free:
        return None
    mem, now = gpu_mem(), time.time()
    for g in dict.fromkeys(a.gpus):
        if g in opened:
            continue
        if a.wait_minutes <= 0:  # --need-gb only: no waiting for an idle GPU
            opened.add(g)
            continue
        idle = g in mem and mem[g][0] <= a.idle_gb
        since[g] = (since.get(g) or now) if idle else None
        if idle and now - since[g] >= a.wait_minutes * 60:
            opened.add(g)
            print(time.strftime("%m-%d %H:%M ") + f"GPU {g} idle ({mem[g][0]:.1f} GB used) for {a.wait_minutes:g} min "
                  "-> starting jobs on it", flush=True)
    for slot in free:
        g = a.gpus[slot]
        if g in opened and mem.get(g, (0.0, 0.0))[1] >= a.need_gb and now - last_start.get(g, 0.0) >= a.start_gap:
            free.remove(slot)
            return slot
    if now - last_msg >= 600:
        print(time.strftime("%m-%d %H:%M ") + "waiting: " + ", ".join(
            f"GPU {g} {mem.get(g, (0, 0))[0]:.1f} GB used / {mem.get(g, (0, 0))[1]:.1f} GB free"
            + ("" if g in opened else " (not idle yet)") for g in sorted({a.gpus[s] for s in free})), flush=True)
        last_msg = now
    return None


for i, cmd in enumerate(jobs):
    while (slot := ready_slot()) is None:
        time.sleep(a.poll if QUEUE else 2)
        reap()
    log = open(logdir / f"{i:03d}.log", "w")
    print(f"[gpu {labels[slot]}] ({i + 1}/{len(jobs)}) {cmd}", flush=True)
    note("start", i, slot)
    last_start[a.gpus[slot]] = time.time()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": a.gpus[slot]}
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    running[slot] = (subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env=env), cmd, i)
for slot, (p, c, j) in running.items():
    p.wait()
    finish(slot, p, c, j)
print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed")
for c in failed:
    print("FAILED:", c)
sys.exit(1 if failed else 0)
