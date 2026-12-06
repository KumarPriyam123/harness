"""Run pilot jobs on several GPUs from one shared priority queue, within a session time budget.

Each free GPU takes the first job (in priority order) whose dependencies are done and whose estimated
duration still ends before the deadline. A job is one `run_arm.sh` call with a STEPS setting, so a
failed job is logged and the queue moves on. Logs go to <results>/logs/ (kept in Kaggle's output).

    python run_queue.py --t0 <unix time the session started> --deadline-h 11 --gpus 0 1

Skipped jobs are printed at the end; rerun the same command in a new session to finish them
(run_arm.sh skips outputs that already exist).
"""
import argparse
import os
import subprocess
import threading
import time
from pathlib import Path

# (job id, arm, STEPS, estimated hours on one T4, job ids that must finish first). Priority order.
# Estimates from the 2026-12-04 Kaggle run: C3 math ~2.2-2.5 h per arm, C1 ~1.5 h, facts ~1 min.
JOBS = [
    ("dense:c1", "dense", "c1 nll", 1.8, []),
    ("dense_edit:c1", "dense_edit", "c1 nll", 1.8, []),
    ("c_maxrank", "c_maxrank", "c3 facts nll", 2.7, []),
    ("c_maxrank_edit", "c_maxrank_edit", "c3 facts nll", 2.7, []),
    ("dense_sham", "dense_sham", "c3 facts nll", 2.7, []),
    ("c_maxrank_sham", "c_maxrank_sham", "c3 facts nll", 2.7, []),
    ("c_random11", "c_random11", "c3 facts nll", 2.7, []),
    ("v193k", "v193k", "c3 facts nll", 2.7, []),
    ("c_maxrank:c1", "c_maxrank", "c1", 1.7, ["c_maxrank"]),
    ("c_maxrank_edit:c1", "c_maxrank_edit", "c1", 1.7, ["c_maxrank_edit"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t0", type=float, default=time.time(), help="session start (unix seconds)")
    ap.add_argument("--deadline-h", type=float, default=11.0, help="no job may be estimated to end after this")
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these job ids")
    ap.add_argument("--dry-run", type=float, default=0.0,
                    help="testing: sleep est_hours*3600*X seconds instead of running run_arm.sh")
    args = ap.parse_args()

    jobs = [j for j in JOBS if args.only is None or j[0] in args.only]
    logs = Path(os.environ.get("PILOT_RESULTS", "results")) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    pending = list(jobs)
    status = {}  # job id -> "running" | "ok" | "failed (rc)" | "skipped: ..."
    t_scale = args.dry_run * 3600 if args.dry_run else 3600

    def say(msg):
        print(f"[{(time.time() - args.t0) / t_scale:5.2f} h] {msg}", flush=True)

    def take():
        with lock:
            now = (time.time() - args.t0) / t_scale
            for j in pending:
                jid, _, _, est, deps = j
                if any(status.get(d) != "ok" for d in deps):
                    continue
                if now + est > args.deadline_h:
                    continue
                pending.remove(j)
                status[jid] = "running"
                return j
            return None

    def blocked_but_possible():
        with lock:  # a job waiting only on a dependency that is still running
            return any(any(status.get(d) == "running" for d in j[4]) for j in pending)

    def worker(gpu):
        while True:
            j = take()
            if j is None:
                if blocked_but_possible():
                    time.sleep(30 if not args.dry_run else 0.05)
                    continue
                return
            jid, arm, steps, est, _ = j
            say(f"GPU {gpu}: start {jid} (est {est} h)")
            t = time.time()
            if args.dry_run:
                time.sleep(est * t_scale)
                rc = 0
            else:
                env = dict(os.environ, STEPS=steps, C1="0")
                with open(logs / f"{jid.replace(':', '__')}.log", "a", encoding="utf-8") as f:
                    rc = subprocess.call(["bash", "run_arm.sh", arm, gpu, "--keep"], env=env,
                                         stdout=f, stderr=subprocess.STDOUT)
            with lock:
                status[jid] = "ok" if rc == 0 else f"failed (rc {rc})"
            say(f"GPU {gpu}: {status[jid]} {jid} after {(time.time() - t) / t_scale:.2f} h")

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for j in pending:
        status[j[0]] = "skipped: would pass deadline or dependency failed"
    say("summary:")
    for j in jobs:
        print(f"   {j[0]:20s} {status.get(j[0], '?')}", flush=True)


if __name__ == "__main__":
    main()
