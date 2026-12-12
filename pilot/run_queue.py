"""Run pilot jobs on several GPUs from one shared priority queue, within a session time budget.

Each free GPU takes the first job (in priority order) whose dependencies are done, as long as at least
--min-left-h remain before the deadline. At the deadline every running job is killed, so the caller
always has time to analyse and save. Nothing finished is lost: 08_generate.py saves each draw as it
finishes and resumes from there, and run_arm.sh skips outputs that already exist. A job is one
`run_arm.sh` call with a STEPS setting; a failed job is logged and the queue moves on. Per-job logs
(with progress lines) go to <results>/logs/, which Kaggle keeps.

    python run_queue.py --t0 <unix time the session started> --deadline-h 11.2 --gpus 0 1

Rerun the same command in a new session to continue.
"""
import argparse
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

# (job id, arm, STEPS, estimated hours on one T4, job ids that must finish first, extra env). Priority order.
# Measured on Kaggle T4 (sessions 1-2): dense C3 math 2.2-2.5 h per arm; C1 2.4-3.3 h (dense hits the cap on
# 95% of thinking-on answers, ~170 tokens/s); compact C3 runs at ~155 tokens/s and finished only ~200 of 400
# draws in 9 h. Estimates only set the order of magnitude shown in the log.
#
# Session 3 plan: (1) dense_sham under C1, the control for the edit's thinking-on loop repair; (2) a compact
# screen: C3 on the 64-item C1 subset (= the first 64 dev items, so seeds equal dense C3 sample 0), plus
# facts and loss; (3) compact arms under C1 (does the repair survive pruning?). A screen and the C1 job of the
# same arm never run at the same time (dependency), so an arm is built only once.
#
# Session 4 plan (added 2026-12-06): experiment 1 first (12_forced_closure.py on the 64 saved dense C1
# traces, about 1,200 short forced answers plus 2 x 232 continuations of up to 8,192 thinking tokens), then
# whatever session 3 left unfinished. Arms are built by the notebook before the queue starts.
SCREEN = {"MATH_DATA": "data/math_c1_subset.jsonl", "SAMPLES": "1"}
WIDTH_ARMS = [f"w_{fam}{w}" for w in (896, 1792, 2688) for fam in ("prefix", "norm", "suffix")] + [
    f"w_rand{w}s{s}" for w in (896, 1792, 2688) for s in (11, 22, 33)]  # names as in 14_width_masks.py
ACT_ARMS = [f"w_act{w}" for w in (896, 1792, 2688)] + [f"w_actm1792s{s}" for s in (11, 22, 33)]
JOBS = [
    ("dense:x1forced", "dense", "x1forced", 0.8, [], {}),
    ("dense_edit:x1free", "dense_edit", "x1free", 2.5, [], {}),
    # Added 2026-12-07: 72% of dense forced answers hit the 2,048-token answer cap (STATUS Result 8); continue
    # those to 8,192. About 855 continuations of up to 6,144 tokens after ~9k-token prefixes.
    ("dense:x1forcedlong", "dense", "x1forcedlong", 5.0, ["dense:x1forced"], {}),
    ("dense:x1free", "dense", "x1free", 3.0, ["dense:x1forced"], {}),
] + [
    # Added 2026-12-08: prefix utility (Harness v5 step 6). Loss only (10_nll_bytes.py, fp32) on MLP-width arms:
    # first / last / top-norm / random w neurons per layer at w = 896, 1792, 2688 (14_width_masks.py). Each arm
    # is built, scored and deleted; a few minutes each. Report: 15_width_report.py.
    (f"{arm}:nll", arm, "nll g24" if arm == "w_prefix1792" else "nll", 0.15, [], {}) for arm in WIDTH_ARMS
] + [
    # Added 2026-12-08, harness v6 addendum (STATUS "Harness v6"): activity sort key (16_activity_key.py), then
    # activation-ranked masks at all widths and three activity-matched masks at 1,792 (loss only), a 24-prompt
    # greedy generation check on dense / half prefix / half activity, and the index-896 boundary screen with its
    # variance pilot (17_boundary_screen.py, in-memory masks, ~0.5 h).
    ("w_key", "w_key", "key", 0.3, [], {}),
    ("dense:g24", "dense", "g24", 0.1, [], {}),
] + [
    (f"{arm}:nll", arm, "nll g24" if arm == "w_act1792" else "nll", 0.15, ["w_key"], {}) for arm in ACT_ARMS
] + [
    ("w_screen", "w_screen", "screen", 0.5, ["w_key"], {}),
] + [
    ("dense:c1", "dense", "c1 nll", 3.3, [], {}),                 # done in session 2 (skipped if outputs exist)
    ("dense_edit:c1", "dense_edit", "c1 nll", 2.6, [], {}),       # done in session 2
    ("dense_sham:c1", "dense_sham", "c1 nll", 3.3, [], {}),
    ("c_maxrank:screen", "c_maxrank", "c3 facts nll", 3.0, [], SCREEN),
    ("c_maxrank_edit:screen", "c_maxrank_edit", "c3 facts nll", 3.0, [], SCREEN),
    ("c_maxrank_edit:c1", "c_maxrank_edit", "c1", 3.6, ["c_maxrank_edit:screen"], {}),
    ("c_maxrank:c1", "c_maxrank", "c1", 3.6, ["c_maxrank:screen"], {}),
    ("dense_sham", "dense_sham", "c3 facts nll", 2.5, [], {}),
    ("c_maxrank_sham:screen", "c_maxrank_sham", "c3 facts nll", 3.0, [], SCREEN),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t0", type=float, default=time.time(), help="session start (unix seconds)")
    ap.add_argument("--deadline-h", type=float, default=11.2, help="kill running jobs at this session hour")
    ap.add_argument("--min-left-h", type=float, default=0.75, help="start no job with less time than this left")
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these job ids")
    ap.add_argument("--dry-run", type=float, default=0.0,
                    help="testing: sleep est_hours*3600*X seconds instead of running run_arm.sh")
    args = ap.parse_args()

    jobs = [j for j in JOBS if args.only is None or j[0] in args.only]
    # defer_jobs.txt next to this script (one job id per line): those jobs go to the end, in their own order.
    # Used when another machine runs them at the same time (e.g. Colab takes the width jobs while Kaggle runs).
    defer_file = Path(__file__).with_name("defer_jobs.txt")
    if defer_file.exists():
        defer = {s.strip() for s in defer_file.read_text().splitlines() if s.strip() and not s.startswith("#")}
        jobs = [j for j in jobs if j[0] not in defer] + [j for j in jobs if j[0] in defer]
        print(f"deferred to the end ({defer_file.name}): {sum(j[0] in defer for j in jobs)} jobs", flush=True)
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
                jid, _, _, est, deps, _ = j
                if any(status.get(d) != "ok" for d in deps):
                    continue
                if now + args.min_left_h > args.deadline_h:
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
            jid, arm, steps, est, _, extra = j
            say(f"GPU {gpu}: start {jid} (est {est} h)")
            t = time.time()
            killed = False
            if args.dry_run:
                time.sleep(est * t_scale)
                rc = 0
            else:
                env = dict(os.environ, STEPS=steps, C1="0", **extra)
                with open(logs / f"{jid.replace(':', '__')}.log", "a", encoding="utf-8") as f:
                    proc = subprocess.Popen(["bash", "run_arm.sh", arm, gpu, "--keep"], env=env, stdout=f,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                    rc, killed = None, False
                    while rc is None:
                        try:
                            rc = proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            if not killed and (time.time() - args.t0) / 3600 >= args.deadline_h:
                                say(f"GPU {gpu}: deadline, stopping {jid} (finished draws are saved)")
                                os.killpg(proc.pid, signal.SIGTERM)
                                killed = True
                                try:
                                    rc = proc.wait(timeout=90)
                                except subprocess.TimeoutExpired:
                                    os.killpg(proc.pid, signal.SIGKILL)
                                    rc = proc.wait()
            with lock:
                status[jid] = "stopped at deadline" if killed else ("ok" if rc == 0 else f"failed (rc {rc})")
            say(f"GPU {gpu}: {status[jid]} {jid} after {(time.time() - t) / t_scale:.2f} h")

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for j in pending:
        status[j[0]] = "not started: out of time or dependency not ok"
    say("summary:")
    for j in jobs:
        print(f"   {j[0]:20s} {status.get(j[0], '?')}", flush=True)


if __name__ == "__main__":
    main()
