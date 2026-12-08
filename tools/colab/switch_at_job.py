"""Run on the Colab VM (detached): when a given queue job ends, restart the pilot run with the scripts uploaded since.

The running run_queue.py holds its job list in memory, so new jobs or fixed scripts only take effect after a
restart. Restarting mid-job loses the in-flight requests; this waits for a job boundary instead. Finished jobs are
skipped by the restarted queue (their outputs exist) and unfinished ones resume from their .part files.

    upload the new scripts.zip to /content/scripts.zip, then
    nohup python -u /content/switch_at_job.py dense_edit:x1free > /content/switch.log 2>&1 &

The new run writes the same files as the old one (/content/pilot_run.log, pilot_run.pid, queue.log), so
tools/colab/run_pilot.ps1 keeps monitoring it. The old run's log is kept as /content/pilot_run.<time>.log.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import time

job = sys.argv[1]
deadline_h = os.environ.get("PILOT_DEADLINE_H", "11.2")
old = int(open("/content/pilot_run.pid").read().strip())
print(f"{time.ctime()}: waiting for {job} to end (old run pid {old})", flush=True)
while True:
    q = open("/content/queue.log").read() if os.path.exists("/content/queue.log") else ""
    m = re.search(rf"GPU \d+: (\S.*) {re.escape(job)} after [\d.]+ h", q)
    if m:
        break
    if not os.path.exists(f"/proc/{old}"):
        print(f"{time.ctime()}: the old run ended before {job} did; nothing switched", flush=True)
        raise SystemExit(1)
    time.sleep(20)
print(f"{time.ctime()}: {job} ended ({m.group(1)}); restarting", flush=True)
os.kill(old, signal.SIGKILL)  # first, so it does not go on to the analysis cells
for pat in ("run_queue.py", "run_arm.sh", "12_forced_closure.py", "08_generate.py", "10_nll_bytes.py", "EngineCore"):
    subprocess.run(["pkill", "-9", "-f", pat])
shutil.copy("/content/pilot_run.log", f"/content/pilot_run.{time.strftime('%H%M')}.log")
only = os.environ.get("PILOT_ONLY", "")
subprocess.run(f"rm -f /content/results_final.zip; PILOT_DEADLINE_H={deadline_h} PILOT_ONLY={only} "
               "nohup python -u /content/pilot_run.py "
               "> /content/pilot_run.log 2>&1 & echo $! > /content/pilot_run.pid", shell=True)
print(f"{time.ctime()}: switched, new run pid {open('/content/pilot_run.pid').read().strip()}", flush=True)
