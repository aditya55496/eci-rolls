#!/usr/bin/env python3
"""GitHub Actions pool worker (s1d-labs' runner pattern: free public-repo runners drain the hub's queues).

One matrix job of `.github/workflows/pool.yml` runs this. It only takes work that needs nothing but the hub token:
  fetch  public PDF path (any IP)      16 processes per job (network-bound: his "1 job = 16 workers")
  text   2027 text layer -> hints      2 processes
  ocr    ocr_any_task                  2 copies x 2 OCR processes on the runner's 4 CPUs (his UP runner setting;
                                       8 x 2 GB ran the VMs out of memory in his notes)
Never here: the Drive door / archive (Drive key stays on Modal), the captcha door (Indian IP: the codespace).
Slices: SCRAPE_JOB_INDEX = job x procs + p of SCRAPE_TOTAL_JOBS = jobs x procs; claims steal across slices and are
atomic, so the pool, Modal and the codespace share each queue without doing an item twice.
Logs are public: every task prints keys, counts and error codes only (audited 2026-12-01), never voter fields.
"""
import os
import subprocess
import sys
import time

import orchestrate as O
import registry as R

JOB, JOBS = int(os.environ.get("JOB", "0")), int(os.environ.get("JOBS", "1"))
DEADLINE = time.time() + float(os.environ.get("MAX_HOURS", "5.5")) * 3600
STATES = os.environ.get("ECI_STATES", "S28").split(",")
STAGES = (("fetch", ["fetch_runner.py"], 16, None), ("text", ["ssrtext_task.py"], 2, None),
          ("ocr", ["ocr_any_task.py"], 2, 2))


def drain(code, stage, script, procs, ocr_workers):
    proj = R.projects(code)[stage]
    left_h = max(0.1, (DEADLINE - time.time()) / 3600)
    env = dict(os.environ, FETCH_PROJECT=proj, SCRAPE_POOL_PROJECT=proj, SCRAPE_MAX_HOURS=f"{left_h:.3f}",
               ECI_DEADLINE=str(DEADLINE - 300))
    if ocr_workers:
        env["ECI_OCR_WORKERS"] = str(ocr_workers)
    ps = [subprocess.Popen([sys.executable] + script, env=dict(env, SCRAPE_JOB_INDEX=str(JOB * procs + p),
                                                              SCRAPE_TOTAL_JOBS=str(JOBS * procs)))
          for p in range(procs)]
    return [p.wait() for p in ps]


def main():
    idle = 0
    while time.time() < DEADLINE - 900 and idle < 3:
        busy = False
        for code in STATES:
            c = O.counts(code, [s for s, *_ in STAGES])
            for stage, script, procs, workers in STAGES:
                if O.busy(c[stage]):
                    busy = True
                    print(time.strftime("%H:%M:%S"), f"job {JOB}: {code} {stage} {c[stage]}", flush=True)
                    drain(code, stage, script, procs, workers)
        idle = 0 if busy else idle + 1
        if not busy:
            time.sleep(240)
    print(f"job {JOB}: done (idle {idle})", flush=True)


if __name__ == "__main__":
    main()
