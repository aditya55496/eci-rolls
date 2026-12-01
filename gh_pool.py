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
# OCR first (the biggest queue), then the stages that feed it
STAGES = (("ocr", ["ocr_any_task.py"], 2, 2), ("fetch", ["fetch_runner.py"], 16, None),
          ("text", ["ssrtext_task.py"], 2, None))
IDLE_EXIT_S = 1800        # stay alive through the gaps between stages (2026-12-01: jobs left after 12 idle minutes,
                          # just before 1,022 OCR items arrived)


def drain(code, stage, script, procs, ocr_workers):
    proj = R.projects(code)[stage]
    left_h = max(0.1, (DEADLINE - time.time()) / 3600)
    env = dict(os.environ, FETCH_PROJECT=proj, SCRAPE_POOL_PROJECT=proj, SCRAPE_MAX_HOURS=f"{left_h:.3f}",
               ECI_DEADLINE=str(DEADLINE - 300))
    if ocr_workers:
        env["ECI_OCR_WORKERS"] = str(ocr_workers)
    import threading
    rcs = [0] * procs

    def slot(p):
        # a task exits on its first empty claim; restart it in its own slot so the job never runs half-empty
        # (2026-12-01: one OCR copy quit, the job waited ~1 h on the other). 3 quick exits in a row = really empty.
        quick = 0
        while time.time() < DEADLINE - 600 and quick < 3:
            s = time.time()
            e = dict(env, SCRAPE_JOB_INDEX=str(JOB * procs + p), SCRAPE_TOTAL_JOBS=str(JOBS * procs),
                     SCRAPE_MAX_HOURS=f"{max(0.1, (DEADLINE - s) / 3600):.3f}")
            rcs[p] = subprocess.run([sys.executable] + script, env=e).returncode
            if rcs[p] != 0:
                break
            if time.time() - s < 90:
                quick += 1
                time.sleep(20)
            else:
                quick = 0

    ts = [threading.Thread(target=slot, args=(p,)) for p in range(procs)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return rcs


def main():
    idle_since = time.time()
    while time.time() < DEADLINE - 900 and time.time() - idle_since < IDLE_EXIT_S:
        worked = False
        for code in STATES:
            c = O.counts(code, [s for s, *_ in STAGES])
            for stage, script, procs, workers in STAGES:
                # only PENDING items are work for this job: items claimed by other workers are not (2026-12-01: treating
                # them as work made all 20 jobs re-launch empty drains every 10 s)
                if c[stage].get("pending", 0) > 0:
                    worked = True
                    print(time.strftime("%H:%M:%S"), f"job {JOB}: {code} {stage} {c[stage]}", flush=True)
                    drain(code, stage, script, min(procs, c[stage]["pending"]), workers)
                    break                       # re-read the queues: OCR keeps priority
        if worked:
            idle_since = time.time()
        else:
            time.sleep(60)
    print(f"job {JOB}: done", flush=True)


if __name__ == "__main__":
    main()
