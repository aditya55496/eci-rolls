#!/usr/bin/env python3
"""Orchestrator: the brain stays in Python (it knows the pipeline via registry.py); the hub stays generic
(it only holds queues, like s1d-labs' hub). Nothing here names S28 -- any state in the registry works.

Pipeline per AC:  fetch (public, any IP) / fetch_in (captcha, India IP) -> text -> ocr -> parquet -> analysis -> archive
  advance(code)   re-run every planner stage, so each newly-ready AC gets its next items (idempotent)
  counts(code)    queue depth per stage, read from the hub
  drain_light()   run one light stage with many processes in one container (s1d-labs' procs-per-job trick);
                  OCR fans out across containers in modal_orchestrator.py
  *_worst()       the governor's prices: worst case = every container runs its whole budget at full rate

Codespace (Indian IP) commands, for the captcha door:
  python3 orchestrate.py india S28 [--acs 5]      drain the India-only fetch queue here, then seed its archive
"""
import json
import os
import subprocess
import sys
import time

import eci_plan as EP
import registry as R

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = [sys.executable, os.path.join(HERE, "eci_plan.py")]
LIGHT = ("fetch", "fetch_ar", "fetch_in", "text", "parquet", "analysis", "archive")

# -- prices (Modal list prices; the governor charges the worst case and settles to wall time after) ---------------
CPU_USD_PER_CORE_H = 0.047      # per physical core-hour
MEM_USD_PER_GIB_H = 0.008       # per GiB-hour
OCR_CORES, OCR_MEM_GIB = 4.0, 9.375     # 2 copies x 4800 MB requested (s1d-labs' measured 4.8 GB per copy), billed as requested
OCR_SLACK_H = 0.25              # past its deadline a worker only finishes the part it holds (minutes)
TICK_CORES, TICK_MEM_GIB = 2.0, 4.0     # the light container: room for 16 fetch processes
LIGHT_MIN = {"fetch": 50, "fetch_ar": 50, "fetch_in": 50, "text": 50, "parquet": 20, "analysis": 15, "archive": 45}


def ocr_rate():
    return OCR_CORES * CPU_USD_PER_CORE_H + OCR_MEM_GIB * MEM_USD_PER_GIB_H


def tick_rate():
    return TICK_CORES * CPU_USD_PER_CORE_H + TICK_MEM_GIB * MEM_USD_PER_GIB_H


def ocr_worst(n, hours):
    """n OCR containers for hours + slack, plus the light container waiting on them."""
    return (hours + OCR_SLACK_H) * (n * ocr_rate() + tick_rate())


def light_worst(stages):
    return sum(LIGHT_MIN[s] for s in stages) / 60 * tick_rate()


# -- the brain: seed and read (hub only) ------------------------------------------------------------------------

def _plan(*args):
    """Run eci_plan.py (its tested stage logic); raise on failure, return its stdout."""
    r = subprocess.run(PLAN + list(args), capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode:
        sys.stderr.write(r.stderr)
        raise RuntimeError(f"eci_plan {' '.join(args)} exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return r.stdout


def setup(code):
    _plan("setup", code)


def seed_fetch(code, acs=None, rolls=None, window=0):
    _plan("fetch", code, *(["--acs", acs] if acs else []), *(["--rolls", rolls] if rolls else []),
          *(["--window", str(window)] if window else []))


def advance(code, acs=None):
    """Seed every stage whose inputs are now complete. Safe to call every tick."""
    for stage in ("text", "ocr", "parquet", "analysis", "archive"):
        _plan(stage, code, *(["--acs", acs] if acs else []))


def counts(code, stages=None):
    """{stage: {pending, claimed, failed, done}} straight from the hub."""
    projs = R.projects(code)
    return {st: {k: len(v) for k, v in EP.queue(projs[st]).items()} for st in (stages or projs)}


def busy(c):
    return bool(c.get("pending") or c.get("claimed"))


def deep_due(c, last):
    """Key of the data the state-wide deep analysis should run on now, or None: OCR, parquet and analysis are all quiet,
    something has been analysed, and the data changed since the last run (`last` = the key that run used)."""
    if any(busy(c[s]) for s in ("ocr", "parquet", "analysis")) or not c["analysis"].get("done"):
        return None
    key = f"{c['analysis']['done']}:{c['parquet']['done']}"
    return None if (last or "").split(":failed")[0] == key else key   # a failed run is not retried on the same data


def drained(cs):
    """Nothing pending, claimed or failed in any stage."""
    return all(not (v.get("pending") or v.get("claimed") or v.get("failed")) for v in cs.values())


_country = []


def in_india():
    """True on an Indian IP (the captcha door's file server answers only from India)."""
    if not _country:
        try:
            import requests
            _country.append(requests.get("https://ipinfo.io/country", timeout=15).text.strip())
        except Exception:  # noqa: BLE001
            _country.append("?")
    return _country[0] == "IN"


def india_preflight():
    """Fail fast (exit 78) if this India box cannot actually fetch captchas, so it never
    claims hub work and silently burns the captcha budget. Runs before any claim."""
    import socket
    errs = []
    if not in_india():
        errs.append("IP is not Indian")
    for host in ("gateway-vpd.eci.gov.in", "gateway-voters.eci.gov.in"):
        try:
            socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except Exception as e:  # noqa: BLE001
            errs.append(f"DNS {host}: {type(e).__name__}")
    for m in ("ddddocr", "onnxruntime"):
        try:
            __import__(m)
        except Exception as e:  # noqa: BLE001
            errs.append(f"import {m}: {type(e).__name__}")
    for v in ("SCRAPE_HUB_URL", "SCRAPE_HUB_TOKEN"):
        if not os.environ.get(v):
            errs.append(f"missing {v}")
    if errs:
        sys.stderr.write("PREFLIGHT FAILED: " + "; ".join(errs) + "\n")
        sys.exit(78)


# -- the muscle for the light stages ------------------------------------------------------------------------------

RUNNER = {"fetch": "fetch_runner.py", "fetch_ar": "fetch_runner.py", "fetch_in": "fetch_runner.py", "text": "ssrtext_task.py",
          "parquet": "parquet_any_task.py", "analysis": "analysis_runner.py", "archive": "archive_runner.py"}
# s1d-labs' procs-per-job trick: platforms count containers, not processes, so an I/O-bound stage packs many
# processes into one container. fetch waits on the network -> 16 (his number). fetch_in is 1: captchas are paced
# per IP (ECI answered 429 after ~15 in 10 minutes). archive is 2: Drive throttles parallel writers per account.
PROCS = {"fetch": 16, "fetch_ar": 6, "fetch_in": 1, "text": 4, "parquet": 4, "analysis": 2, "archive": 4}


def drain_light(code, stage, minutes=None, procs=None, slot=0, slots=1):
    """Drain one light stage with `procs` processes. The hub slices each claim by partition_id % procs
    (partition_id = crc32(key) unless seeded) and steals when a slice runs dry, so the processes take disjoint
    items and none idles while work remains. Returns the worst exit code."""
    if stage == "fetch_in" and not in_india():
        raise RuntimeError("fetch_in needs an Indian IP (gateway-vpd times out elsewhere); run `orchestrate.py india` there")
    proj = R.projects(code)[stage]
    minutes = minutes or LIGHT_MIN[stage]
    c = counts(code, [stage])[stage]
    work = c.get("pending", 0) + c.get("claimed", 0) + c.get("failed", 0)
    # no more processes than items (2026-12-01: 16 fetch processes for 3 items -> 178 of 250 runs lived < 60 s)
    procs = max(1, min(procs or PROCS[stage], work or 1))
    # fetch_runner reads FETCH_PROJECT + ECI_DEADLINE (hubloop); s1d-labs' tasks read SCRAPE_POOL_PROJECT +
    # SCRAPE_MAX_HOURS. Set all four so every runner drains the same project and stops on time.
    base = dict(os.environ, FETCH_PROJECT=proj, SCRAPE_POOL_PROJECT=proj,
                SCRAPE_MAX_HOURS=f"{minutes / 60:.4f}", ECI_DEADLINE=str(time.time() + minutes * 60))
    # slot/slots: this container's share when several containers drain one stage (global slice = slot x procs + p)
    ps = [subprocess.Popen([sys.executable, os.path.join(HERE, RUNNER[stage])], cwd=HERE,
                           env=dict(base, SCRAPE_JOB_INDEX=str(slot * procs + p), SCRAPE_TOTAL_JOBS=str(slots * procs)))
          for p in range(procs)]
    return max((p.wait() for p in ps), default=0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="seed/read the pipeline; `india` drains the captcha door on an Indian IP")
    ap.add_argument("cmd", choices=["setup", "seed", "advance", "counts", "reconcile", "price", "india", "india-loop"])
    ap.add_argument("state")
    ap.add_argument("--acs")
    ap.add_argument("--rolls")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--hours", type=float, default=0.5)
    a = ap.parse_args()
    code = a.state.upper()
    if a.cmd == "setup":
        setup(code)
    elif a.cmd == "seed":
        setup(code)
        seed_fetch(code, a.acs, a.rolls)
    elif a.cmd == "advance":
        advance(code, a.acs)
    elif a.cmd == "counts":
        print(json.dumps(counts(code), indent=2))
    elif a.cmd == "reconcile":
        if code != "S19" or a.rolls is not None:
            ap.error("reconcile requires S19 and all seven rolls")
        from completeness import reconcile_s19
        sys.exit(reconcile_s19(EP.ints(a.acs) if a.acs is not None else None))
    elif a.cmd == "price":
        print(f"light (fetch+parquet) worst ${light_worst(['fetch', 'parquet']):.2f}; "
              f"OCR {a.n} x {a.hours}h worst ${ocr_worst(a.n, a.hours):.2f}")
    elif a.cmd == "india":
        india_preflight()
        if a.rolls:
            seed_fetch(code, a.acs, a.rolls)
        rc = drain_light(code, "fetch_in")
        _plan("archive", code, *(["--acs", a.acs] if a.acs else []))
        print(json.dumps(counts(code, ["fetch_in", "archive"])))
        sys.exit(rc)
    elif a.cmd == "india-loop":
        # The India worker (his server mode, geo=IN): drain the captcha queue whenever the hub has work for it; the
        # hourly Modal tick seeds it. One process: captchas are paced per IP. Run on the codespace, kept open over SSH.
        india_preflight()
        while True:
            c = counts(code, ["fetch_in"])["fetch_in"]
            if busy(c):
                print(time.strftime("%H:%M:%S"), "india: draining", c, flush=True)
                drain_light(code, "fetch_in", minutes=55)
            else:
                time.sleep(120)
