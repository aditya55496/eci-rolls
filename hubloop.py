"""Shared worker loop for every stage runner: claim -> do_item -> complete, with the
edge cases handled once. Used by fetch_runner, ocr_runner, parquet_runner.

- claim errors (after the SDK's own retries) stop the worker cleanly, exit code 1
- a do_item error marks the item failed (hub retries it later, up to MAX_ATTEMPTS)
- a refused complete (item reclaimed by another worker) is logged, not fatal
- SIGTERM (Modal timeout / preemption) and Ctrl-C still close the run, which
  releases its claims on the hub at once
- ECI_DEADLINE (unix time) stops taking new items after that moment
"""
import os
import random
import signal
import sys
import time

import requests
from scrape_hub_client import HubClient

IDLE_WAIT_S = float(os.environ.get("ECI_IDLE_WAIT_S", "330"))   # > the hub's STALE_CLAIM_S (300) + one retry window


def _complete(hub, key, status, **kw):
    try:
        hub.complete([key], status, **kw)
        return True
    except Exception as e:  # 422 = item was reclaimed by another worker; it will finish it
        print(f"SKIP complete {key} ({status}): {e}", flush=True)
        return False


def run(project, do_item, label="items"):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    deadline = float(os.environ.get("ECI_DEADLINE") or 0)
    hub = HubClient(project, job_index=int(os.environ.get("SCRAPE_JOB_INDEX", 0)),
                    total_jobs=int(os.environ.get("SCRAPE_TOTAL_JOBS", 1)))
    did = failed = 0
    idle_since = 0.0
    state, why = "finished", "queue empty"
    try:
        while True:
            if deadline and time.time() > deadline:
                why = "deadline"
                break
            try:
                items = hub.claim(1, steal=True, retry_failed=True)
            except Exception as e:
                state, why = "failed", f"claim: {e}"[:150]
                print(f"claim failed, stopping: {e}", flush=True)
                break
            if not items:
                s = getattr(hub, "settings", None) or {}
                if s.get("paused"):
                    why = "paused: " + str(s.get("reason", ""))
                    break
                # Items still held (claimed) or failed-awaiting-retry may come back: a claim whose worker died is freed after
                # the hub's STALE_CLAIM_S (300 s), a failed item after RETRY_AFTER_S (180 s). Like s1d-labs' pool worker on
                # "wait", sleep and ask again -- for at most IDLE_WAIT_S in a row -- instead of quitting while work remains.
                q = getattr(hub, "queue", None) or {}
                idle = time.time() - (idle_since or time.time())
                if (q.get("claimed") or q.get("retry")) and idle < IDLE_WAIT_S and not (deadline and time.time() > deadline):
                    idle_since = idle_since or time.time()
                    time.sleep(random.uniform(20, 40))
                    continue
                break
            idle_since = 0.0
            it = items[0]
            try:
                n = do_item(hub, it)
            except Exception as e:
                failed += 1
                msg = f"{type(e).__name__}: {e}"
                print(f"FAIL {it['key']}: {msg}", flush=True)
                _complete(hub, it["key"], "failed", error=msg[:300])
                continue
            if _complete(hub, it["key"], "done", fetched=n):
                did += 1
                print(f"OK {it['key']}: {n} {label}", flush=True)
    finally:
        note = f"done {did}, failed {failed}, stop: {why}"
        try:
            hub.close(state=state, note=note)
        except Exception as e:
            print(f"close failed: {e}", flush=True)
        print(note, flush=True)
    return 0 if state == "finished" else 1


def get_object(hub, key, attempts=4):
    """Bytes of a bucket object (key = '<project>/<path>'). FileNotFoundError if absent."""
    url = hub.read_urls(key.split("/", 1)[0], [key])[key]
    last = None
    for i in range(attempts):
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(key)
            last = RuntimeError(f"GET {key}: HTTP {r.status_code}")
        except requests.RequestException as e:
            last = e
        time.sleep(2 ** i)
    raise RuntimeError(f"GET {key} failed: {last}")
