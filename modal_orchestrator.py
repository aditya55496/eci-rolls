"""Hands-off orchestrator on Modal: one app, one governor, two secrets (hub + Drive). The brain (orchestrate.py)
seeds, the hub stays generic, Modal supplies the muscle. Run from the codespace with Modal ACCOUNT 2's token
(that is where the secrets live):

    export MODAL_TOKEN_ID=$MODALID2 MODAL_TOKEN_SECRET=$MODAL_TOKEN_SECRET_2   # in a login shell
    modal run modal_orchestrator.py --state S28 --acs 5 --plan-only            # preview: no OCR spend
    modal run modal_orchestrator.py --state S28 --acs 5                        # the real run
    modal deploy modal_orchestrator.py        # arms the hourly Cron for the whole state (`modal run` never does)

Each tick: [cron: seed the next ACs into the fetch window] -> advance -> fetch, text -> OCR burst -> parquet ->
analysis -> archive (Drive, verified, then the bucket is freed). The captcha door (fetch_in) needs an Indian IP and
Modal is in the US, so a tick only reports that queue; the codespace drains it (`orchestrate.py india`).
Governor: every spend is reserved at its worst case against a daily and a monthly cap (Modal Dict), then settled
to measured wall time. The monthly cap stays under the account's $30 credit. One tick at a time.
"""
import datetime
import os
import subprocess
import sys
import time

import modal

from modal_ocr_run import CORES, REPO, checkout_commit, image as _ocr_base

app = modal.App("eci")
SECRET = modal.Secret.from_name("scrape-hub")
GDRIVE = modal.Secret.from_name("gdrive")          # RCLONE_CONFIG_GDRIVE_{TYPE,SCOPE,TOKEN}: app-only Drive access
ledger = modal.Dict.from_name("eci-spend", create_if_missing=True)   # "d:<date>"/"m:<month>" -> usd; "snap:<state>"

DAILY_CAP = 2.0          # cron defaults
MONTHLY_CAP = 25.0       # < the $30 monthly credit, leaving room for light ticks and image builds
CRON_OCR_N, CRON_OCR_HOURS = 4, 1.0

_bake = {}
if modal.is_local():                                     # deploy/run time only: stamp the commit for provenance
    try:
        _bake = {"ECI_CODE_COMMIT": checkout_commit()}
    except SystemExit:
        _bake = {}                                       # dirty checkout -> no commit -> the cron refuses OCR
# Account role, set at deploy time (ECI_ROLE=... modal deploy) and baked into the image (2026-12-02):
#   ""      everything (the original setup)
#   "lent"  a lent account: OCR + planning + the stages that need no Drive; never holds the Drive token
#   "drive" the Drive stages only (fetch_ar, archive); no OCR, no planning, so a near-empty account spends almost nothing
ROLE = os.environ.get("ECI_ROLE") or ("lent" if os.environ.get("ECI_OCR_ONLY") == "1" else "")
if modal.is_local() and ROLE:
    _bake["ECI_ROLE"] = ROLE
ROLE_STAGES = {"lent": ("fetch", "text", "parquet", "analysis"), "drive": ("fetch_ar", "archive")}
DO_OCR = ROLE in ("", "lent")
DO_PLAN = ROLE in ("", "lent")
DRIVE = [GDRIVE] if ROLE in ("", "drive") else []    # only accounts that may touch Drive get the token

# Containers import modal_ocr_run (and the light one orchestrate + the runners), so ship them explicitly:
# Modal 1.x only mounts the entrypoint file itself.
ocr_image = _ocr_base.add_local_python_source("modal_ocr_run")
light_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "rclone")
    .pip_install("requests>=2.31", "cryptography>=42", "pymupdf>=1.24", "fonttools>=4.50",
                 "rapidfuzz>=3.9", "pyarrow>=16", "duckdb>=1.0",
                 "scrape-hub-client @ git+https://github.com/s1d-labs/runner@sdk-stable#subdirectory=sdk")
    .env({"PYTHONPATH": "/root/app", "ECI_ARCHIVE_DOOR": "1", **_bake})   # Drive read access granted 2026-12-01
    .add_local_dir(REPO, "/root/app", copy=True,
                   ignore=["**/.git", "**/.git/**", "models", "models/**", "**/__pycache__/**", "**/*.parquet"])
    .add_local_python_source("modal_ocr_run")
)

OCR_ENTRY = ("import os, sys, hi_common as H; H.CODE = os.environ['ECI_CODE']; H.code_commit = lambda: H.CODE; "
             "import ocr_any_task as T; sys.exit(T.main())")


# s1d-labs modal_ocr.py: PROCS copies of the task per container, WORKERS OCR processes each, PROCS x WORKERS = 2 x cores
# (one per vCPU), ~4.8 GB per copy. One copy leaves the cores idle through each item's serial steps (PDF + hints download,
# model load, upload): measured 2026-12-01 on AC 12, ~13 s of OCR inside ~36 s per item = ~24 % of the paid CPU.
OCR_PROCS, OCR_WORKERS = 2, 4
OCR_ITEMS_PER_CONTAINER = 60
OCR_MEM_MB = OCR_PROCS * 4800


@app.function(image=ocr_image, secrets=[SECRET], cpu=CORES, memory=OCR_MEM_MB, timeout=24 * 3600,
              retries=modal.Retries(max_retries=2))
def ocr_worker(idx: int, n: int, deadline: float, project: str, code: str) -> float:
    """One OCR container: OCR_PROCS copies drain `project` until the queue empties or the deadline. Returns wall seconds."""
    import threading
    t0 = time.time()
    left_h = (deadline - t0) / 3600
    if left_h <= 0:
        return 0.0
    rcs = [0] * OCR_PROCS

    def copy(j):
        # ocr_any_task exits on its first empty claim; restart it so a paid container never idles half-empty
        # (2026-12-01: copies quit after ~22 min while 4,000+ items were pending). 3 quick exits in a row = really empty.
        quick = 0
        while time.time() < deadline - 120 and quick < 3:
            s = time.time()
            env = dict(os.environ, SCRAPE_JOB_INDEX=str(idx * OCR_PROCS + j), SCRAPE_TOTAL_JOBS=str(n * OCR_PROCS),
                       SCRAPE_POOL_PROJECT=project, SCRAPE_MAX_HOURS=f"{(deadline - s) / 3600:.3f}", ECI_CODE=code,
                       ECI_OCR_WORKERS=str(OCR_WORKERS), HOME="/tmp")
            rcs[j] = subprocess.run(["python3", "-c", OCR_ENTRY], cwd="/root/app", env=env).returncode
            if rcs[j] != 0:
                break
            if time.time() - s < 90:
                quick += 1
                time.sleep(20)
            else:
                quick = 0

    ts = [threading.Thread(target=copy, args=(j,)) for j in range(OCR_PROCS)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    bad = [rc for rc in rcs if rc not in (0, 75)]   # 75 = needs newer code; a retry of the same image won't help
    if bad:
        raise RuntimeError(f"ocr_any_task exited {bad}")
    return time.time() - t0


# -- the ledger ---------------------------------------------------------------------------------------------------

def _keys():
    d = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    return f"d:{d}", f"m:{d[:7]}"


_real = {"t": 0.0, "v": None}


def real_spend():
    """(today, this month) as Modal itself meters it -- compute, memory AND egress, which the ledger's estimate misses
    (2026-12-01: ledger $1.26 vs metered $1.88). Read through Modal's billing API with the workspace key in the
    `modal-billing` secret (its own client: the container's Modal identity is untouched; the CLI cannot run in the
    container, it lacks click). Today in hourly buckets so the current hour counts. Cached 5 minutes; None if
    unavailable (then the ledger alone decides)."""
    if time.time() - _real["t"] < 300:
        return _real["v"]
    tid, tsec = os.environ.get("BILL_TOKEN_ID"), os.environ.get("BILL_TOKEN_SECRET")
    if not (tid and tsec):
        _real.update(t=time.time(), v=None, err="no BILL_TOKEN_* in the environment")
        return None
    try:
        client = modal.Client.from_credentials(tid, tsec)
        now = datetime.datetime.now(datetime.timezone.utc)
        day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
        mon0 = day0.replace(day=1)
        cost = lambda i: float(i["cost"] if isinstance(i, dict) else i.cost)   # noqa: E731
        today = sum(cost(i) for i in modal.billing.workspace_billing_report(start=day0, resolution="h", client=client))
        earlier = (sum(cost(i) for i in modal.billing.workspace_billing_report(start=mon0, end=day0, resolution="d",
                                                                                client=client)) if day0 > mon0 else 0.0)
        _real.update(t=time.time(), v=(today, earlier + today), err=None)
    except Exception as e:  # noqa: BLE001
        _real.update(t=time.time(), v=None, err=f"{type(e).__name__}: {str(e)[:200]}")
        print("real_spend unavailable:", _real["err"], flush=True)
    return _real["v"]


def _reserve(usd, daily_cap, monthly_cap):
    kd, km = _keys()
    d, m = float(ledger.get(kd, 0.0)), float(ledger.get(km, 0.0))
    real = real_spend()
    if real:                                    # never trust an estimate below what Modal has actually metered
        if real[0] > d:
            ledger[kd] = d = real[0]
        if real[1] > m:
            ledger[km] = m = real[1]
    if d + usd > daily_cap or m + usd > monthly_cap:
        return False, f"cap: need ${usd:.2f}, today ${d:.2f}/{daily_cap}, month ${m:.2f}/{monthly_cap}"
    ledger[kd], ledger[km] = d + usd, m + usd
    return True, ""


def _settle(reserved, actual):
    """Replace a reservation with the measured cost (never below zero)."""
    kd, km = _keys()
    for k in (kd, km):
        ledger[k] = max(0.0, float(ledger.get(k, 0.0)) - reserved + actual)


# -- one orchestration pass ---------------------------------------------------------------------------------------

BILLING = modal.Secret.from_name("modal-billing")   # BILL_TOKEN_ID / BILL_TOKEN_SECRET: this workspace's key, read-only use


@app.function(image=light_image, secrets=[BILLING], timeout=300)
def spend_now() -> dict:
    """What the governor sees: Modal's metered (today, month) next to the ledger."""
    kd, km = _keys()
    _real["t"] = 0.0                            # fresh read
    return {"real": real_spend(), "err": _real.get("err"), "ledger": (float(ledger.get(kd, 0.0)), float(ledger.get(km, 0.0)))}


# stage -> (max containers, items per container, processes per container, minutes per launch). Each stage gets its own
# fleet, so stages overlap as soon as work appears (s1d-labs' always-on pools, on Modal). fetch_ar is gentle on Google
# Drive (per-user API quota); fetch_in is not here (Indian IP: the codespace).
LIGHT_FLEET = {"fetch": (6, 6, 16, 30), "fetch_ar": (8, 3, 6, 30), "text": (4, 6, 4, 30),
               "parquet": (12, 4, 4, 20), "analysis": (6, 10, 2, 15), "archive": (8, 4, 4, 40)}
TICK_MINUTES = 55
LIGHT_RESERVE_USD = 2.0                              # kept for light fleets (fetch_ar/archive/parquet/analysis) + the tick         # the scheduler loop; the hourly cron starts the next tick right after


@app.function(image=light_image, secrets=[SECRET, *DRIVE], timeout=2 * 3600, cpu=2.0, memory=4096)
def light_worker(state: str, stage: str, slot: int, slots: int, minutes: float, procs: int) -> float:
    """One container of a light stage's fleet: drain its slice for `minutes`. Returns wall seconds."""
    import orchestrate as O
    t0 = time.time()
    O.drain_light(state, stage, minutes, procs, slot, slots)
    return time.time() - t0


DEEP_CORES, DEEP_MEM_GIB = 8, 32


@app.function(image=light_image, secrets=[SECRET], timeout=3 * 3600, cpu=float(DEEP_CORES), memory=DEEP_MEM_GIB * 1024)
def deep_worker(state: str) -> float:
    """The state-wide deep analysis (deep_analysis.py: DuckDB over every roll of every AC). Returns wall seconds."""
    import registry as R
    t0 = time.time()
    subprocess.run(["python3", "deep_analysis.py", state], cwd="/root/app", check=True,
                   env=dict(os.environ, SCRAPE_POOL_PROJECT=R.projects(state)["analysis"]))
    return time.time() - t0


@app.function(image=light_image, secrets=[SECRET, *DRIVE, BILLING], timeout=6 * 3600, cpu=2.0, memory=4096,
              max_containers=1)
def tick(state: str, acs: str, code: str, n: int, hours: float, daily_cap: float, monthly_cap: float,
         plan_only: bool, idle_skip: bool, window: int) -> dict:
    """A scheduler pass: every 90 s top up the fetch window, re-plan, and start a fleet for every stage that has work
    and no fleet running. Every fleet reserves its worst case under the caps first and settles to measured time."""
    import math
    import threading
    import orchestrate as O
    import registry as R
    code = code or os.environ.get("ECI_CODE_COMMIT", "")   # the deployed image carries the commit it was built from
    out = {"log": []}
    c = O.counts(state)
    if idle_skip and not any(O.busy(v) for v in c.values()) and ledger.get(f"snap:{state}") == c and not window:
        return {"idle": True, "counts": c, "log": ["idle: nothing changed since the last tick"]}
    lock = threading.Lock()

    def log(msg):
        line = time.strftime("%H:%M ") + msg
        with lock:
            out["log"].append(line)
        try:
            print(line, flush=True)
        except Exception:
            pass

    def reserve(usd):
        with lock:
            return _reserve(usd, daily_cap, monthly_cap)

    def settle(reserved, actual):
        with lock:
            _settle(reserved, actual)

    def run_light(st, k, procs, minutes):
        worst = k * minutes / 60 * O.tick_rate()
        ok, why = reserve(worst)
        if not ok:
            log(f"{st} skipped, {why}")
            return
        t0 = time.time()
        res = list(light_worker.map([state] * k, [st] * k, range(k), [k] * k, [minutes] * k, [procs] * k,
                                    return_exceptions=True))
        errs = [str(r)[:150] for r in res if isinstance(r, Exception)]
        if errs:
            log(f"{st} worker errors: {errs[:2]}")             # keep the reservation: retries may have run
        else:
            settle(worst, sum(res) / 3600 * O.tick_rate())
        log(f"{st}: {k} containers, {(time.time() - t0) / 60:.1f} min")

    def run_ocr(k, items):
        worst = O.ocr_worst(k, hours)
        if plan_only or not code:
            log("OCR not started: " + ("preview only" if plan_only else "no code commit baked in"))
            return
        # OCR stops LIGHT_RESERVE_USD below the caps: the Drive door, archive and this tick run only on Modal and must
        # never be starved by OCR (GitHub can OCR for free; nobody else can fetch from Drive). 2026-12-01.
        with lock:
            ok, why = _reserve(worst, daily_cap - LIGHT_RESERVE_USD, monthly_cap - LIGHT_RESERVE_USD)
        if not ok:
            log(f"OCR skipped, {why}")
            return
        t0 = time.time()
        res = list(ocr_worker.map(range(k), [k] * k, [t0 + hours * 3600] * k, [R.projects(state)["ocr"]] * k,
                                  [code] * k, return_exceptions=True))
        errs = [str(r)[:200] for r in res if isinstance(r, Exception)]
        if errs:
            log(f"OCR worker errors: {errs[:2]}")
        else:
            actual = sum(res) / 3600 * O.ocr_rate() + (time.time() - t0) / 3600 * O.tick_rate()
            settle(worst, actual)
            out.setdefault("ocr_cost_usd", 0.0)
            out["ocr_cost_usd"] = round(out["ocr_cost_usd"] + actual, 3)
        log(f"OCR: {k} containers, {items} items, {(time.time() - t0) / 60:.1f} min")

    def run_deep(key):
        rate = DEEP_CORES * O.CPU_USD_PER_CORE_H + DEEP_MEM_GIB * O.MEM_USD_PER_GIB_H
        ok, why = reserve(rate)                      # worst case 1 h; settled to the measured time
        if not ok:
            ledger[f"deep:{state}"] = None           # try again on a later pass
            log(f"deep analysis skipped, {why}")
            return
        try:
            secs = deep_worker.remote(state)
            settle(rate, secs / 3600 * rate)
            log(f"deep analysis done on {key} in {secs / 60:.1f} min")
        except Exception as e:  # noqa: BLE001
            ledger[f"deep:{state}"] = key + ":failed"   # not again on the same data; a data change re-arms it
            log(f"deep analysis failed on {key}: {str(e)[:200]}")

    fleets = {}                                      # stage -> [(thread, containers)]; fleets top up as work grows

    def running(st):
        return sum(k for t, k in fleets.get(st, []) if t.is_alive())

    def launch(st, k, target, args):
        def checked():
            try:
                target(*args)
            except Exception as e:  # noqa: BLE001
                log(f"{st} launch failed: {type(e).__name__}: {e}")
        t = threading.Thread(target=checked, daemon=True)
        fleets.setdefault(st, []).append((t, k))
        t.start()

    end = time.time() + TICK_MINUTES * 60
    while True:
        if window and ROLE == "":
            O.seed_fetch(state, acs or None, None, window)
        if DO_PLAN:
            O.advance(state, acs or None)
        c = O.counts(state)
        now_open = time.time() < end
        stages = ROLE_STAGES.get(ROLE, tuple(LIGHT_FLEET))
        for st, (maxc, per, procs, minutes) in ((k, LIGHT_FLEET[k]) for k in stages):
            need = math.ceil(c[st].get("pending", 0) / per) + (1 if c[st].get("claimed", 0) and not running(st) else 0)
            have = running(st)
            if now_open and need > 0 and have < maxc and (have == 0 or c[st].get("pending", 0) > have * per):
                k = max(1, min(maxc - have, need))
                launch(st, k, run_light, (st, k, procs, minutes))
        # OCR: add containers while pending work exceeds what the running fleets will take (2026-12-01: a fleet sized
        # at launch for ~1,000 items did not grow when 1,300 more arrived)
        pend = c["ocr"].get("pending", 0)
        have = running("ocr")
        need = math.ceil(pend / OCR_ITEMS_PER_CONTAINER)
        if DO_OCR and now_open and pend and have < n and need > 0:
            k = max(1, min(n - have, need))
            launch("ocr", k, run_ocr, (k, pend))
        # state-wide deep analysis once OCR, parquet and per-AC analysis are all quiet and the data changed since its last run
        if DO_PLAN and now_open and not running("deep"):
            key = O.deep_due(c, ledger.get(f"deep:{state}"))
            if key:
                ledger[f"deep:{state}"] = key
                launch("deep", 1, run_deep, (key,))
        alive = any(t.is_alive() for lst in fleets.values() for t, _ in lst)
        mine = set(stages) | ({"ocr"} if DO_OCR else set())         # a role waits only for its own stages
        busy = any(O.busy(v) for k_, v in c.items() if k_ in mine)
        if (not now_open and not alive) or (not alive and not busy):
            break
        time.sleep(90)
    india = O.counts(state, ["fetch_in"])["fetch_in"]
    if O.busy(india):
        log(f"India-only queue: {india.get('pending', 0)} pending (drained by the codespace's india-loop)")
    c = O.counts(state)
    ledger[f"snap:{state}"] = c
    kd, km = _keys()
    out.update(counts=c, spent_today=round(float(ledger.get(kd, 0.0)), 2), spent_month=round(float(ledger.get(km, 0.0)), 2))
    return out


@app.function(image=light_image, secrets=[SECRET], timeout=600)
def seed(state: str, acs: str = "", rolls: str = ""):
    import orchestrate as O
    O.setup(state)
    O.seed_fetch(state, acs or None, rolls or None)


@app.local_entrypoint()
def run(state: str = "S28", acs: str = "", rolls: str = "", n: int = 2, hours: float = 0.5,
        daily_cap: float = 1.0, monthly_cap: float = MONTHLY_CAP, plan_only: bool = False):
    """Seed fetch for the given ACs/rolls, then tick until drained, stopped by a cap, or (preview) before OCR."""
    os.environ.setdefault("SCRAPE_HUB_URL", "https://eci-hub.aditya55496.workers.dev")
    import orchestrate as O
    code = checkout_commit()                                # provenance; refuses a dirty checkout
    print(f"[governor] worst case: light ${O.light_worst(['fetch', 'parquet', 'analysis', 'archive']):.2f} + OCR {n} x "
          f"{hours + O.OCR_SLACK_H:.2f}h ${O.ocr_worst(n, hours):.2f}; caps: day ${daily_cap}, month ${monthly_cap}. "
          f"Spend is settled to measured wall time after each step.")
    seed.remote(state.upper(), acs, rolls)
    for i in range(8):
        r = tick.remote(state.upper(), acs, code, n, hours, daily_cap, monthly_cap, plan_only, False, 0)
        for line in r["log"]:
            print(f"[tick {i}] {line}")
        if "ocr_plan" in r:
            print(f"[tick {i}] OCR plan: {r['ocr_plan']}" + (f", actual ${r['ocr_cost_usd']}" if "ocr_cost_usd" in r else ""))
        print(f"[tick {i}] counts {r['counts']}  spent today ${r['spent_today']}, month ${r['spent_month']}")
        if r.get("stopped") or O.drained({k: v for k, v in r["counts"].items() if k != "fetch_in"}):
            return
    print("[stop] 8 ticks done; re-run to continue")


# No schedule in this app: a Cron here also fires while a `modal run` test is live (2026-12-01: it seeded ACs 2-3
# mid-test). The hourly driver is modal_cron.py, a separate app that is only ever deployed on purpose.
