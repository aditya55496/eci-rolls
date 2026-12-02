#!/usr/bin/env python3
"""Full-state run of the deadline checks: downloads each roll's parquet (or the 2027 text), loads narrow columns,
deletes the raw files, then writes public CSV aggregates to /tmp/story/out (no names, EPICs or house numbers)."""
import csv
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, "/workspaces/eci-rolls")
import duckdb  # noqa: E402

import hubloop  # noqa: E402
from forensics import story as T  # noqa: E402
from scrape_hub_client import HubClient  # noqa: E402

ROOT, OUT = "/tmp/story/raw", "/tmp/story/out"
ROLLS = ["S28-2024-GEN-FIR", "S28-2025-DR", "S28-2025-FIR", "S28-2026-DR", "S28-2026-FIR", "S28-2027-DR"]
os.makedirs(OUT, exist_ok=True)
RESUME = os.environ.get("STORY_RESUME") == "1"   # reuse the loaded /tmp/story/s.duckdb (table n)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(h, roll):
    keys = ([f"eci-s28-text/text/{roll}/{ac}.jsonl.gz" for ac in range(1, 71)] if roll == "S28-2027-DR" else
            [f"eci-s28-parquet/parquet/S28/{roll}/ac_{ac}/data.parquet" for ac in range(1, 71)])
    got = 0
    for k in keys:
        dst = (os.path.join(ROOT, "text", roll, k.rsplit("/", 1)[1]) if roll == "S28-2027-DR" else
               os.path.join(ROOT, "S28", roll, k.split("/")[-2], "data.parquet"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            open(dst, "wb").write(hubloop.get_object(h, k))
            got += 1
        except Exception as e:  # noqa: BLE001
            log("missing", k, type(e).__name__)
    return got


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


con = duckdb.connect("/tmp/story/s.duckdb")
con.execute("SET memory_limit='2500MB'; SET temp_directory='/tmp/story/duck'; SET threads=1; SET preserve_insertion_order=false")
h = None if RESUME else HubClient("eci-s28-analysis", note="CC2 deadline story run (aggregates only)")
try:
    for roll in ([] if RESUME else ROLLS):
        t0 = time.time()
        n = fetch(h, roll)
        rows, stamped = T.load(con, ROOT, roll)
        shutil.rmtree(ROOT, ignore_errors=True)
        log(f"{roll}: {n} files, {rows:,} rows, {stamped:,} stamped deleted, {time.time() - t0:.0f}s")
finally:
    if h:
        h.close()
log("stored rows per roll:", con.execute("SELECT roll, count(*) FROM n GROUP BY roll ORDER BY roll").fetchall())
write("roll_totals.csv", ["roll", "ac", "g", "rows", "electors", "stamped_deleted", "unclear_marks"], con.execute("""
    SELECT roll, ac, g, count(*), count(*) FILTER (WHERE mark NOT LIKE 'deleted:%'),
           count(*) FILTER (WHERE mark LIKE 'deleted:%'), count(*) FILTER (WHERE mark LIKE 'unclear:%')
    FROM n GROUP BY ALL ORDER BY ALL""").fetchall())
for roll in ROLLS[:-1]:
    write(f"marks_{roll}.csv", ["code", "ac", "g", "age_band", "count"], T.marks(con, roll))
log("totals and marks written")
for a, b in zip(ROLLS, ROLLS[1:]):
    tag = f"{a}__{b}"
    if os.path.exists(os.path.join(OUT, f"step_{tag}_band.csv")):
        continue
    t0 = time.time()
    s = T.steps(con, a, b)
    write(f"step_{tag}_state.csv", ["base", "removed", "transferred", "added"], [s["state"]])
    write(f"step_{tag}_ac.csv", ["ac", "base", "removed", "transferred", "added"],
          [(k, n_, r, t, s["added_ac"].get(k, 0)) for k, n_, r, t in s["ac"]])
    write(f"step_{tag}_g.csv", ["g", "base", "removed", "transferred", "added"],
          [(k, n_, r, t, s["added_g"].get(k, 0)) for k, n_, r, t in s["g"]])
    write(f"step_{tag}_band.csv", ["age_band", "base", "removed", "transferred", "added"],
          [(k, n_, r, t, s["added_band"].get(k, 0)) for k, n_, r, t in s["band"]])
    write(f"step_{tag}_booth.csv", ["ac_part", "base", "removed", "transferred"], s["booth"])
    log(f"{tag}: base {s['state'][0]:,} removed {s['state'][1]:,} transferred {s['state'][2]:,} added {s['state'][3]:,} ({time.time() - t0:.0f}s)")
log("DONE")
