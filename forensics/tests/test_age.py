#!/usr/bin/env python3
"""Tests for forensics.checks_age B6-B11 (T4). Run: python3 forensics/tests/test_age.py"""
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import duckdb  # noqa: E402

from forensics import checks_age as G  # noqa: E402
from forensics import people as P  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


# pure index functions
check(abs(G.whipple({a: 10 for a in range(23, 63)}) - 100) < 1e-9, "Whipple = 100 on uniform ages 23-62")
check(abs(G.whipple({a: 10 for a in range(25, 61, 5)}) - 500) < 1e-9, "Whipple = 500 when every age ends in 0 or 5")
check(abs(G.myers({a: 10 for a in range(20, 80)})) < 1e-9, "Myers = 0 on uniform ages 20-79")
check(abs(G.myers({a: 10 for a in range(20, 80, 10)}) - 90) < 1e-9, "Myers = 90 when every age ends in 0")

A, B = "S28-2025-FIR", "S28-2026-DR"
rnd = random.Random(5)


def roll(shift, extra_a=()):
    rows = []
    for ac in (1, 2):
        for part in range(1, 11):
            for i in range(80):
                rows.append(synth.person(f"ABC{ac}{part:02d}{i:04d}", ac, part, "F" if i % 2 else "M",
                                         23 + (i * 7 + part) % 40 + shift, f"h{i}", serial=i + 1))
    return rows


ra, rb = roll(0), roll(2)
# B6: AC 1 booth 2 has 4 electors aged 12 and an OCR-flagged age 5 (excluded from the primary count)
for k in range(4):
    ra.append(synth.person(f"KID000000{k}", 1, 2, age=12, serial=100 + k))
ra.append(synth.person("KID0000009", 1, 2, age=5, serial=110, flags=["age"]))
# B7: AC 1 booth 3 has 8 electors aged 101
for k in range(8):
    ra.append(synth.person(f"OLD000000{k}", 1, 3, age=101, serial=100 + k))
# B10: AC 2 booth 4 has 30 electors all aged 47; and a house of 6 all aged 33 in AC 2 booth 5 (x2 houses)
for k in range(30):
    ra.append(synth.person(f"SAM00000{k:02d}", 2, 4, age=47, house=f"s{k}", serial=100 + k, page=5))
for hh in ("HA", "HB"):
    for k in range(6):
        ra.append(synth.person(f"HSE{hh}0000{k}", 2, 5, age=33, house=hh, serial=200 + k))
# B9: AC 2 booth 6: 6 EPICs whose age drops by 10 between the rolls; one more whose age is OCR-flagged
for k in range(6):
    ra.append(synth.person(f"AGE000000{k}", 2, 6, age=60, serial=100 + k))
    rb.append(synth.person(f"AGE000000{k}", 2, 6, age=50, serial=100 + k))
ra.append(synth.person("AGE0000009", 2, 6, age=60, serial=120))
rb.append(synth.person("AGE0000009", 2, 6, age=36, serial=120, flags=["age"]))
# B11: AC 1 booth 7 of roll b gets 20 new electors aged 65 (old additions); elsewhere 1 young addition per booth
for k in range(20):
    rb.append(synth.person(f"NEWOLD00{k:02d}", 1, 7, age=65, serial=300 + k))
for ac in (1, 2):
    for part in range(1, 11):
        rb.append(synth.person(f"NEWYNG{ac}{part:02d}0", ac, part, age=18, serial=400))

with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, A, ra)
    synth.write_roll(tmp, B, rb)
    con = duckdb.connect()
    P.build_people(con, tmp, A)
    P.build_people(con, tmp, B)
    b6 = G.b6_impossible_ages(con, A)
    b7 = G.b7_old_clusters(con, A)
    b8 = G.b8_heaping(con, A)
    b9 = G.b9_age_change(con, A, B)
    b10 = G.b10_identical_ages(con, A)
    b11 = G.b11_addition_ages(con, A, B)


def idx(out, unit="booth", variant="primary"):
    return {(r["ac"], r["part"]): r for r in out.rows if r["unit"] == unit and r["threshold_variant"] == variant}


u18 = idx(b6, variant="under18")
check(u18[(1, 2)]["count"] == 4 and u18[(1, 2)]["count_all"] == 5 and u18[(1, 2)]["flag"], f"B6: 4 under-18s flagged, the OCR-flagged one only in count_all (got {u18[(1, 2)]})")
check(not u18[(1, 1)]["flag"], "B6 control: ordinary booth")
c100 = idx(b7, variant="age_100")
check(c100[(1, 3)]["count"] == 8 and c100[(1, 3)]["flag"], "B7: 8 centenarians flagged")
check(not c100[(2, 3)]["flag"], "B7 control: ordinary booth")
check(any(r["unit"] == "ac" and r["check_id"] == "B8_whipple" for r in b8.rows), "B8: Whipple per AC reported")
off = idx(b9, variant="off_5")
dec = idx(b9, variant="decrease")
check(off[(2, 6)]["count"] == 6 and off[(2, 6)]["count_all"] == 7 and off[(2, 6)]["flag"], f"B9: 6 age reversals flagged, flagged-age record only in count_all (got {off[(2, 6)]})")
check(dec[(2, 6)]["count"] == 6, "B9: the reversals also count as decreases")
check(off[(1, 1)]["count"] == 0, "B9 control: ages progress normally (by 2 for a 1.5-year gap)")
mod = idx(b10, variant="modal_age")
check(mod[(2, 4)]["flag"] and mod[(2, 4)]["count"] >= 30, f"B10: booth where 30 share one age flagged (got {mod[(2, 4)]})")
check(not mod[(1, 1)]["flag"], "B10 control: ordinary booth")
hs = idx(b10, variant="house_5")
check(hs[(2, 5)]["count"] == 2 and hs[(2, 5)]["flag"], "B10: booth with 2 houses whose 6 members share one age flagged")
o60 = idx(b11, variant="new_60plus")
check(o60[(1, 7)]["count"] == 20 and o60[(1, 7)]["flag"], f"B11: booth whose additions are all 60+ flagged (got {o60[(1, 7)]})")
check(not o60[(1, 1)]["flag"], "B11 control: booth with one young addition")
check(o60[(1, 7)]["q"] is not None and o60[(1, 7)]["ratio"] >= 2, f"B11 row shows the null, p and q the flag used (got {o60[(1, 7)]})")
check(not any(isinstance(v, str) and v.startswith(("KID", "OLD", "AGE", "SAM")) for o in (b6, b7, b9, b10, b11) for r in o.rows for v in r.values()), "public rows carry no EPICs")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
