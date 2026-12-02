#!/usr/bin/env python3
"""Tests for forensics.checks_gender_house D17, D18, E20-E23 (T6). Run: python3 forensics/tests/test_gender_house.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import duckdb  # noqa: E402

from forensics import checks_gender_house as H  # noqa: E402
from forensics import people as P  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


A, B = "S28-2025-FIR", "S28-2026-DR"


def base(shift=0):
    return [synth.person(f"ABC{ac}{part:02d}{i:04d}", ac, part, "F" if i % 2 else "M", 25 + i % 40 + shift, f"h{i // 3}",
                         name=f"N{ac}{part}{i}", rel=f"R{ac}{part}{i // 3}", serial=i + 1)
            for ac in (1, 2) for part in range(1, 11) for i in range(120)]


ra, rb = base(), base(2)
# D17: AC 1 booth 2, 6 EPICs whose sex flips between the rolls; one more whose gender the OCR flagged
for k in range(6):
    ra.append(synth.person(f"FLP000000{k}", 1, 2, "M", 40, f"f{k}", serial=200 + k))
    rb.append(synth.person(f"FLP000000{k}", 1, 2, "F", 42, f"f{k}", serial=200 + k))
ra.append(synth.person("FLP0000009", 1, 2, "M", 40, "f9", serial=210))
rb.append(synth.person("FLP0000009", 1, 2, "F", 42, "f9", serial=210, flags=["gender"]))
# D18: AC 2 booth 3 gets 120 extra men (a barracks-like booth): 60 F / 180 M -> 333 women per 1000 men
for k in range(120):
    ra.append(synth.person(f"MEN00{k:05d}", 2, 3, "M", 30, f"b{k}", serial=300 + k))
# D18 third gender: AC 2 booth 4 has 6 electors recorded third gender (tested via raw value)
# E20: AC 1 booth 5, one house with 30 electors and 30 different relatives' names
for k in range(30):
    ra.append(synth.person(f"CNG00000{k:02d}", 1, 5, "M", 30 + k, "BIGHOUSE", name=f"C{k}", rel=f"CR{k}", serial=400 + k))
# E21: AC 2 booth 6, every house number a placeholder
for r in ra:
    if r["ac"] == 2 and r["part"] == 6:
        r["house_no"] = "0"
# E22: the same person-like record in house "77" of two booths of AC 1, under different EPICs (3 pairs)
for k in range(3):
    ra.append(synth.person(f"XBA000000{k}", 1, 8, "M", 50 + k, "77", name=f"XB{k}", rel=f"XR{k}", serial=500 + k))
    ra.append(synth.person(f"XBB000000{k}", 1, 9, "M", 50 + k, "77", name=f"XB{k}", rel=f"XR{k}", serial=500 + k))
# E23: AC 2 booth 7, 4 houses of 12 electors each fully removed in roll b
for hh in range(4):
    for k in range(12):
        ra.append(synth.person(f"CH{hh}000{k:04d}", 2, 7, "M", 30 + k, f"CH{hh}", serial=600 + 12 * hh + k))

with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, A, ra)
    synth.write_roll(tmp, B, rb)
    con = duckdb.connect()
    P.build_people(con, tmp, A)
    P.build_people(con, tmp, B)
    con.execute("UPDATE people SET g = 'T' WHERE roll = ? AND ac = 2 AND part = 4 AND serial <= 6", [A])
    d17 = H.d17_gender_flips(con, A, B)
    d18 = H.d18_sex_ratio(con, A)
    e20 = H.e20_congested(con, A)
    e21 = H.e21_placeholders(con, A)
    e22 = H.e22_house_across_booths(con, A)
    e23 = H.e23_household_churn(con, A, B)


def idx(out, variant, unit="booth"):
    return {(r["ac"], r["part"]): r for r in out.rows if r["unit"] == unit and r["threshold_variant"] == variant}


f = idx(d17, "primary")
check(f[(1, 2)]["count"] == 6 and f[(1, 2)]["count_all"] == 7 and f[(1, 2)]["flag"], f"D17: 6 sex flips flagged, the OCR-flagged one only in count_all (got {f[(1, 2)]})")
check(not f[(1, 1)]["flag"], "D17 control: ordinary booth")
check(any(r["unit"] == "step" and r["expected"] is not None for r in d17.rows), "D17 reports the OCR-noise expectation (1 in 10,000)")
s = idx(d18, "primary")
check(s[(2, 3)]["flag"] and s[(2, 3)]["rate"] < 400, f"D18: booth with 333 women per 1000 men flagged (got {s[(2, 3)]})")
check(not s[(1, 1)]["flag"], "D18 control: balanced booth")
check(idx(d18, "third_gender")[(2, 4)]["flag"], "D18: cluster of 6 third-gender electors flagged")
check(idx(e20, "primary")[(1, 5)]["count"] == 1 and idx(e20, "primary")[(1, 5)]["flag"], "E20: house of 30 unrelated electors flagged")
check(idx(e20, "primary").get((1, 1), {"count": 0})["count"] == 0, "E20 control: houses of 3 not counted")
check(idx(e21, "primary")[(2, 6)]["flag"], "E21: booth with all placeholder house numbers flagged")
check(not idx(e21, "primary")[(1, 1)]["flag"], "E21 control: booth with real house numbers")
x = {r["ac"]: r for r in e22.rows if r["unit"] == "ac"}
check(x[1]["count"] == 3 and x[1]["expected"] < 1, f"E22: 3 cross-booth same-house pairs vs a small control (got {x[1]})")
c = idx(e23, "removed_10_80")
check(c[(2, 7)]["count"] == 4 and c[(2, 7)]["flag"], f"E23: booth with 4 fully removed houses flagged (got {c[(2, 7)]})")
check(not any(isinstance(v, str) and ("BIGHOUSE" in v or v.startswith(("CNG", "FLP"))) for o in (d17, d18, e20, e21, e22, e23)
              for r in o.rows for v in r.values()), "public rows carry no EPICs or house numbers")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
