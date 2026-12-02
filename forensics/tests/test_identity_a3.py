#!/usr/bin/env python3
"""Tests for A3 (one person, several EPICs) with its namesake controls. Run: python3 forensics/tests/test_identity_a3.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import duckdb  # noqa: E402

from forensics import checks_identity as I  # noqa: E402
from forensics import people as P  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


R = "S28-2026-FIR"
rows = []
for ac in (1, 2):
    for part in range(1, 11):
        for i in range(60):
            rows.append(synth.person(f"ABC{ac}{part:02d}{i:04d}", ac, part, "F" if i % 2 else "M", 20 + i, str(i), serial=i + 1))
# planted (house variant): 4 people each listed twice under two EPICs in the same house of AC 1 booth 3
for k in range(4):
    for s in (0, 1):
        rows.append(synth.person(f"DUP{k}00000{s}", 1, 3, age=40 + k + s, house="H9", name=f"P{k}", rel=f"F{k}", serial=100 + 2 * k + s))
# planted (booth variant): 4 people listed twice in AC 2 booth 5, different houses
for k in range(4):
    for s in (0, 1):
        rows.append(synth.person(f"BDP{k}00000{s}", 2, 5, age=50 + k, house=f"X{k}{s}", name=f"Q{k}", rel=f"G{k}", serial=100 + 2 * k + s))
# control, namesake village: one name/relation pair 6 times at widely spread ages in AC 2 booth 8
for k in range(6):
    rows.append(synth.person(f"NMS{k}000000", 2, 8, age=20 + 11 * k, house=f"V{k}", name="COMMONNAME", rel="COMMONFATHER", serial=100 + k))

with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, R, rows)
    con = duckdb.connect()
    P.build_people(con, tmp, R)
    out = I.a3_one_person_many_epics(con, R)

b = {(r["unit"], r["ac"], r["part"], r["threshold_variant"]): r for r in out.rows}
h = b[("booth:house", 1, 3, "primary")]
check(h["count"] == 4 and h["flag"], f"house variant: 4 same-person pairs flagged (got {h})")
check(h["expected"] is not None and h["expected"] < 1, "house variant reports the house-shuffle control as expected")
check(abs(I.a3_house_expectation(4, {"h": 8}, 68) - 4 * 56 / (68 * 67)) < 1e-12,
      "house control = same-name pairs x sum n_h(n_h-1) / N(N-1) (exact shuffle expectation)")
bb = b[("booth:booth", 2, 5, "primary")]
check(bb["count"] == 4 and bb["flag"], f"booth variant: 4 pairs in different houses flagged (got {bb})")
nv = b.get(("booth:booth", 2, 8, "primary"))
check(nv is None or not nv["flag"], f"namesake village (6 same names, ages 11 years apart) not flagged (got {nv})")
check(b[("booth:house", 1, 1, "primary")]["count"] == 0, "ordinary booth has no pairs")
check(any(v == "age_pm2" for (_, _, _, v) in b), "sensitivity variants are reported")
check(not any("DUP" in str(v) or "P0" == v for r in out.rows for v in r.values()), "public rows carry no EPICs or names")
check(sum(1 for e in out.examples if e["detail"]["variant"] == "house") == 4, "one private example per house pair")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
