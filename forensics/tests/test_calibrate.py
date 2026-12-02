#!/usr/bin/env python3
"""Tests for forensics.calibrate (T2b, plan P8). Run: python3 forensics/tests/test_calibrate.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import duckdb  # noqa: E402

from forensics import calibrate as C  # noqa: E402
from forensics import people as P  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


check(C.percentile([0.5] + [1.0] * 99, 1) == 0.5, "1st percentile (nearest rank) of 100 values is the lowest")
check(C.percentile([0.2, 0.4, 0.6, 0.8, 1.0], 50) == 0.6, "50th percentile (nearest rank)")
check(C.ac_sample(20261202, 5) == C.ac_sample(20261202, 5) and len(set(C.ac_sample(20261202, 5))) == 5,
      "AC sample is deterministic and has 5 distinct ACs")

# 100 people in both rolls of one booth: 98 same name, 2 with one letter changed (OCR-like); ages progress by 2 years.
a, b = [], []
for i in range(100):
    nm = f"नाम{i:03d}"
    a.append(synth.person(f"ABC{i:07d}", 1, 1, age=30 + (i % 40), serial=i + 1, name=nm, rel=f"पिता{i:03d}"))
    b.append(dict(epic=f"ABC{i:07d}", ac=1, part=1, page=3, serial_no=i + 1, relation_type="Father", gender_std="M",
                  age=32 + (i % 40), house_no="1", name=(nm[:-1] + "X") if i < 2 else nm, relation_name=f"पिता{i:03d}"))
b.append(dict(epic="ABC9999999", ac=1, part=1, page=3, serial_no=200, relation_type="Father", gender_std="F",
              age=99, house_no="1", name="नाम000", relation_name="पिता000"))   # different sex: not a same-person pair
with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, "S28-2025-FIR", a)
    synth.write_text(tmp, "S28-2027-DR", b)
    con = duckdb.connect()
    P.build_people(con, tmp, "S28-2025-FIR")
    P.build_people(con, tmp, "S28-2027-DR")
    res = C.calibrate(con, "S28-2025-FIR", "S28-2027-DR", 2.0)
check(res["pairs"] == 100, f"same-EPIC, same-sex, age-consistent pairs counted (got {res['pairs']})")
check(abs(res["name_p1"] - (1 - 1 / 6)) < 1e-9, f"name threshold = 1st percentile similarity (got {res['name_p1']})")
check(res["rel_p1"] == 1.0, "relation-name threshold 1.0 when all agree")
check(res["false_match_rate"] == 0.0, f"neighbouring different people never pass both thresholds (got {res['false_match_rate']})")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
