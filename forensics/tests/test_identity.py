#!/usr/bin/env python3
"""Tests for forensics.checks_identity A1, A2 (T3). Run: python3 forensics/tests/test_identity.py"""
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


def base():
    rows = []
    for ac in (1, 2):
        for part in range(1, 11):
            for i in range(60):
                rows.append(synth.person(f"ABC{ac}{part:02d}{i:04d}",
                                         ac, part, "F" if i % 2 else "M", 20 + i, str(i), serial=i + 1))
    return rows


rows = base()
# planted: the same person (same EPIC and fields) in AC 1 booth 3 and AC 2 booth 4
rows.append(synth.person("ZZZ0000001", 1, 3, age=50, name="DUPNAME", rel="DUPREL", serial=101))
rows.append(synth.person("ZZZ0000001", 2, 4, age=50, name="DUPNAME", rel="DUPREL", serial=101))
# a pipeline double read: same EPIC, same booth, same serial
rows.append(synth.person("ZZZ0000002", 1, 5, age=33, name="DBL", rel="DBLR", serial=102))
rows.append(synth.person("ZZZ0000002", 1, 5, age=33, name="DBL", rel="DBLR", serial=102))
# an EPIC collision: two different people on one EPIC in AC 1 booth 6
rows.append(synth.person("ZZZ0000003", 1, 6, age=25, name="PERSONONE", rel="FATHERONE", serial=103))
rows.append(synth.person("ZZZ0000003", 1, 6, g="F", age=70, name="OTHERWOMAN", rel="HUSBANDTWO", serial=104))
# a cluster: 6 duplicated EPICs inside AC 2 booth 7 (12 records)
for k in range(6):
    for s in (0, 1):
        rows.append(synth.person(f"YYY000000{k}", 2, 7, age=40 + k, name=f"CL{k}", rel=f"CR{k}", serial=200 + 2 * k + s))
# control: two EPICs one character apart (different people, not a duplicate)
rows.append(synth.person("QQQ0000010", 1, 8, serial=300))
rows.append(synth.person("QQQ0000011", 1, 8, serial=301))
# A2: an invalid EPIC cluster in AC 1 booth 9 (4 records) and a legacy EPIC (valid) in AC 1 booth 10
for k in range(4):
    rows.append(synth.person(f"AB1234{k}", 1, 9, serial=400 + k))
rows.append(synth.person("UT/01/001/123456", 1, 10, serial=500))

# 5 duplicated EPICs in AC 1 booth 4 whose EPIC the OCR flagged as uncertain: context only, never a flag (pitfall 5)
for k in range(5):
    for s_ in (0, 1):
        rows.append(synth.person(f"FLG000000{k}", 1, 4, age=30 + k, name=f"FL{k}", rel=f"FR{k}", serial=600 + 2 * k + s_,
                                 flags=["epic"]))
# AG2 on T2b: an OCR-noisy duplicate of the SAME person (one letter off in an 8-letter name, sim 0.875 < 0.88) must not
# be called a collision of two people; it is 'uncertain'
rows.append(synth.person("ZZZ0000004", 1, 2, age=45, name="ABCDEFGH", rel="RELATIVE", serial=700))
rows.append(synth.person("ZZZ0000004", 2, 2, age=45, name="ABCDEFGX", rel="RELATIVE", serial=700))
with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, R, rows)
    con = duckdb.connect()
    P.build_people(con, tmp, R)
    a1 = I.a1_duplicate_epic(con, R)
    a2 = I.a2_epic_format(con, R)

cls = {(e["epic"], e["detail"]["class"], e["detail"]["identity"]) for e in a1.examples}
check(("ZZZ0000001", "other_ac", "same_person") in cls, "same person on one EPIC in two ACs: class other_ac, same_person")
check(("ZZZ0000002", "same_booth_same_serial", "same_person") in cls, "pipeline double read classed same_booth_same_serial")
check(("ZZZ0000003", "same_booth", "collision") in cls, "two different people on one EPIC classed collision")
check(("ZZZ0000004", "other_ac", "uncertain") in cls, "an OCR-noisy same-person duplicate is uncertain, not a collision (AG2)")
check(not any(e["epic"].startswith("QQQ") for e in a1.examples), "control: EPICs one character apart are not duplicates")
booth = {(r["ac"], r["part"]): r for r in a1.rows if r["unit"] == "booth"}
check(booth[(2, 7)]["flag"] and booth[(2, 7)]["count"] == 12, f"booth with 6 duplicated EPICs flagged (got {booth.get((2, 7))})")
check(not booth[(1, 1)]["flag"], "ordinary booth not flagged")
check(booth[(1, 4)]["count"] == 0 and booth[(1, 4)]["count_all"] == 10 and not booth[(1, 4)]["flag"],
      f"OCR-flagged EPIC duplicates are counted in count_all only and never flagged (got {booth.get((1, 4))})")
check(all(set(I.PUBLIC_COLUMNS) <= set(r) for r in a1.rows), "rows carry every public column (plan P2.4)")
check(not any("ZZZ" in str(v) or "DUPNAME" in str(v) for r in a1.rows for v in r.values()), "public rows carry no EPIC or name")

b2 = {(r["ac"], r["part"]): r for r in a2.rows if r["unit"] == "booth" and r["threshold_variant"] == "primary"}
check(b2[(1, 9)]["flag"] and b2[(1, 9)]["count"] == 4, f"booth with 4 invalid EPICs flagged (got {b2.get((1, 9))})")
check(b2[(1, 10)]["count"] == 0, "legacy EPIC is valid in the primary variant")
lv = {(r["ac"], r["part"]): r for r in a2.rows if r["unit"] == "booth" and r["threshold_variant"] == "legacy_invalid"}
check(lv[(1, 10)]["count"] == 1, "legacy EPIC counted as invalid in the legacy_invalid variant")
pref = {r["prefix"]: r for r in a2.prefixes}
check(pref["ABC"]["count"] > 1000 and not pref["ABC"]["rare"] and pref["ZZZ"]["rare"], "prefix table with rare prefixes")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
