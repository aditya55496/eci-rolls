#!/usr/bin/env python3
"""Tests for A4 (one EPIC, several people) and A5 (EPIC replaced). Run: python3 forensics/tests/test_identity_a45.py"""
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


A, B = "S28-2025-FIR", "S28-2026-DR"
check(I.dyears(A, B) == 1.5 and I.dyears("S28-2026-FIR", "S28-2027-DR") == 0.5 and I.dyears("S28-2024-GEN-FIR", "S28-2027-DR") == 3.0,
      "qualifying-date gaps: 2025 FIR -> 2026 DR 1.5, 2026 FIR -> 2027 DR 0.5, 2024 -> 2027 3.0")


def base(roll_shift):
    rows = []
    for ac in (1, 2):
        for part in range(1, 11):
            for i in range(60):
                rows.append(synth.person(f"ABC{ac}{part:02d}{i:04d}", ac, part, "F" if i % 2 else "M", 20 + i + roll_shift,
                                         f"h{i}", name=f"N{ac}{part}{i}", rel=f"R{ac}{part}{i}", serial=i + 1))
    return rows


ra, rb = base(0), base(2)
# A4 planted: in AC 1 booth 3, five EPICs now belong to completely different people (name, relation, sex, age)
for k in range(5):
    ra.append(synth.person(f"SWP000000{k}", 1, 3, "M", 40, "s", name=f"ORIGINALMAN{k}", rel=f"FATHERA{k}", serial=100 + k))
    rb.append(synth.person(f"SWP000000{k}", 1, 3, "F", 70, "s", name=f"WOMANZZ{k}", rel=f"HUSBANDQQ{k}", serial=100 + k))
# A4 control: same EPIC, one-letter OCR change in the name
ra.append(synth.person("OCR0000001", 1, 4, "M", 40, "s", name="SURESHKUMAR", rel="RAMESH", serial=100))
rb.append(synth.person("OCR0000001", 1, 4, "M", 42, "s", name="SURESHKUMAP", rel="RAMESH", serial=100))
# A5 planted: five people in five AC 2 houses lose their EPIC and reappear under new EPICs (same names, house, age + 2)
for k in range(5):
    ra.append(synth.person(f"OLD000000{k}", 2, 6, "M", 30 + k, f"H7{k}", name=f"REPL{k}", rel=f"RF{k}", serial=100 + k))
    rb.append(synth.person(f"NEW000000{k}", 2, 9, "M", 32 + k, f"H7{k}", name=f"REPL{k}", rel=f"RF{k}", serial=100 + k))
# A5 control: a removed person and a newcomer with the same name but in another house
ra.append(synth.person("GONE000001", 2, 7, "M", 50, "H1", name="SAMENAME", rel="SAMEFATHER", serial=200))
rb.append(synth.person("CAME000001", 2, 7, "M", 52, "H2", name="SAMENAME", rel="SAMEFATHER", serial=200))

with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, A, ra)
    synth.write_roll(tmp, B, rb)
    con = duckdb.connect()
    P.build_people(con, tmp, A)
    P.build_people(con, tmp, B)
    a4 = I.a4_one_epic_many_people(con, A, B)
    a5 = I.a5_epic_replaced(con, A, B)

b4 = {(r["ac"], r["part"], r["threshold_variant"]): r for r in a4.rows if r["unit"] == "booth"}
check(b4[(1, 3, "primary")]["count"] == 5 and b4[(1, 3, "primary")]["flag"], f"A4: 5 EPICs taken over by other people flagged (got {b4.get((1, 3, 'primary'))})")
check(b4[(1, 4, "primary")]["count"] == 0, "A4 control: a one-letter OCR name change is not a different person")
check(any(v == "sim_0.6" for (_, _, v) in b4), "A4 sensitivity variants reported")
b5 = {(r["ac"], r["part"], r["threshold_variant"]): r for r in a5.rows if r["unit"] == "booth"}
check(b5[(2, 6, "primary")]["count"] == 5 and b5[(2, 6, "primary")]["flag"], f"A5: 5 replaced EPICs flagged in the old booth (got {b5.get((2, 6, 'primary'))})")
check(b5.get((2, 7, "primary"), {}).get("count", 0) == 0, "A5 control: same name in another house is not a replacement")
check({e["epic"] for e in a5.examples} == {f"OLD000000{k}" for k in range(5)}, "A5 private examples name the old EPICs")
check(not any("REPL" in str(v) or "OLD0" in str(v) for r in a5.rows for v in r.values()), "public rows carry no EPICs or names")

# power limit, stated rather than hidden: 3 events against an expectation of ~0.2 in 20 booths cannot reach BH q < 0.01
from forensics import stats as S  # noqa: E402
ps = [S.poisson_sf(3, 0.2)] + [1.0] * 19
check(S.bh(ps)[0] > 0.01, "power limit: 3 events vs 0.2 expected among 20 booths is not significant after BH")

# exact control (plan P10 v0.5.2): 5 replacements in ONE house of booth 9 (65 electors, 5 of them in that house) give
# an expected 5 x 5/65 matches if houses were shuffled at random; the control must equal that, not a noisy sample
ra2 = base(0) + [synth.person(f"ONE000000{k}", 2, 6, "M", 30 + k, "HX", name=f"ONEH{k}", rel=f"OF{k}", serial=100 + k) for k in range(5)]
rb2 = base(2) + [synth.person(f"NWX000000{k}", 2, 9, "M", 32 + k, "HX", name=f"ONEH{k}", rel=f"OF{k}", serial=100 + k) for k in range(5)]
with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, A, ra2)
    synth.write_roll(tmp, B, rb2)
    con = duckdb.connect()
    P.build_people(con, tmp, A)
    P.build_people(con, tmp, B)
    one = {(r["ac"], r["part"]): r for r in I.a5_epic_replaced(con, A, B).rows if r["threshold_variant"] == "primary"}
check(abs(one[(2, 6)]["expected"] - 5 * 5 / 65) < 1e-9 and one[(2, 6)]["flag"],
      f"A5 control is the exact shuffle expectation 5 x 5/65 (got {one[(2, 6)]['expected']})")
check(b5[(2, 6, "primary")]["expected"] == I.CONTROL_FLOOR, "A5 spread case: exact expectation 5/65 is below the 0.2 floor")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
