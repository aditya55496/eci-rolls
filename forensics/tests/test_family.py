#!/usr/bin/env python3
"""Tests for forensics.checks_family C12-C16 (T5). Run: python3 forensics/tests/test_family.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import duckdb  # noqa: E402

from forensics import checks_family as F  # noqa: E402
from forensics import people as P  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


A, B = "S28-2025-FIR", "S28-2026-DR"


def base(shift=0):
    return [synth.person(f"ABC{ac}{part:02d}{i:04d}", ac, part, "F" if i % 2 else "M", 25 + i % 40 + shift, f"h{i}",
                         name=f"N{ac}{part}{i}", rel=f"R{ac}{part}{i}", serial=i + 1)
            for ac in (1, 2) for part in range(1, 11) for i in range(60)]


ra, rb = base(), base(2)
# C12: AC 1 booth 2, 4 houses where the "son" is older than his father (father listed, unique, same house)
for k in range(4):
    ra.append(synth.person(f"FAT000000{k}", 1, 2, "M", 30, f"P{k}", name=f"FATHER{k}", rel=f"GF{k}", rtype="F", serial=100 + 2 * k))
    ra.append(synth.person(f"SON000000{k}", 1, 2, "M", 40, f"P{k}", name=f"SON{k}", rel=f"FATHER{k}", rtype="F", serial=101 + 2 * k))
# C12 control: a correct father-son pair (father 65, son 35)
ra.append(synth.person("FATOK00001", 1, 3, "M", 65, "Q1", name="DADY", rel="GDADY", rtype="F", serial=100))
ra.append(synth.person("SONOK00001", 1, 3, "M", 35, "Q1", name="KIDY", rel="DADY", rtype="F", serial=101))
# C13 (i): AC 2 booth 2, 4 women listed with a husband, aged 16 (3 sit at the stated power limit)
for k in range(4):
    ra.append(synth.person(f"WIF000000{k}", 2, 2, "F", 16, f"W{k}", name=f"WIFE{k}", rel=f"HUSB{k}", rtype="H", serial=100 + k))
# C13 (ii): AC 2 booth 3, 4 couples where the husband is 50 years older
for k in range(4):
    ra.append(synth.person(f"HUS000000{k}", 2, 3, "M", 75, f"C{k}", name=f"OLDHUS{k}", rel=f"HF{k}", rtype="F", serial=100 + 2 * k))
    ra.append(synth.person(f"WFY000000{k}", 2, 3, "F", 25, f"C{k}", name=f"YW{k}", rel=f"OLDHUS{k}", rtype="H", serial=101 + 2 * k))
# C13 (iii): the only person named as a wife's husband in her house is recorded female
ra.append(synth.person("HSF0000001", 2, 4, "F", 40, "D1", name="HUSFEM", rel="X", rtype="F", serial=100))
ra.append(synth.person("WFF0000001", 2, 4, "F", 38, "D1", name="WF1", rel="HUSFEM", rtype="H", serial=101))
# C14: AC 1 booth 5, 4 men listed with a husband's name; AC 1 booth 6, 4 people whose relative's name is their own
for k in range(4):
    ra.append(synth.person(f"MHS000000{k}", 1, 5, "M", 40, f"m{k}", name=f"MAN{k}", rel=f"SOMEONE{k}", rtype="H", serial=100 + k))
    ra.append(synth.person(f"SLF000000{k}", 1, 6, "M", 40, f"s{k}", name=f"SAMEPERSON{k}", rel=f"SAMEPERSON{k}", serial=100 + k))
# C15: AC 2 booth 6, 5 EPICs whose father's name changes completely; 1 woman whose father becomes her husband (benign)
for k in range(5):
    ra.append(synth.person(f"REL000000{k}", 2, 6, "M", 40, f"r{k}", name=f"PER{k}", rel=f"FIRSTFATHER{k}", rtype="F", serial=100 + k))
    rb.append(synth.person(f"REL000000{k}", 2, 6, "M", 42, f"r{k}", name=f"PER{k}", rel=f"ZZQQXXWW{k}", rtype="F", serial=100 + k))
ra.append(synth.person("MAR0000001", 2, 6, "F", 24, "rm", name="BRIDE", rel="HERFATHER", rtype="F", serial=110))
rb.append(synth.person("MAR0000001", 2, 6, "F", 26, "rm", name="BRIDE", rel="HERHUSBAND", rtype="H", serial=110))
# C16: AC 1 booth 7, one house with 13 "children" of one father, ages 18-78
for k in range(13):
    ra.append(synth.person(f"KID00000{k:02d}", 1, 7, "M", 18 + 5 * k, "BIG", name=f"KID{k}", rel="ONEFATHER", rtype="F", serial=100 + k))

with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, A, ra)
    synth.write_roll(tmp, B, rb)
    con = duckdb.connect()
    P.build_people(con, tmp, A)
    P.build_people(con, tmp, B)
    c12 = F.c12_parent_child(con, A)
    c13 = F.c13_spouses(con, A)
    c14 = F.c14_relation_gender(con, A)
    c15 = F.c15_relation_change(con, A, B)
    c16 = F.c16_households(con, A)


def idx(out, variant, unit="booth"):
    return {(r["ac"], r["part"]): r for r in out.rows if r["unit"] == unit and r["threshold_variant"] == variant}


y = idx(c12, "younger")
check(y[(1, 2)]["count"] == 4 and y[(1, 2)]["flag"], f"C12: 4 parents younger than their child flagged (got {y[(1, 2)]})")
check(y[(1, 3)]["count"] == 0 and idx(c12, "gap_15")[(1, 3)]["count"] == 0, "C12 control: a correct father-son pair is not counted")
check(y[(1, 2)]["expected"] is not None, "C12 reports its house-shuffle control")
w = idx(c13, "wife_under18")
check(w[(2, 2)]["count"] == 4 and w[(2, 2)]["flag"], f"C13 (i): 4 wives aged 16 flagged (got {w[(2, 2)]})")
g = idx(c13, "husband_older_30")
check(g[(2, 3)]["count"] == 4 and g[(2, 3)]["flag"], f"C13 (ii): 4 husbands 50 years older flagged (got {g[(2, 3)]})")
check(idx(c13, "husband_recorded_female")[(2, 4)]["count"] == 1, "C13 (iii): husband recorded as female counted")
check(idx(c14, "man_with_husband")[(1, 5)]["flag"], "C14 (i): 4 men listed with a husband's name flagged")
check(idx(c14, "self_reference")[(1, 6)]["flag"], "C14 (ii): 4 self-references flagged")
r15 = idx(c15, "primary")
check(r15[(2, 6)]["count"] == 5 and r15[(2, 6)]["flag"], f"C15: 5 changed father names flagged (got {r15[(2, 6)]})")
check(idx(c15, "f_to_h_women")[(2, 6)]["count"] == 1, "C15: a woman whose father's name becomes her husband's is counted apart (benign)")
h16 = idx(c16, "children_12")
check(h16[(1, 7)]["count"] == 1, "C16: a house with 13 children of one father counted")
check(idx(c16, "span_40")[(1, 7)]["count"] == 1, "C16: children's ages spanning 60 years counted")
check(not any(isinstance(v, str) and v.startswith(("FAT", "SON", "WIF", "KID", "REL")) for o in (c12, c13, c14, c15, c16)
              for r in o.rows for v in r.values()), "public rows carry no EPICs")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
