#!/usr/bin/env python3
"""Tests for forensics.people (T2). Run: python3 forensics/tests/test_people.py"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import duckdb  # noqa: E402

from forensics import people as P  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


R = "S28-2026-FIR"
rows = [
    synth.person("ABC1234567", 1, 1, serial=1, house="12  A"),
    synth.person("UT/01/001/123456", 1, 1, serial=2, house="0"),
    synth.person("ab c123456 7", 1, 1, serial=3, house="-"),
    synth.person("XY12345", 1, 1, serial=4, flags=["age"]),
    synth.person("ABC0000001", 1, 1, serial=5, code="S", ink=True),
    synth.person("ABC0000002", 1, 1, serial=6, code="M", ink=True),
    synth.person("ABC0000003", 1, 1, serial=7, code="#", ink=True),
    synth.person("ABC0000004", 1, 1, serial=8, code="5", ink=True),
    synth.person("ABC0000005", 1, 1, serial=9, code="S", ink=False),
    synth.person("ABC0000006", 1, 2, serial=1, not_voter=True),
    synth.person("", 1, 2, serial=2),
    synth.person("ABC0000007", 1, 2, serial=3, name="  राम   कुमार. ", rtype="H", g="F"),
]
with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, R, rows)
    synth.write_text(tmp, "S28-2027-DR", [dict(epic="ABC1234567", ac=1, part=1, page=3, serial_no=1, relation_type="Mother",
                                               gender_std="F", age=41, house_no="7")])
    con = duckdb.connect()
    n = P.build_people(con, tmp, R)
    t = P.build_people(con, tmp, "S28-2027-DR")
    got = {r[0]: r for r in con.execute(
        "SELECT serial, epic, epic_class, house, house_placeholder, fl_age, mark, name, rtype, g, part FROM people "
        "WHERE roll = ? ORDER BY part, serial", [R]).fetchall() if r[10] == 1}
    p2 = con.execute("SELECT serial, name, rtype, g FROM people WHERE roll = ? AND part = 2", [R]).fetchall()
    txt = con.execute("SELECT epic, rtype, g, age, page, serial, src FROM people WHERE roll = ?", ["S28-2027-DR"]).fetchall()
    electors = {v: con.execute(f"SELECT count(*) FROM people WHERE roll = ? AND {P.elector_filter(v)}", [R]).fetchone()[0]
                for v in "abcd"}

check(n["excluded_not_voter_box"] == 1 and n["excluded_empty_epic"] == 1 and n["kept"] == 10,
      f"exclusions counted, rows kept (got {n})")
check(got[2][1] == "UT/01/001/123456" and got[2][2] == "legacy", "legacy EPIC keeps / and is classed legacy")
check(got[3][1] == "ABC1234567" and got[3][2] == "std", "EPIC spaces removed, upper-cased, classed std")
check(got[4][2] == "invalid", "short EPIC classed invalid")
check(got[1][3] == "12 a" and not got[1][4], "house key lower-cased, whitespace collapsed")
check(got[2][4] and got[3][4], "placeholder house numbers (0, -) flagged")
check(got[4][5] and not got[1][5], "test_flagged_field_excluded: OCR-flagged age is marked per record")
check(got[5][6] == "deleted:S" and got[6][6] == "deleted:M", "inked S and M are marked deleted (AG2-P-01)")
check(got[7][6] == "unclear:#" and got[8][6] == "unclear:5", "inked # and 5 are unclear, not deleted")
check(got[9][6] == "", "a code without ink is not a mark")
check(p2 == [(3, "राम कुमार", "H", "F")], f"name trimmed, spaces collapsed, punctuation removed; Hindi labels mapped (got {p2})")
check(txt == [("ABC1234567", "M", "F", 41, 3, 1, "text")], f"2027 text: relation_type and gender_std mapped, page/serial kept (got {txt})")
check(t["kept"] == 1, "2027 text rows counted")
check(electors == {"a": 8, "b": 7, "c": 6, "d": 10},
      f"elector variants: a drops S/E/R/M/Q, b also 5, c also 5/7/#, d none (got {electors})")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
