#!/usr/bin/env python3
"""Tests for forensics.story (deadline module). Run: python3 forensics/tests/test_story.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import duckdb  # noqa: E402

from forensics import story as T  # noqa: E402
from forensics.tests import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


A, B = "S28-2025-FIR", "S28-2026-DR"
ra = [synth.person(f"ABC{i:07d}", 1 + i % 2, 1, "F" if i % 3 else "M", 25 + i % 60, serial=i) for i in range(100)]
ra += [synth.person("DEL0000001", 1, 1, "F", 70, code="E", ink=True, serial=200),
       synth.person("DEL0000002", 1, 1, "M", 40, code="M", ink=True, serial=201),
       synth.person("UNC0000001", 1, 1, "M", 40, code="#", ink=True, serial=202)]
rb = [r for r in ra if r["epic"] not in ("ABC0000000", "ABC0000001", "DEL0000001", "DEL0000002", "UNC0000001")]
rb += [synth.person("ABC0000001", 1, 1, serial=300), synth.person("NEW0000001", 1, 1, serial=301)]
rb = [dict(r, code="", code_ink=False) for r in rb]
with tempfile.TemporaryDirectory() as tmp:
    synth.write_roll(tmp, A, ra)
    synth.write_roll(tmp, B, rb)
    con = duckdb.connect()
    check(T.load(con, tmp, A) == (103, 2), "load counts rows and stamped deletions (E and M)")
    T.load(con, tmp, B)
    st = T.steps(con, A, B)
    mk = T.marks(con, A)
check(st["state"] == (101, 2, 1, 1), f"step: base 101 electors (stamped excluded), 2 removed (incl. '#' person), 1 transferred, 1 added (got {st['state']})")
check({r[0] for r in mk} == {"E", "M", "unclear"}, f"marks by letter, '#' kept as unclear (got {mk})")
check(sum(r[4] for r in mk if r[0] == "E" and r[3] == "60-79") == 1, "marks broken down by age band")
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
