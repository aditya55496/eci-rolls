#!/usr/bin/env python3
"""archive_runner.pack: many small output files -> one tar (Drive accepts only a few new files per second).
Run: python3 test_archive_pack.py"""
import os
import tarfile
import tempfile

import archive_runner as A

fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


with tempfile.TemporaryDirectory() as tmp:
    for i in range(50):
        p = os.path.join(tmp, "eci-s28-ocr", "ocr", "S28", "7", f"{i}.jsonl.gz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(os.urandom(100))
    out = A.pack(tmp, "out/S28/7/v6")
    files = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs]
    check(len(files) == 1 and files[0].endswith(os.path.join("packed", "out_S28_7_v6.tar")),
          f"one tar under packed/, named after the item (got {files})")
    with tarfile.open(files[0]) as t:
        names = sorted(m.name for m in t.getmembers() if m.isfile())
    check(len(names) == 50 and names[0].startswith("eci-s28-ocr/ocr/S28/7/"),
          f"every file inside with its bucket path (got {len(names)}, {names[:1]})")
    check(not out.startswith(tmp), "the tar is built outside the fetched tree (so it does not pack itself)")
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
