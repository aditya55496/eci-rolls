#!/usr/bin/env python3
"""When the state-wide deep analysis should run. Run: python3 test_deep_due.py"""
import orchestrate as O


def c(ocr=(0, 0), parquet=(0, 0), analysis=(0, 0), done=(100, 70, 71)):
    return {"ocr": {"pending": ocr[0], "claimed": ocr[1], "done": done[0]},
            "parquet": {"pending": parquet[0], "claimed": parquet[1], "done": done[1]},
            "analysis": {"pending": analysis[0], "claimed": analysis[1], "done": done[2]}}


fails = []
for name, got, want in [
    ("waits while OCR has work", O.deep_due(c(ocr=(5, 0)), None), None),
    ("waits while parquet runs", O.deep_due(c(parquet=(0, 1)), None), None),
    ("waits while analysis runs", O.deep_due(c(analysis=(2, 0)), None), None),
    ("waits when nothing was analysed", O.deep_due(c(done=(0, 0, 0)), None), None),
    ("due when everything is quiet", O.deep_due(c(), None), "71:70"),
    ("not again for the same state of the data", O.deep_due(c(), "71:70"), None),
    ("again after more ACs were analysed", O.deep_due(c(done=(100, 71, 72)), "71:70"), "72:71"),
    ("not again after a failed run on the same data", O.deep_due(c(), "71:70:failed"), None),
    ("again after a failure once the data changed", O.deep_due(c(done=(100, 71, 72)), "71:70:failed"), "72:71"),
]:
    ok = got == want
    print(("PASS " if ok else "FAIL ") + f"{name} (got {got!r})")
    if not ok:
        fails.append(name)
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
