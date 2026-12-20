#!/usr/bin/env python3
"""OCR stage: claim a part -> fetch its PDF from the bucket -> eci_ocr (CRNN + Tesseract)
-> upload ocr/<roll>/<ac>/<part>.jsonl.gz -> record -> complete.
Lives in the eci-rolls repo root so eciocr/ and models/ resolve relatively.

Queue item (project s28-ocr): key "<roll>/<ac>/<part>",
  payload {"roll": "2027-ssr-draft", "ac": 1, "part": 7, "pdf_key": optional}
pdf_key defaults to <FETCH_PROJECT>/pdf/<roll>/<ac>/<part>.pdf (what fetch_runner writes).
"""
import gzip
import hashlib
import os
import subprocess
import sys
import tempfile

import hubloop

HERE = os.path.dirname(os.path.abspath(__file__))
ECI_OCR = os.path.join(HERE, "eciocr", "prod", "eci_ocr.py")
PROJECT = os.environ.get("OCR_PROJECT", "s28-ocr")
FETCH_PROJECT = os.environ.get("FETCH_PROJECT", "s28-fetch")
CRNN = os.environ.get("ECI_CRNN", "models/c11q")
OCR_TIMEOUT = int(os.environ.get("ECI_OCR_TIMEOUT", "1800"))   # one part; a hung engine must not hold the claim forever


def ocr_key(roll, ac, part):
    return f"ocr/{roll}/{ac}/{part}.jsonl.gz"


def do_item(hub, item):
    pl = item["payload"]
    roll, ac, part = str(pl["roll"]), int(pl["ac"]), int(pl["part"])
    pdf_key = pl.get("pdf_key") or f"{FETCH_PROJECT}/pdf/{roll}/{ac}/{part}.pdf"
    pdf_bytes = hubloop.get_object(hub, pdf_key)
    with tempfile.TemporaryDirectory() as tmp:
        pdf, out = os.path.join(tmp, "in.pdf"), os.path.join(tmp, "out.jsonl")
        with open(pdf, "wb") as f:
            f.write(pdf_bytes)
        cmd = [sys.executable, ECI_OCR, pdf, "--out", out, "--crnn", CRNN,
               "--workers", os.environ.get("ECI_OCR_WORKERS", "2")]
        if os.environ.get("ECI_OCR_PAGES"):
            cmd += ["--pages", os.environ["ECI_OCR_PAGES"]]
        try:
            r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=OCR_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"eci_ocr timed out after {OCR_TIMEOUT}s")
        if r.returncode != 0:
            raise RuntimeError(f"eci_ocr exit {r.returncode}: {(r.stderr or r.stdout)[-300:]}")
        if not os.path.exists(out):
            raise RuntimeError("eci_ocr wrote no output file")
        with open(out, "rb") as f:
            data = f.read()
    n = sum(1 for ln in data.splitlines() if ln.strip())
    if n == 0:
        raise RuntimeError("eci_ocr read 0 records (blank or unreadable PDF?)")
    hub.upload_many([(ocr_key(roll, ac, part), gzip.compress(data, mtime=0), "application/gzip")])
    hub.record(f"{roll}/{ac}/{part}", {"roll": roll, "ac": ac, "part": part, "records": n,
                                        "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(), "crnn": CRNN})
    hub.metric("ocr_records", n)
    return n


if __name__ == "__main__":
    sys.exit(hubloop.run(PROJECT, do_item, "records"))
