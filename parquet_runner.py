#!/usr/bin/env python3
"""Parquet stage: claim an AC of one roll -> read its OCR parts from the bucket -> one
columnar, analysis-ready Parquet (zstd) -> upload. Nothing dropped: known fields become
columns, everything else goes to the 'extra' JSON column.

Queue item (project s28-parquet): key "<roll>/<ac>",
  payload {"roll": "2027-ssr-draft", "ac": 1, "parts": [1, 2, ...]}
Reads <OCR_PROJECT>/ocr/<roll>/<ac>/<part>.jsonl.gz, writes parquet/<roll>/ac_<ac>/data.parquet.
A missing OCR part fails the item (no silent partial ACs).
"""
import gzip
import io
import json
import math
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

import hubloop

PROJECT = os.environ.get("PARQUET_PROJECT", "s28-parquet")
OCR_PROJECT = os.environ.get("OCR_PROJECT", "s28-ocr")

STR_COLS = ["section", "code", "serial_no", "part_no", "epic", "name",
            "relation_label", "relation_name", "house_no", "age", "gender"]
SCHEMA = pa.schema(
    [("roll", pa.string()), ("ac", pa.int32()), ("part", pa.int32())] +
    [(c, pa.string()) for c in STR_COLS] +
    [("flags", pa.list_(pa.string())), ("hint_2027", pa.bool_()),
     ("code_ink", pa.bool_()), ("section_no_inferred", pa.bool_()),
     ("t_box_s", pa.float32()), ("bbox", pa.list_(pa.int32())),
     ("extra", pa.string())])
KNOWN = set(STR_COLS) | {"roll", "ac", "part", "flags", "hint_2027", "code_ink",
                         "section_no_inferred", "t_box_s", "bbox"}


def _float(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _ints(v):
    if not isinstance(v, (list, tuple)):
        return []
    out = []
    for x in v:
        f = _float(x)
        if f is None:
            return []          # not a flat numeric box: keep it in extra instead of guessing
        out.append(int(f))
    return out


def to_table(rows):
    cols = {f.name: [] for f in SCHEMA}
    for r in rows:
        cols["roll"].append(r["roll"])
        cols["ac"].append(int(r["ac"]))
        cols["part"].append(int(r["part"]))
        for c in STR_COLS:
            v = r.get(c)
            cols[c].append(None if v is None else str(v))
        fl = r.get("flags") or []
        cols["flags"].append([str(x) for x in (fl if isinstance(fl, list) else [fl])])
        cols["hint_2027"].append(bool(r.get("hint_2027")))
        cols["code_ink"].append(bool(r.get("code_ink")))
        cols["section_no_inferred"].append(bool(r.get("section_no_inferred")))
        cols["t_box_s"].append(_float(r.get("t_box_s")))
        box = _ints(r.get("bbox"))
        cols["bbox"].append(box)
        extra = {k: v for k, v in r.items() if k not in KNOWN}
        if r.get("bbox") is not None and not box:
            extra["bbox_raw"] = r["bbox"]
        cols["extra"].append(json.dumps(extra, ensure_ascii=False, default=str))
    return pa.table(cols, schema=SCHEMA)


def do_item(hub, item):
    pl = item["payload"]
    roll, ac = str(pl["roll"]), int(pl["ac"])
    parts = sorted({int(p) for p in pl.get("parts") or []})
    if not parts:
        raise ValueError("payload has no parts")
    rows = []
    for part in parts:
        data = hubloop.get_object(hub, f"{OCR_PROJECT}/ocr/{roll}/{ac}/{part}.jsonl.gz")
        for line in gzip.open(io.BytesIO(data)):
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["roll"], rec["ac"], rec["part"] = roll, ac, part
            rows.append(rec)
    if not rows:
        raise RuntimeError("no records in any OCR part")
    buf = io.BytesIO()
    pq.write_table(to_table(rows), buf, compression="zstd", compression_level=9)
    hub.upload_many([(f"parquet/{roll}/ac_{ac}/data.parquet", buf.getvalue(), "application/vnd.apache.parquet")])
    hub.record(f"{roll}/{ac}", {"roll": roll, "ac": ac, "parts": len(parts), "records": len(rows)})
    hub.metric("parquet_rows", len(rows))
    return len(rows)


if __name__ == "__main__":
    sys.exit(hubloop.run(PROJECT, do_item, "rows"))
