"""Read back what each stage wrote for S28 AC1 and print the evidence."""
import gzip, io, json, os
os.environ.setdefault("SCRAPE_HUB_URL", "https://eci-hub.aditya55496.workers.dev")   # before the SDK import
import pyarrow.parquet as pq
from scrape_hub_client import HubClient
import hubloop
h = HubClient("eci-s28-fetch")
g = lambda k: hubloop.get_object(h, k)
try:
    s = json.loads(g("eci-s28-text/text/S28-2027-DR/1.summary.json"))
    pdfs = s if isinstance(s, list) else s.get("pdfs", s)
    ok = sum(1 for m in pdfs if (m.get("validation") or m.get("check") or {}).get("ok") or m.get("match"))
    print(f"TEXT  2027 AC1: {len(pdfs)} PDFs parsed, {ok} match their printed totals; sample keys: {sorted(pdfs[0])[:12]}")
    hints = [json.loads(l) for l in gzip.open(io.BytesIO(g("eci-s28-text/hints/S28-2027-DR/1.jsonl.gz"))) if l.strip()]
    print(f"HINTS 2027 AC1: {len(hints)} voter records with EPIC; sample {hints[0]}")
    for part in (1, 2):
        m = json.loads(g(f"eci-s28-ocr/ocr/S28/1/{part}.summary.json"))
        print(f"OCR   part {part}: rolls {m['rolls']} records {m['records']} flag_rate {m['flag_rate']} by_roll {m['by_roll']}")
        print(f"      model_set {m['ocr_model_set']} code {m['ocr_code']} hints_used {m['hints_used']} hints_records {m['hints_records']} "
              f"repairs {m['repairs']} cpu_s {m['cpu_s']} tools {m['ocr_tools']}")
        for d in m["pdfs"]:
            print(f"      {d['roll']}: records {d.get('records')} hint_matched {d.get('hint_matched')} epic_from_2027 {d.get('epic_from_2027')} serial_check {d.get('serial_check')}")
    for roll in ("S28-2026-DR", "S28-2026-FIR"):
        t = pq.read_table(io.BytesIO(g(f"eci-s28-parquet/parquet/S28/{roll}/ac_1/data.parquet")))
        print(f"PARQ  {roll}: {t.num_rows} rows, {t.num_columns} cols, parts {sorted(set(t.column('part').to_pylist()))}; "
              f"provenance cols {[c for c in t.column_names if c.startswith(('ocr_', 'hints'))]}")
        print("      ", t.select([c for c in ("serial_no", "epic", "name", "age", "gender", "flags") if c in t.column_names]).slice(0, 2).to_pylist())
finally:
    h.close()
