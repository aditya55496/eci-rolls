#!/bin/bash
# End-to-end: fetch 2 parts of S28 AC1 (2026 SIR final) -> OCR 2 pages each -> parquet. Fresh test projects.
set -u; cd /workspaces/eci-rolls
export SCRAPE_HUB_URL=https://eci-hub.aditya55496.workers.dev SCRAPE_HUB_TOKEN=$(cat /workspaces/eci-hub/.hubtoken)
T=e2e$(date +%s | tail -c 6); export FETCH_PROJECT=$T-fetch OCR_PROJECT=$T-ocr PARQUET_PROJECT=$T-parquet
echo "projects $T-*"
python3 - <<'PY'
import os; from scrape_hub_client import register_project, seed_queue
for p in (os.environ["FETCH_PROJECT"], os.environ["OCR_PROJECT"], os.environ["PARQUET_PROJECT"]): register_project(p, title="e2e")
spec = {"year": 2026, "ref": "SIR-FinalRoll", "gen": "EROLLGEN", "rev": 1, "lang": "HIN"}
print(seed_queue(os.environ["FETCH_PROJECT"], [{"key": "2026-sir-final/1", "payload": {"state": "S28", "ac": 1, "roll": "2026-sir-final", "spec": spec}}]))
PY
echo "== FETCH"; ECI_PART_LIMIT=2 timeout 900 python3 fetch_runner.py 2>&1 | tail -4
python3 - <<'PY'
import os, json, requests; from scrape_hub_client import HubClient, seed_queue
import hubloop
h = HubClient(os.environ["FETCH_PROJECT"])
s = json.loads(hubloop.get_object(h, f"{os.environ['FETCH_PROJECT']}/parts/2026-sir-final/1.json"))
h.close()
print("parts.json:", {k: (v if not isinstance(v, list) else f"{len(v)} items {v[:5]}") for k, v in s.items()})
seed_queue(os.environ["OCR_PROJECT"], [{"key": f"2026-sir-final/1/{n}", "payload": {"roll": "2026-sir-final", "ac": 1, "part": n,
           "pdf_key": f"{os.environ['FETCH_PROJECT']}/pdf/2026-sir-final/1/{n}.pdf"}} for n in s["stored"]])
seed_queue(os.environ["PARQUET_PROJECT"], [{"key": "2026-sir-final/1", "payload": {"roll": "2026-sir-final", "ac": 1, "parts": s["stored"]}}])
PY
echo "== OCR"; ECI_OCR_PAGES=3 ECI_OCR_WORKERS=2 timeout 1500 python3 ocr_runner.py 2>&1 | tail -4
echo "== PARQUET"; timeout 600 python3 parquet_runner.py 2>&1 | tail -3
python3 - <<'PY'
import os, io; import pyarrow.parquet as pq; from scrape_hub_client import HubClient; import hubloop
h = HubClient(os.environ["PARQUET_PROJECT"])
t = pq.read_table(io.BytesIO(hubloop.get_object(h, f"{os.environ['PARQUET_PROJECT']}/parquet/2026-sir-final/ac_1/data.parquet"))); h.close()
print("parquet rows", t.num_rows, "| cols", t.num_columns, "| parts", sorted(set(t.column('part').to_pylist())))
print(t.select(["roll","ac","part","serial_no","epic","age","gender"]).slice(0, 3).to_pylist())
PY
