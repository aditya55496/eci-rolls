#!/usr/bin/env python3
"""Fill parts that the Drive archive lacks for a roll fetched by the archive door, through the captcha door (Indian IP).

  python3 fill_holes.py S28 2024-GE 19 26
Runs do_captcha against the roll's own fetch project: parts already stored there are skipped (hub.known), so only the
holes are downloaded, and the parts index is rewritten with every stored part, so the planner OCRs the new ones.
"""
import os
import sys

import registry as R

state, roll, acs = sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]]
os.environ["FETCH_PROJECT"] = R.projects(state)[R.fetch_stage(state, roll)]
import fetch_runner as F                         # noqa: E402  (reads FETCH_PROJECT at import)
from scrape_hub_client import HubClient          # noqa: E402

spec = dict(R.spec(state, roll), door="captcha")
rid = R.roll_id(state, roll)          # stored keys and records use the roll id (S28-2024-GEN-FIR), not the registry key
hub = HubClient(os.environ["FETCH_PROJECT"], note=f"fill holes {rid}")
try:
    for ac in acs:
        res = F.do_captcha(hub, state, ac, rid, spec)
        print(f"{rid} AC {ac}: {res}", flush=True)
finally:
    hub.close()
