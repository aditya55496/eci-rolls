"""The hourly driver, kept in its own app so that a `modal run modal_orchestrator.py` test can never trigger it
(a Cron inside that app fired during a live test run on 2026-12-01). Arm the whole thing only on purpose:

    modal deploy modal_orchestrator.py      # the tick / OCR functions, with the checkout's commit baked in
    modal deploy modal_cron.py              # this schedule; it calls the deployed tick
    modal app stop eci-cron                 # disarm

Each hour, per state: keep registry.WINDOW_ACS ACs in flight and carry them through every stage, under the
governor's daily and monthly caps (modal_orchestrator.py). One tick at a time (the tick has max_containers=1).
"""
import os

import modal

app = modal.App("eci-cron")
STATES = os.environ.get("ECI_STATES", "S28")
OCR_N, OCR_HOURS = 40, 0.5             # per account: OCR fleet up to 40 containers per launch (sized to the work)
DAILY_CAP, MONTHLY_CAP = 28.0, 28.0       # per account; < its $30 credit (user 2026-12-01: may spend the credit)
WINDOW_ACS = 30                     # ACs in flight; R2 bills the monthly average, PDFs leave right after OCR


@app.function(image=modal.Image.debian_slim(python_version="3.12"), schedule=modal.Cron("0 * * * *"),
              timeout=7 * 3600, max_containers=1)
def cron_tick():
    tick = modal.Function.from_name("eci", "tick")
    for state in STATES.split(","):
        # code "" -> the deployed tick uses the commit baked into its image (ECI_CODE_COMMIT)
        r = tick.remote(state, "", "", OCR_N, OCR_HOURS, DAILY_CAP, MONTHLY_CAP, False, True, WINDOW_ACS)
        print(state, r.get("log"), r.get("counts"))
