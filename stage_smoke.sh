#!/bin/bash
# Component test of every stage on real S28 AC1 data, through the planner. Log: /tmp/smoke.log
set -u; cd /workspaces/eci-rolls
export SCRAPE_HUB_URL=https://eci-hub.aditya55496.workers.dev SCRAPE_HUB_TOKEN=$(cat /workspaces/eci-hub/.hubtoken) SCRAPE_MAX_HOURS=2
echo "code $(git rev-parse --short=12 HEAD) dirty_tracked=$(git status --porcelain --untracked-files=no | wc -l)"
run(){ echo "---- $*"; "$@" 2>&1 | grep -vE "^\s*$" | tail -${TAILN:-6}; }
run python3 eci_plan.py setup S28
run python3 eci_plan.py fetch S28 --rolls 2027-DR --acs 1
run env FETCH_PROJECT=eci-s28-fetch python3 fetch_runner.py
run python3 eci_plan.py fetch S28 --rolls 2026-DR,2026-FIR --acs 1
run env FETCH_PROJECT=eci-s28-fetch ECI_PART_LIMIT=2 python3 fetch_runner.py
run python3 eci_plan.py text S28 --acs 1
TAILN=8 run env SCRAPE_POOL_PROJECT=eci-s28-text python3 ssrtext_task.py
run python3 eci_plan.py ocr S28 --acs 1 --parts 1,2 --include-partial
TAILN=10 run env SCRAPE_POOL_PROJECT=eci-s28-ocr python3 ocr_any_task.py
run python3 eci_plan.py parquet S28 --acs 1
TAILN=8 run env SCRAPE_POOL_PROJECT=eci-s28-parquet python3 parquet_any_task.py
run python3 eci_plan.py status S28
echo SMOKE_END
