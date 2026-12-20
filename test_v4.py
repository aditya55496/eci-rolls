"""Hub v0.4 regression tests: one check per bug fixed. Prints the project name for the
shell-side D1 checks (orphan reclaim, rows_read). Exit code 1 on any failure."""
import os, sys, time
import requests
os.environ.setdefault("SCRAPE_HUB_URL", "https://eci-hub.aditya55496.workers.dev")
os.environ.setdefault("SCRAPE_HUB_TOKEN", open("/workspaces/eci-hub/.hubtoken").read().strip())
from scrape_hub_client import register_project, seed_queue, HubClient, HubRejected

URL, TOK = os.environ["SCRAPE_HUB_URL"], os.environ["SCRAPE_HUB_TOKEN"]
P = sys.argv[1] if len(sys.argv) > 1 else f"v4t{int(time.time()) % 100000}"
fails = []

def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)
    if not ok: fails.append(name)

def raw(method, path, body=None):
    return requests.request(method, URL + path, json=body, headers={"Authorization": f"Bearer {TOK}"}, timeout=30)

register_project(P, title="v4 test")
seed_queue(P, [{"key": f"k{i:04d}", "payload": {"n": i}, "partition_id": i} for i in range(2000)])
print("PROJECT", P, flush=True)

a = HubClient(P)
# bug 8: non-numeric limit used to become NaN -> SQL error
r = a.call("POST", f"/api/v1/runs/{a.run_id}/claim", {"project": P, "limit": "abc"})
check("claim limit 'abc' -> 1 item", len(r["items"]) == 1, r["items"][0]["key"] if r["items"] else "none")
# bug 2: per-claim counts dropped when items are returned
got = a.claim(3, steal=True)
check("claim returns 3, no whole-queue count", len(got) == 3 and a.queue == {}, str(a.queue))
# bug 6/14: complete on an item we don't hold is final (422) and fast, not ~60 s of retries
t0 = time.time()
try:
    a.complete(["k1999"], "done"); check("complete on unclaimed item refused", False, "accepted")
except HubRejected as e:
    check("complete on unclaimed item -> 422 fast", e.status == 422 and time.time() - t0 < 5, f"{e.status}, {time.time()-t0:.1f}s")
# his tasks give items back with status "pending" (attempt not counted)
gb = a.claim(1)
a.complete([gb[0]["key"]], "pending", error="model set missing")
back = raw("GET", f"/api/v1/projects/{P}/queue?status=pending&after={gb[0]['key'][:-1]}&limit=3").json()["items"]
mine = [i for i in back if i["key"] == gb[0]["key"]]
check("complete 'pending' gives item back, attempt not counted", bool(mine) and mine[0]["attempts"] == 0, str(mine[:1]))
# bug 5: known-records over D1's 100-parameter limit
for i in range(150):
    a.record(f"r{i}", {"i": i})
a.flush()
k = a.known([f"r{i}" for i in range(150)] + [f"nope{i}" for i in range(10)])
check("known() with 160 ids -> 150 known", len(k) == 150, str(len(k)))
# bug 13: patch-records with the SDK's own [id, value] pairs
pr = a.call("POST", f"/api/v1/runs/{a.run_id}/patch-records", {"target": P, "field": "sections", "patches": [{"record_id": "r1", "value": {"s": 1}}, {"record_id": "missing-id", "value": {"s": 2}}]})
check("patch-records patches 1, reports 1 missing", pr.get("patched") == 1 and pr.get("missing") == 1, str(pr))
a.patch_records(P, [("r2", {"s": 3})])          # SDK path must not raise
check("SDK patch_records() accepted", True)
# bug 7: finish releases the run's claims immediately
held = raw("GET", f"/api/v1/projects/{P}/queue?status=claimed&limit=100").json()["items"]
a.close()
after = raw("GET", f"/api/v1/projects/{P}/queue?status=claimed&limit=100").json()["items"]
check("close() releases claims", len(held) == 4 and len(after) == 0, f"held {len(held)} -> {len(after)}")
# bug 8b: queue GET with a bad limit
check("queue GET limit=abc works", raw("GET", f"/api/v1/projects/{P}/queue?limit=abc").status_code == 200)
# bug 12 side: wrong token still rejected
check("bad token -> 403", requests.post(URL + "/api/v1/runs", json={"project": P}, headers={"Authorization": "Bearer x"}).status_code == 403)
# replace_queue validates and counts real changes
rq = raw("POST", f"/api/v1/projects/{P}/queue/replace", {"remove": ["k0000", "no-such"], "add": [{"key": "k0001"}, {"key": "new1"}]}).json()
check("queue/replace counts real changes", rq == {"removed": 1, "added": 1}, str(rq))
check("queue/replace rejects bad key", raw("POST", f"/api/v1/projects/{P}/queue/replace", {"add": [{"key": ""}]}).status_code == 422)
# partition slicing still disjoint across 2 jobs
j0, j1 = HubClient(P, job_index=0, total_jobs=2), HubClient(P, job_index=1, total_jobs=2)
g0, g1 = j0.claim(5), j1.claim(5)
p0 = {int(i["key"][1:]) % 2 for i in g0 if i["key"].startswith("k")}
p1 = {int(i["key"][1:]) % 2 for i in g1 if i["key"].startswith("k")}
check("job slices disjoint (even/odd)", p0 == {0} and p1 == {1} and not ({i['key'] for i in g0} & {i['key'] for i in g1}), f"{p0} {p1}")
j0.close(); j1.close()
print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
