import os, time
os.environ["SCRAPE_HUB_URL"] = "https://eci-hub.aditya55496.workers.dev"
os.environ["SCRAPE_HUB_TOKEN"] = open("/workspaces/eci-hub/.hubtoken").read().strip()
from scrape_hub_client import register_project, seed_queue, replace_queue, HubClient

P = f"v3test{int(time.time()) % 100000}"
register_project(P, title="v3")
print("1 seed:", seed_queue(P, [{"key": f"k{i}", "payload": {"n": i}, "partition_id": i} for i in range(4)]))

hub = HubClient(P)
got = hub.claim(3, steal=True)
print("2 claim:", [i["key"] for i in got], "| queue:", getattr(hub, "queue", None))
assert len(got) == 3

hub.record("rec-1", {"a": 1}); hub.flush()
print("3 known-records:", hub.known(["rec-1", "nope"]))          # new endpoint
hub.patch_records(P, [{"id": "rec-1", "b": 2}])                  # new endpoint
print("4 patch-records: ok")

hub.complete([i["key"] for i in got], "done")
got2 = hub.claim(5, steal=True)
print("5 claim rest:", [i["key"] for i in got2])
hub.complete([i["key"] for i in got2], "done")
hub.close()

print("6 replace_queue:", replace_queue(P, remove=[], add=[{"key": "x1", "payload": {}}]))  # new endpoint
print("\nV3 OK — new endpoints + leasing all work")
