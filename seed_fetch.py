import sys
from scrape_hub_client import register_project, seed_queue
# args: rollkey year ref gen rev ac
rollkey, year, ref, gen, rev, ac = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
register_project("s28-fetch", title="S28 fetch")
item = {"key": f"{rollkey}-{ac}",
        "payload": {"state": "S28", "ac": ac, "rollkey": rollkey,
                    "roll": {"year": year, "ref": ref, "gen": gen, "rev": rev, "lang": "HIN"}},
        "partition_id": ac}
print(seed_queue("s28-fetch", [item]))
