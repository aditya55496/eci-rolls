#!/usr/bin/env python3
"""Deadline summary over /tmp/story/out (aggregates only): steps, the pre-SIR gap per AC, removals by gender and age,
ECI's deletion stamps, and reconciliation with ECI's per-AC figures (AG2's table, independently re-extracted by CC2)."""
import csv
import glob
import os

OUT = "/tmp/story/out"
ROLLS = ["S28-2024-GEN-FIR", "S28-2025-DR", "S28-2025-FIR", "S28-2026-DR", "S28-2026-FIR", "S28-2027-DR"]
STEPS = list(zip(ROLLS, ROLLS[1:]))
rd = lambda p: list(csv.DictReader(open(p)))
I = lambda x: int(float(x))
pct = lambda a, b: f"{100 * a / b:.2f}%" if b else "n/a"

print("## Steps (electors exclude S/E/R/M/Q stamps)")
for a, b in STEPS:
    s = rd(f"{OUT}/step_{a}__{b}_state.csv")[0]
    print(f"{a} -> {b}: base {I(s['base']):,} removed {I(s['removed']):,} ({pct(I(s['removed']), I(s['base']))}) "
          f"transferred {I(s['transferred']):,} added {I(s['added']):,}")

eci = {I(r["ac"]): r for r in rd("/tmp/story/eci_s28_per_ac_official.csv")}
tot = {}
for r in rd(f"{OUT}/roll_totals.csv"):
    k = (r["roll"], I(r["ac"]))
    t = tot.setdefault(k, {"M": 0, "F": 0, "T": 0, "?": 0, "all": 0})
    t[r["g"]] = t.get(r["g"], 0) + I(r["electors"])
    t["all"] += I(r["electors"])

print("\n## Reconciliation with ECI")
for roll, col, label in (("S28-2026-DR", "sir_draft_2026_07_14", "2026 SIR draft"),
                         ("S28-2026-FIR", "final_2026_total", "2026 SIR final")):
    ours = sum(tot[(roll, ac)]["all"] for ac in range(1, 71) if (roll, ac) in tot)
    theirs = sum(I(eci[ac][col]) for ac in eci)
    diffs = sorted(((tot.get((roll, ac), {"all": 0})["all"] - I(eci[ac][col]), ac) for ac in eci), key=lambda x: -abs(x[0]))
    print(f"{label}: ours {ours:,} vs ECI {theirs:,} (diff {ours - theirs:+,}); ACs off by >0.5%: "
          f"{sum(1 for d, ac in diffs if abs(d) > 0.005 * I(eci[ac][col]))}; largest {diffs[:3]}")
    for g, gc in (("M", "draft_m" if "DR" in roll else "final_2026_m"), ("F", "draft_f" if "DR" in roll else "final_2026_f")):
        o = sum(tot[(roll, ac)][g] for ac in range(1, 71) if (roll, ac) in tot)
        e = sum(I(eci[ac][gc]) for ac in eci)
        print(f"   {g}: ours {o:,} vs ECI {e:,} (diff {o - e:+,})")
for roll, val, label in (("S28-2027-DR", 7278035, "2027 SSR draft (ECI 7,278,035)"),
                         ("S28-2025-FIR", 8429459, "2025 final (CEO 8,429,459, secondary source)")):
    ours = sum(v["all"] for (r, _), v in tot.items() if r == roll)
    print(f"{label}: ours {ours:,} (diff {ours - val:+,})")
ok = sum(1 for ac in eci if I(eci[ac]["draft_m"]) + I(eci[ac]["draft_f"]) + I(eci[ac]["draft_tg"]) + I(eci[ac]["claims_total"])
         - I(eci[ac]["obj_total"]) == I(eci[ac]["final_2026_total"]))
print(f"ECI identity draft + claims - objections = final holds in {ok}/70 ACs (CC2 re-check of AG2's table)")

print("\n## The pre-SIR gap per AC (step 2025 final -> 2026 SIR draft)")
a, b = "S28-2025-FIR", "S28-2026-DR"
st = {I(r["ac"]): r for r in rd(f"{OUT}/step_{a}__{b}_ac.csv")}
rows = []
for ac in range(1, 71):
    r = st[ac]; e = eci[ac]
    out_of_ac = I(r["removed"]) + I(r["transferred"])
    net_pre = tot[(a, ac)]["all"] - I(e["sir_start_implied"])
    rows.append((ac, e["ac_name"], tot[(a, ac)]["all"], I(e["sir_start_implied"]), net_pre, out_of_ac, I(e["sir_asdd_deleted"]),
                 out_of_ac - I(e["sir_asdd_deleted"])))
T = lambda i: sum(x[i] for x in rows)
print(f"state: our 2025-final electors {T(2):,}; ECI SIR start {T(3):,}; net drop before the SIR {T(4):,}; "
      f"our removed+transferred out of the AC {T(5):,}; ECI ASDD {T(6):,}; out-of-AC minus ASDD {T(7):,}")
with open(f"{OUT}/pre_sir_gap_ac.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ac", "ac_name", "electors_2025_final", "eci_sir_start", "net_drop_before_sir", "out_of_ac_2025f_to_26dr",
                "eci_asdd", "out_of_ac_minus_asdd"])
    w.writerows(rows)
for lbl, key in (("largest net drop before the SIR (share of 2025 electors)", lambda x: -x[4] / x[2]),):
    print(lbl + ":")
    for x in sorted(rows, key=key)[:10]:
        print(f"   AC {x[0]} {x[1]}: {x[4]:,} of {x[2]:,} ({pct(x[4], x[2])}); ASDD {x[6]:,} ({pct(x[6], x[3])} of SIR start)")
print("   state net drop before SIR as share of 2025 electors:", pct(T(4), T(2)))

print("\n## Removals by gender and age band, per step")
for a, b in STEPS:
    g = {r["g"]: r for r in rd(f"{OUT}/step_{a}__{b}_g.csv")}
    F, M = g.get("F"), g.get("M")
    if F and M:
        rf, rm = I(F["removed"]), I(M["removed"])
        print(f"{a}->{b}: women {pct(rf, rf + rm)} of removed (base {pct(I(F['base']), I(F['base']) + I(M['base']))}); "
              f"added women {pct(I(F['added']), I(F['added']) + I(M['added']))}; net removed W {rf - I(F['added']):+,} M {rm - I(M['added']):+,}")
    bands = rd(f"{OUT}/step_{a}__{b}_band.csv")
    print("   removal rate by age:", "; ".join(f"{r['age_band']} {pct(I(r['removed']), I(r['base']))}" for r in bands))

print("\n## ECI deletion stamps printed in each roll (S/E/R/M/Q; 'unclear' = '#', '5', other)")
for roll in ROLLS[:-1]:
    m = rd(f"{OUT}/marks_{roll}.csv")
    if not m:
        print(f"{roll}: none"); continue
    by = {}
    for r in m:
        by[r["code"]] = by.get(r["code"], 0) + I(r["count"])
    gF = sum(I(r["count"]) for r in m if r["code"] != "unclear" and r["g"] == "F")
    gM = sum(I(r["count"]) for r in m if r["code"] != "unclear" and r["g"] == "M")
    old = sum(I(r["count"]) for r in m if r["code"] == "E" and r["age_band"] in ("60-79", "80+"))
    print(f"{roll}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(by.items())) +
          f" | deleted women {pct(gF, gF + gM)} | E aged 60+: {pct(old, by.get('E', 0))}")
