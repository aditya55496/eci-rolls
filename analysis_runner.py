#!/usr/bin/env python3
"""Analysis stage: the irregularity layer over the parquet database (s1d-labs ships none; this is ours).

Item "<state>/<ac>"  payload {"state", "ac", "rolls": [draft id, final id], "parquet_project"}
  reads parquet/<state>/<roll>/ac_<ac>/data.parquet for each OCR roll and writes
    analysis/<state>/<ac>/summary.json    aggregates only (counts, rates, distributions)
    analysis/<state>/<ac>/deleted.parquet  electors in the draft but not the final: epic, part, serial_no, age, gender
                                           (no names, relations or houses; the bucket and Drive are private)
    analysis/<state>/<ac>/epics.txt.gz     the final roll's EPICs, for the cross-AC duplicate check
Item "<state>/_state/<n>"  payload {"state", "acs": [...]}  -- rebuilt whenever more ACs are analysed (n = how many)
    analysis/<state>/state_summary.json + analysis/<state>/per_ac.csv

Checks per roll (uk/detect.py, validated on real AC 1, 2026-11-26): dup EPIC within the AC, impossible ages (<18, >120),
centenarians, females per 1000 males, address congestion (house_no shared by > 25 electors; [Plausible], house_no is noisy).
Draft vs final: deletions and additions by EPIC (rows without an EPIC fall back to part+serial), deletion rate, the age and
gender mix of the deleted against the whole draft (a disproportionate deletion of one group is the signal), and the parts
where deletions concentrate. OCR quality: share of flagged rows, so a reader can weigh every number.
"""
import collections
import csv
import gzip
import io
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

import hubloop

PROJECT = os.environ.get("SCRAPE_POOL_PROJECT", "eci-s28-analysis")
PLACEHOLDER_HOUSE = {"", "0", "00", "000", "-", ".", "nan", "none", "null", "na"}
CONGESTION = 25
AGE_BANDS = ((18, 25), (26, 40), (41, 60), (61, 80), (81, 200))
COLS = ["part", "serial_no", "epic", "age", "gender", "house_no", "flags", "not_voter_box", "deleted_in_final"]


def gender_of(g):
    g = str(g or "").strip()
    if "पुरुष" in g or g.upper() in ("M", "MALE"):
        return "M"
    if "महिला" in g or g.upper() in ("F", "FEMALE"):
        return "F"
    if "तृतीय" in g or g.upper() in ("T", "TG", "THIRD"):
        return "T"
    return "?"


def age_of(a):
    try:
        v = int(str(a).strip())
        return v if 0 <= v <= 150 else None
    except (TypeError, ValueError):
        return None


def band(a):
    if a is None:
        return "unknown"
    for lo, hi in AGE_BANDS:
        if lo <= a <= hi:
            return f"{lo}-{hi}" if hi < 200 else f"{lo}+"
    return "under-18"


def load(hub, project, state, roll, ac):
    key = f"{project}/parquet/{state}/{roll}/ac_{ac}/data.parquet"
    t = pq.read_table(io.BytesIO(hubloop.get_object(hub, key)))
    cols = [c for c in COLS if c in t.column_names]
    rows = t.select(cols).to_pylist()
    return [r for r in rows if not r.get("not_voter_box")]


def ident(r):
    e = str(r.get("epic") or "").strip().upper()
    return e if e else f"part{r.get('part')}#{r.get('serial_no')}"


def radars(rows):
    epics = collections.Counter(str(r.get("epic") or "").strip().upper() for r in rows)
    epics.pop("", None)
    ages = [age_of(r.get("age")) for r in rows]
    gen = collections.Counter(gender_of(r.get("gender")) for r in rows)
    houses = collections.Counter(str(r.get("house_no") or "").strip() for r in rows)
    houses = {h: n for h, n in houses.items() if h.lower() not in PLACEHOLDER_HOUSE}
    flagged = sum(1 for r in rows if r.get("flags"))
    return {
        "records": len(rows),
        "with_epic": sum(epics.values()),
        "dup_epic_within_ac": sum(1 for n in epics.values() if n > 1),
        "age_impossible": sum(1 for a in ages if a is not None and (a < 18 or a > 120)),
        "age_unreadable": sum(1 for a in ages if a is None),
        "age_centenarian": sum(1 for a in ages if a is not None and a >= 100),
        "gender": dict(gen),
        "females_per_1000_males": round(1000 * gen["F"] / max(1, gen["M"])),
        "congestion_houses_gt_25": sum(1 for n in houses.values() if n > CONGESTION),     # [Plausible]
        "congestion_max": max(houses.values(), default=0),                               # [Plausible]
        "ocr_flagged_share": round(flagged / max(1, len(rows)), 4),
    }


def mix(rows):
    g = collections.Counter(gender_of(r.get("gender")) for r in rows)
    b = collections.Counter(band(age_of(r.get("age"))) for r in rows)
    n = max(1, len(rows))
    return {"n": len(rows), "female_share": round(g["F"] / n, 4),
            "age_bands": {k: round(v / n, 4) for k, v in sorted(b.items())}}


def compare(draft, final, epic_only=False):
    """Who is in `draft` but not `final` (deleted) and the reverse (added). Across years (GE 2024 -> SIR 2026) part and
    serial numbers change, so only EPICs can match: rows without one are left out and counted (no_epic_*)."""
    if epic_only:
        draft = [r for r in draft if str(r.get("epic") or "").strip()]
        final = [r for r in final if str(r.get("epic") or "").strip()]
    d = {ident(r): r for r in draft}
    f = {ident(r): r for r in final}
    deleted = [d[k] for k in d.keys() - f.keys()]
    added = [f[k] for k in f.keys() - d.keys()]
    by_part = collections.Counter(r.get("part") for r in deleted)
    draft_by_part = collections.Counter(r.get("part") for r in draft)
    top = sorted(((p, n, round(n / max(1, draft_by_part[p]), 4)) for p, n in by_part.items()), key=lambda x: -x[2])[:10]
    return deleted, {
        "deleted": len(deleted),
        "added": len(added),
        "deletion_rate": round(len(deleted) / max(1, len(draft)), 4),
        "marked_deleted_in_final": sum(1 for r in final if r.get("deleted_in_final")),
        "deleted_mix": mix(deleted),
        "draft_mix": mix(draft),
        "added_mix": mix(added),
        "top_parts_by_deletion_rate": [{"part": p, "deleted": n, "rate": r} for p, n, r in top],
        "matched_without_epic": sum(1 for k in d.keys() & f.keys() if k.startswith("part")),
    }


def do_ac(hub, pl):
    state, ac, rolls, src = pl["state"], int(pl["ac"]), pl["rolls"], pl["parquet_project"]
    data = {roll: load(hub, src, state, roll, ac) for roll in rolls}
    summary = {"state": state, "ac": ac, "rolls": {roll: radars(rows) for roll, rows in data.items()},
               "confidence": {"congestion": "Plausible (house_no noisy; validate before quoting)",
                              "deletions": "Confirmed against the OCR'd rolls; weigh by ocr_flagged_share"}}
    files, summary["changes"] = [], {}
    for x, y in zip(rolls, rolls[1:]):          # consecutive rolls, oldest first (e.g. GE 2024 -> 2026 draft -> final)
        cross_year = x.split("-")[1] != y.split("-")[1]
        deleted, cmp_ = compare(data[x], data[y], epic_only=cross_year)
        cmp_["matched_on"] = "epic" if cross_year else "epic, else part+serial"
        if cross_year:
            cmp_["no_epic_old"] = sum(1 for r in data[x] if not str(r.get("epic") or "").strip())
            cmp_["no_epic_new"] = sum(1 for r in data[y] if not str(r.get("epic") or "").strip())
        summary["changes"][f"{x}->{y}"] = cmp_
        t = pa.table({"epic": [str(r.get("epic") or "") for r in deleted], "part": [r.get("part") for r in deleted],
                      "serial_no": [str(r.get("serial_no") or "") for r in deleted],
                      "age": [age_of(r.get("age")) for r in deleted], "gender": [gender_of(r.get("gender")) for r in deleted]})
        buf = io.BytesIO()
        pq.write_table(t, buf, compression="zstd")
        files.append((f"analysis/{state}/{ac}/deleted_{x}_to_{y}.parquet", buf.getvalue(), "application/vnd.apache.parquet"))
    if len(rolls) >= 2:
        summary["draft_vs_final"] = summary["changes"][f"{rolls[-2]}->{rolls[-1]}"]
    final_epics = sorted({str(r.get("epic") or "").strip().upper() for r in data[rolls[-1]]} - {""})
    files.append((f"analysis/{state}/{ac}/epics.txt.gz", gzip.compress("\n".join(final_epics).encode()), "application/gzip"))
    files.append((f"analysis/{state}/{ac}/summary.json", json.dumps(summary, ensure_ascii=False, indent=1).encode(),
                  "application/json"))
    hub.upload_many(files)
    hub.record(f"{state}/{ac}", {"state": state, "ac": ac, "records": {r: v["records"] for r, v in summary["rolls"].items()},
                                 "deletion_rate": summary.get("draft_vs_final", {}).get("deletion_rate")})
    return sum(v["records"] for v in summary["rolls"].values())


def do_state(hub, pl):
    state, acs = pl["state"], sorted(int(a) for a in pl["acs"])
    per, owners = {}, collections.defaultdict(set)
    for ac in acs:
        per[ac] = json.loads(hubloop.get_object(hub, f"{PROJECT}/analysis/{state}/{ac}/summary.json"))
        for e in gzip.decompress(hubloop.get_object(hub, f"{PROJECT}/analysis/{state}/{ac}/epics.txt.gz")).decode().split("\n"):
            if e:
                owners[e].add(ac)
    cross = {e: sorted(a) for e, a in owners.items() if len(a) > 1}
    rows = []
    for ac, s in per.items():
        last = list(s["rolls"].values())[-1]
        dv = s.get("draft_vs_final", {})
        rows.append({"ac": ac, "records_final": last["records"], "females_per_1000_males": last["females_per_1000_males"],
                     "age_impossible": last["age_impossible"], "age_centenarian": last["age_centenarian"],
                     "dup_epic_within_ac": last["dup_epic_within_ac"], "ocr_flagged_share": last["ocr_flagged_share"],
                     "deleted": dv.get("deleted"), "added": dv.get("added"), "deletion_rate": dv.get("deletion_rate"),
                     "deleted_female_share": dv.get("deleted_mix", {}).get("female_share"),
                     "draft_female_share": dv.get("draft_mix", {}).get("female_share")})
        first = next(iter(s.get("changes", {}).items()), None)   # the oldest step, e.g. GE 2024 -> SIR draft
        if first and len(s.get("changes", {})) > 1:
            rows[-1].update({"first_step": first[0], "first_step_deleted": first[1]["deleted"],
                             "first_step_deletion_rate": first[1]["deletion_rate"],
                             "first_step_deleted_female_share": first[1]["deleted_mix"]["female_share"]})
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
    w.writeheader()
    w.writerows(rows)
    summary = {"state": state, "acs": acs, "dup_epic_cross_ac": len(cross),
               "records_final": sum(r["records_final"] for r in rows),
               "deleted": sum(r["deleted"] or 0 for r in rows), "added": sum(r["added"] or 0 for r in rows)}
    hub.upload_many([(f"analysis/{state}/state_summary.json", json.dumps(summary, ensure_ascii=False, indent=1).encode(),
                      "application/json"),
                     (f"analysis/{state}/per_ac.csv", out.getvalue().encode(), "text/csv"),
                     # the EPICs themselves stay out of the summaries; this private file lets a reviewer check each one
                     (f"analysis/{state}/cross_ac_dup_epics.json", json.dumps(cross).encode(), "application/json")])
    return len(acs)


def do_item(hub, item):
    pl = item["payload"]
    return do_state(hub, pl) if "/_state/" in item["key"] else do_ac(hub, pl)


if __name__ == "__main__":
    sys.exit(hubloop.run(PROJECT, do_item, "records"))
