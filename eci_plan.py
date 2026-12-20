#!/usr/bin/env python3
"""Planner (the brain): registers a state's hub projects and seeds each stage from what the hub and
bucket really hold. Re-running is safe (seeding keeps existing keys); a stage only gets work whose
inputs are complete, so calling every stage every tick carries each AC through the whole pipeline.

  eci_plan.py setup    S28                       register eci-s28-{fetch,fetch-in,text,ocr,parquet,analysis,archive}
  eci_plan.py fetch    S28 [--rolls 2025-DR,2025-FIR] [--acs 1-5] [--window 5]
                                                 public + archive doors -> eci-s28-fetch (any IP); captcha -> eci-s28-fetch-in
                                                 --window N: new ACs only while < N ACs hold PDFs not yet archived
  eci_plan.py text     S28                       2027 text layer -> hints (hint-roll fetch complete)
  eci_plan.py ocr      S28 [--parts 1,2] [--nohint]   SIR pair (with hints) + the older rolls' OCR groups (no hints)
  eci_plan.py parquet  S28                       ACs / groups whose OCR items are all done
  eci_plan.py analysis S28                       ACs whose every OCR'd roll has its parquet (+ a state rollup)
  eci_plan.py archive  S28                       copy to Drive + free the bucket: non-OCR rolls once fetched; an AC's
                                                 other PDFs and its outputs once its analysis is done
  eci_plan.py status   S28
  --include-partial  also plan from test fetches made with ECI_PART_LIMIT

Rolls and doors come from registry.py. OCR: the SIR pair (2026 draft + final) as s1d-labs' plan_hi_ocr items
'<st>/<ac>/<part>', the older rolls as his formocr groups '<st>/<group>/<ac>/<part>' (GE 2024 alone; a year's draft +
final together). Stages run his tasks (ssrtext_task / ocr_any_task / parquet_any_task) with his payload formats;
fetch, analysis and archive run ours (fetch_runner.py, analysis_runner.py, archive_runner.py).
"""
import argparse
import json
import os
import sys

import requests
from scrape_hub_client import HubClient, register_project, seed_queue

import hubloop
import registry as R

URL = os.environ.get("SCRAPE_HUB_URL", "https://eci-hub.aditya55496.workers.dev")
STATUSES = ("pending", "claimed", "failed", "done")
MAX_ATTEMPTS = 6                      # the hub's; a failed item with fewer attempts will be retried


def ints(spec):
    """'1,3,5-7' -> [1, 3, 5, 6, 7]"""
    out = []
    for part in filter(None, (spec or "").split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def queue(project):
    """{status: [items]} for the whole project (paged)."""
    h = {"Authorization": f"Bearer {os.environ['SCRAPE_HUB_TOKEN']}"}
    out = {}
    for st in STATUSES:
        items, after = [], ""
        while True:
            r = requests.get(f"{URL}/api/v1/projects/{project}/queue", params={"status": st, "after": after, "limit": 1000},
                             headers=h, timeout=60)
            r.raise_for_status()
            d = r.json()
            items += d["items"]
            if not d.get("next"):
                break
            after = d["next"]
        out[st] = items
    return out


def done_keys(project):
    return {i["key"] for i in queue(project)["done"]}


def all_keys(project):
    return {i["key"] for its in queue(project).values() for i in its}


_fetch_items = {}


def fetch_items(P):
    """'<roll id>/<ac>' -> (status, attempts, fetch stage) over both fetch projects (cached for this run). A roll can sit
    in either: the door depends on the registry at seeding time (e.g. GE via captcha before the Drive archive door)."""
    if not _fetch_items:
        for st_name in ("fetch", "fetch_ar", "fetch_in"):
            for st, its in queue(P[st_name]).items():
                for i in its:
                    _fetch_items[i["key"]] = (st, i.get("attempts") or 0, st_name)
        _fetch_items.setdefault("", ("loaded", 0, ""))
    return _fetch_items


def requested(P, rid, ac):
    """This roll was asked for this AC and has not given up (done, in flight, or failed with retries left)."""
    st, att, _ = fetch_items(P).get(f"{rid}/{ac}", (None, 0, ""))
    return st in ("pending", "claimed", "done") or (st == "failed" and att < MAX_ATTEMPTS)


def read_json(hub, key):
    try:
        return json.loads(hubloop.get_object(hub, key))
    except FileNotFoundError:
        return None


def exists(hub, key):
    try:
        hubloop.get_object(hub, key, attempts=2)
        return True
    except FileNotFoundError:
        return False


def parts_key(code, P, roll, ac):
    """The parts index of a fetched roll, in the project that actually fetched it (falls back to today's door)."""
    stage = fetch_items(P).get(f"{R.roll_id(code, roll)}/{ac}", (None, 0, ""))[2] or R.fetch_stage(code, roll)
    return f"{P[stage]}/parts/{R.roll_id(code, roll)}/{ac}.json"


def fetched(hub, P, code, roll, ac, partial_ok):
    """parts.json of a finished fetch, or None (not fetched, errors, or a partial test fetch). The queue is asked first:
    only an AC whose fetch item is done is read from the bucket (2026-12-01: reading every AC's index on every pass
    cost ~200 bucket reads per stage -- minutes per tick and most of the free Cloudflare daily budget)."""
    if fetch_items(P).get(f"{R.roll_id(code, roll)}/{ac}", (None, 0, ""))[0] != "done":
        return None
    s = read_json(hub, parts_key(code, P, roll, ac))
    if not s or s.get("errors") or not s.get("stored") or (s.get("partial") and not partial_ok):
        return None
    return s


def roll_name(code, rid):
    """'S28-2025-DR' -> '2025-DR' (registry name of a roll id)."""
    for r in R.all_rolls(code):
        if R.roll_id(code, r) == rid:
            return r
    raise KeyError(rid)


def ocr_rolls_of(code, S, P, ac):
    """{group id or None: [roll ids]} the AC's OCR covers: the SIR pair (None) and each older-roll group with at least
    one roll requested for this AC."""
    out = {None: [R.roll_id(code, r) for r in S["ocr_rolls"]]}
    for gid, rolls in R.ocr_groups(code).items():
        rids = [R.roll_id(code, r) for r in rolls if requested(P, R.roll_id(code, r), ac)]
        if rids:
            out[gid] = R.year_order(rids)
    return out


def seed(project, items, what):
    if not items:
        print(f"{what}: nothing to seed")
        return
    r = seed_queue(project, items)
    print(f"{what}: {len(items)} planned, {r.get('added', 0)} new -> {project}")


def plan_fetch(code, S, P, acs, rolls, window):
    for r in rolls:
        if r not in R.all_rolls(code):
            sys.exit(f"roll {r} not in {code}'s rolls {R.all_rolls(code)}")
    seed_acs = acs
    if window:
        # in flight = an AC holding fetched PDFs that are not all archived yet (every door counts: they all fill the bucket)
        have, live = {}, {}
        for key, (st, att, _) in fetch_items(P).items():
            if "/" in key:
                rid, ac = key.rsplit("/", 1)
                have.setdefault(int(ac), set()).add(rid)
                small = R.SPECS.get(roll_name(code, rid), {}).get("gen") == "SUPPLEMENTGEN"
                # a roll that gave up holds no PDFs; supplements are tiny (~15 MB/AC) and paced by India captchas,
                # so they must not hold a window slot while the big rolls could move (2026-12-01)
                if (st != "failed" or att < MAX_ATTEMPTS) and not small:
                    live.setdefault(int(ac), set()).add(rid)
        archived = done_keys(P["archive"])
        flying = {ac for ac, rids in live.items() if not all(f"pdf/{rid}/{ac}" in archived for rid in rids)}
        want = {R.roll_id(code, r) for r in rolls}
        todo = [ac for ac in acs if not want <= have.get(ac, set())]
        room = max(0, window - len(flying))
        fresh = [ac for ac in todo if ac not in flying][:room]
        # an AC already in flight may get its other rolls, but only the first `window` of them: otherwise every AC in
        # flight would grow to all its rolls at once (2026-12-01: 4 in flight x ~3.1 GB > the free 10 GB)
        seed_acs = sorted(ac for ac in todo if ac in flying)[:window] + fresh
        print(f"fetch window: {len(flying)} ACs in flight (max {window}), {len(fresh)} new: {fresh}")
    for stage in ("fetch", "fetch_ar", "fetch_in"):
        rs = [r for r in rolls if R.fetch_stage(code, r) == stage]
        seed(P[stage], [{"key": f"{R.roll_id(code, r)}/{ac}",
                         "payload": {"state": code, "ac": ac, "roll": R.roll_id(code, r), "spec": R.spec(code, r)}}
                        for r in rs for ac in seed_acs], stage)


def plan_ocr(hub, code, S, P, acs, a):
    if code == "S19" and a.nohint:
        raise ValueError("S19 panH4 requires 2027 hints")
    only = set(ints(a.parts))
    items, held = [], {}
    have = all_keys(P["ocr"])
    text_done = done_keys(P["text"]) if S.get("hint_roll") else set()   # hints exist once the AC's text item is done
    for ac in acs:
        # the SIR pair, with the AC's 2027 hints: s1d-labs plan_hi_ocr items '<st>/<ac>/<part>'
        if not (not a.parts and any(k.startswith(f"{code}/{ac}/") for k in have)):
            sums = {r: fetched(hub, P, code, r, ac, a.include_partial) for r in S["ocr_rolls"]}
            hints = None
            if not all(sums.values()):
                held[ac] = "fetch incomplete: " + ",".join(r for r, s in sums.items() if not s)
            elif S.get("hint_roll") and not a.nohint and (
                    (hints := f"{P['text']}/hints/{R.roll_id(code, S['hint_roll'])}/{ac}.jsonl.gz")
                    and f"{R.roll_id(code, S['hint_roll'])}/{ac}" not in text_done):
                held[ac] = "no hints yet"
            else:
                mset = S["hint_set"] if hints else S["nohint_set"]
                for part in sorted({int(n) for s in sums.values() for n in s["keys"]}):
                    if only and part not in only:
                        continue
                    keys = {R.roll_id(code, r): s["keys"][str(part)] for r, s in sums.items() if str(part) in s["keys"]}
                    extra = [R.roll_id(code, r) for r, s in sums.items() if part in s.get("extra", [])]
                    items.append({"key": f"{code}/{ac}/{part}", "payload": {
                        **({"v": 3, "state_layout": True} if code == "S19" else {"v": 1}),
                        "state": code, "ac": ac, "part": part, "lang": S["lang"], "keys": keys,
                        "hints": hints, "model_set": mset, **({"extra_rolls": extra} if extra else {})}})
        # Older Punjab forms also use panH4. Compute this independently of the SIR pair:
        # the pair may already be queued while these rolls are still arriving.
        form_hints = None
        if code == "S19":
            hint_id = R.roll_id(code, S["hint_roll"])
            if f"{hint_id}/{ac}" not in text_done:
                held[ac] = "no hints yet"
                continue
            form_hints = f"{P['text']}/hints/{hint_id}/{ac}.jsonl.gz"
        # Older rolls use payload v2. A group waits
        # until every roll of it that was asked for this AC is fetched (draft first: its readings are the final's cache)
        for gid, rids in ocr_rolls_of(code, S, P, ac).items():
            # --parts re-plans named parts of a group already seeded (a hole filled later: 2024 GE AC 19 part 19, 2026-12-01)
            if gid is None or (not a.parts and any(k.startswith(f"{code}/{gid}/{ac}/") for k in have)):
                continue
            sums = {rid: fetched(hub, P, code, roll_name(code, rid), ac, a.include_partial) for rid in rids}
            if not all(sums.values()):
                continue
            for part in sorted({int(n) for s in sums.values() for n in s["keys"]}):
                if only and part not in only:
                    continue
                keys = {rid: sums[rid]["keys"][str(part)] for rid in rids if str(part) in sums[rid]["keys"]}
                items.append({"key": f"{code}/{gid}/{ac}/{part}", "payload": {
                    **({"v": 3, "state_layout": True} if code == "S19" else {"v": 2}),
                    "state": code, "ac": ac, "part": part, "lang": S["lang"], "keys": keys,
                    "hints": form_hints, "model_set": S["form_set"], "roll_group": gid}})
    seed(P["ocr"], items, "ocr")
    print(f"ocr held: {len(held)} ACs" + (f" (e.g. AC {next(iter(held))}: {next(iter(held.values()))})" if held else ""))


def plan_parquet(code, S, P, acs):
    q = queue(P["ocr"])
    by, rolls_of = {}, {}                     # (group or None, ac) -> {status: [parts]}; -> roll ids seen in the items
    for st in STATUSES:
        for it in q[st]:
            seg = it["key"].split("/")        # SIR '<st>/<ac>/<part>' | form '<st>/<group>/<ac>/<part>'
            grp, ac, part = (None, seg[1], seg[2]) if len(seg) == 3 else (seg[1], seg[2], seg[3])
            k = (grp, int(ac))
            by.setdefault(k, {}).setdefault(st, []).append(int(part))
            rolls_of.setdefault(k, set()).update((it.get("payload") or {}).get("keys", {}).keys())
    items = []
    for (grp, ac), b in sorted(by.items(), key=lambda x: (x[0][0] or "", x[0][1])):
        if ac not in acs or not b.get("done") or any(b.get(st) for st in ("pending", "claimed", "failed")):
            continue
        if grp is None:
            items.append({"key": f"{code}/{ac}", "payload": {"state": code, "ac": ac, "parts": sorted(b["done"]),
                          "rolls": [R.roll_id(code, r) for r in S["ocr_rolls"]], "ocr_project": P["ocr"]}})
        else:                                 # s1d-labs form-route parquet item (payload v 2): one file per roll id
            items.append({"key": f"{code}/{grp}/{ac}", "payload": {"v": 2, "state": code, "ac": ac, "roll_group": grp,
                          "form_parts": sorted(b["done"]), "rolls": R.year_order(rolls_of[(grp, ac)]),
                          "ocr_project": P["ocr"]}})
    seed(P["parquet"], items, "parquet")


def analysis_key(code, ac, rolls):
    return f"{code}/{ac}/v{len(rolls)}"


def analysis_rolls(code, S, P, ac):
    """Every OCR'd roll of this AC, oldest first (GE 2024 -> 2025 DR -> 2025 FIR -> 2026 DR -> 2026 FIR)."""
    return R.year_order([rid for rids in ocr_rolls_of(code, S, P, ac).values() for rid in rids])


def plan_analysis(code, S, P, acs):
    ready = done_keys(P["parquet"])
    items = []
    for ac in acs:
        groups = ocr_rolls_of(code, S, P, ac)
        if not all((f"{code}/{ac}" if g is None else f"{code}/{g}/{ac}") in ready for g in groups):
            continue                          # wait until every OCR'd roll has its parquet: analyse them all together
        rolls = analysis_rolls(code, S, P, ac)
        # the key carries how many rolls were analysed: when an AC gets more rolls later (its 2025 rolls after a
        # first pass with GE + 2026), it is analysed again with all of them, and archived again
        items.append({"key": analysis_key(code, ac, rolls), "payload": {"state": code, "ac": ac,
                                                                         "parquet_project": P["parquet"], "rolls": rolls}})
    versions = {k for k in done_keys(P["analysis"]) if "/_state/" not in k}
    analysed = sorted({int(k.split("/")[1]) for k in versions})
    if analysed:                              # rebuilt whenever an AC is analysed (again, with more rolls) or a new one is
        items.append({"key": f"{code}/_state/{len(versions)}", "payload": {"state": code, "acs": analysed}})
    seed(P["analysis"], items, "analysis")


def plan_archive(hub, code, S, P, acs, a):
    analysed = done_keys(P["analysis"])
    ocr_done = done_keys(P["ocr"])
    have = all_keys(P["archive"])
    text_done = done_keys(P["text"])
    group_of = {r: gid for gid, rs in R.ocr_groups(code).items() for r in rs}
    ocr_st = {}                                       # (group or None, ac) -> statuses of its OCR items
    for st, its in queue(P["ocr"]).items():
        for i in its:
            seg = i["key"].split("/")
            g, a_ = (None, seg[1]) if len(seg) == 3 else (seg[1], seg[2])
            ocr_st.setdefault((g, int(a_)), set()).add(st)

    def ocr_all_done(g, ac_):
        return ocr_st.get((g, ac_)) == {"done"}
    ocr_roll_names = set(S["ocr_rolls"]) | {r for rs in R.ocr_groups(code).values() for r in rs} | {S.get("hint_roll")}
    items = []
    for ac in acs:
        # rolls nothing downstream reads (supplements): archive as soon as fetched, which frees the bucket at once
        for r in R.all_rolls(code):
            if (r not in ocr_roll_names and f"pdf/{R.roll_id(code, r)}/{ac}" not in have
                    and fetch_items(P).get(f"{R.roll_id(code, r)}/{ac}", ("",))[0] == "done"
                    and fetched(hub, P, code, r, ac, a.include_partial)):
                items.append(_pdf_item(code, P, r, ac))
        # a roll's PDFs leave the bucket as soon as their own reader is done (OCR / text read the PDFs; parquet and
        # analysis read the OCR output), so an AC holds its ~3 GB for minutes, not until its analysis
        for r in R.all_rolls(code):
            rid = R.roll_id(code, r)
            if r not in ocr_roll_names or f"pdf/{rid}/{ac}" in have or fetch_items(P).get(f"{rid}/{ac}", ("",))[0] != "done":
                continue
            if r == S.get("hint_roll"):
                ready = f"{rid}/{ac}" in text_done
            elif r in S["ocr_rolls"]:
                ready = ocr_all_done(None, ac)
            else:
                ready = ocr_all_done(group_of.get(r), ac)
            if ready and fetched(hub, P, code, r, ac, a.include_partial):
                items.append(_pdf_item(code, P, r, ac))
        # the AC's outputs go to Drive once it is analysed with all its current rolls
        groups = ocr_rolls_of(code, S, P, ac)
        rolls = analysis_rolls(code, S, P, ac)
        out_key = f"out/{analysis_key(code, ac, rolls)}"
        if analysis_key(code, ac, rolls) not in analysed or out_key in have:
            continue
        keys = [f"{P['parquet']}/parquet/{code}/{rid}/ac_{ac}/data.parquet" for rid in rolls]
        keys += [f"{P['analysis']}/analysis/{code}/{ac}/{f}" for f in ("summary.json", "epics.txt.gz")]
        keys += [f"{P['analysis']}/analysis/{code}/{ac}/deleted_{x}_to_{y}.parquet" for x, y in zip(rolls, rolls[1:])]
        if S.get("hint_roll"):
            h = R.roll_id(code, S["hint_roll"])
            keys += [f"{P['text']}/text/{h}/{ac}.jsonl.gz", f"{P['text']}/hints/{h}/{ac}.jsonl.gz",
                     f"{P['text']}/text/{h}/{ac}.summary.json", f"{P['text']}/parquet/{h}/ac_{ac}/data.parquet"]
        for k in sorted(ocr_done):
            seg = k.split("/")
            if len(seg) == 3 and seg[1] == str(ac):
                base = f"{P['ocr']}/ocr/{code}/{ac}/{seg[2]}"
            elif len(seg) == 4 and seg[1] in groups and seg[2] == str(ac):
                base = f"{P['ocr']}/ocr/{code}/{seg[1]}/{ac}/{seg[3]}"
            else:
                continue
            keys += [f"{base}.jsonl.gz", f"{base}.summary.json"]
        items.append({"key": out_key, "payload": {"state": code, "ac": ac, "keys": keys}})
    rollups = sorted(k for k in analysed if "/_state/" in k)
    if rollups:
        n = max(int(k.rsplit("/", 1)[1]) for k in rollups)
        items.append({"key": f"out/{code}/_state/{n}", "payload": {"state": code, "keys": [
            f"{P['analysis']}/analysis/{code}/{f}" for f in ("state_summary.json", "per_ac.csv", "cross_ac_dup_epics.json")]}})
    seed(P["archive"], items, "archive")


def _pdf_item(code, P, roll, ac):
    return {"key": f"pdf/{R.roll_id(code, roll)}/{ac}",
            "payload": {"state": code, "ac": ac, "roll": R.roll_id(code, roll), "parts_key": parts_key(code, P, roll, ac)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["setup", "fetch", "text", "ocr", "parquet", "analysis", "archive", "status"])
    ap.add_argument("state")
    ap.add_argument("--acs")
    ap.add_argument("--rolls")
    ap.add_argument("--parts")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--nohint", action="store_true")
    ap.add_argument("--include-partial", action="store_true")
    a = ap.parse_args()
    code = a.state.upper()
    S, P = R.state(code), R.projects(code)
    acs = ints(a.acs) or S["acs"]
    bad = [x for x in acs if x not in S["acs"]]
    if bad:
        sys.exit(f"ACs not in {code}: {bad}")

    if a.stage == "setup":
        for stage, proj in P.items():
            register_project(proj, title=f"{S['name']} {stage}")
            print("registered", proj)
        return
    if a.stage == "status":
        for stage, proj in P.items():
            q = queue(proj)
            fails = [f"{i['key']}: {i.get('error', '')}"[:120] for i in q["failed"][:3]]
            print(f"{stage:8} {proj:22} " + "  ".join(f"{st} {len(q[st])}" for st in STATUSES)
                  + ("\n   " + "\n   ".join(fails) if fails else ""))
        return
    if a.stage == "fetch":
        default = S.get("run_rolls", S["rolls"]) if a.window else S["rolls"]   # the hands-off run takes every roll
        plan_fetch(code, S, P, acs, a.rolls.split(",") if a.rolls else default, a.window)
        return
    if a.stage == "parquet":
        plan_parquet(code, S, P, acs)
        return
    if a.stage == "analysis":
        plan_analysis(code, S, P, acs)
        return

    hub = HubClient(P["fetch"])          # a run, only for the bucket's read links
    try:
        if a.stage == "text":
            if not S.get("hint_roll"):
                print(f"text: {code} has no 2027 hint roll")
                return
            hr, items, held = S["hint_roll"], [], []
            have = all_keys(P["text"])
            for ac in acs:
                if f"{R.roll_id(code, hr)}/{ac}" in have:
                    continue                         # already planned; skip the bucket read
                s = fetched(hub, P, code, hr, ac, a.include_partial)
                if not s:
                    held.append(ac)
                    continue
                items.append({"key": f"{R.roll_id(code, hr)}/{ac}", "payload": {
                    "state": code, "ac": ac, "lang": S["lang"], "roll": {"id": R.roll_id(code, hr), **R.SPECS[hr]},
                    "src_project": P["fetch"], "keys": list(s["keys"].values()), "extra_parts": s.get("extra", [])}})
            seed(P["text"], items, "text")
            if held:
                print(f"text held (hint-roll fetch not complete): {len(held)} ACs")
        elif a.stage == "ocr":
            plan_ocr(hub, code, S, P, acs, a)
        elif a.stage == "archive":
            plan_archive(hub, code, S, P, acs, a)
    finally:
        hub.close()


if __name__ == "__main__":
    main()
