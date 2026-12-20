#!/usr/bin/env python3
"""Completeness audit: for every AC x roll of a state, are all PDFs there, all OCR'd, all analysed and archived?

  python3 completeness.py S28            prints a per-roll table and every gap; writes nothing
Sources (independent of each other): the hub queues (status of each fetch / ocr / parquet / analysis / archive item),
each fetch's parts index (listed = the portal's part list or the Drive folder, stored, missing with reason, extra),
and the hub records. A part is 'missing' only with a reason (404 on the portal, absent from the Drive archive, or no
file id 3 times); anything else that is not stored is a GAP and is printed.
"""
import collections
import json
import sys

import eci_plan as EP
import hubloop
import registry as R
from scrape_hub_client import HubClient

STATUSES = ("pending", "claimed", "failed", "done")


def audit_s19(entries, read_index, present, acs=None, proven_absent=frozenset()):
    """Audit stored inputs, independently of queue depth. Proofs are independently
    reviewed (roll/ac, part) pairs. Never derive them from a fetcher's missing list.
    """
    state = R.state("S19")
    scope = state["acs"] if acs is None else list(acs)
    if not scope or len(set(scope)) != len(scope) or not set(scope) <= set(state["acs"]):
        raise ValueError("invalid AC scope")
    ids = [R.roll_id("S19", r) for r in state["run_rolls"]]
    if set(state["acs"]) != set(range(1, 118)) or len(ids) != 7 or len(set(ids)) != 7:
        raise ValueError("expected 117 ACs and seven unique Punjab rolls")
    seen = collections.defaultdict(list)
    for stage, key, status in entries:
        seen[key].append((stage, status))
    projects = R.projects("S19")
    gaps = {}
    verified_files = 0
    for ac in scope:
        for rid in ids:
            key = f"{rid}/{ac}"
            if len(seen[key]) != 1:
                gaps[key] = "duplicate" if seen[key] else "unseeded"
                continue
            stage, status = seen[key][0]
            if status != "done":
                gaps[key] = status
                continue
            m = read_index(stage, key)
            if not m or (m.get("state"), m.get("roll"), m.get("ac")) != ("S19", rid, ac):
                gaps[key] = "missing or mismatched index"
                continue
            try:
                listed, stored, missing, extra = (set(m[k]) for k in ("listed","stored","missing","extra"))
                if any(len(set(m[k])) != len(m[k]) or any(type(n) is not int or n < 1 for n in m[k])
                       for k in ("listed","stored","missing","extra")):
                    raise ValueError
                keys = m["keys"]
                prefix = f"{projects[stage]}/pdf/{key}/"
                if (not listed or not stored or stored & missing or listed & extra
                        or stored != (listed - missing) | extra or not missing <= listed
                        or set(keys) != {str(n) for n in stored}
                        or len(set(keys.values())) != len(stored)
                        or any(not k.startswith(prefix) or not k.endswith(".pdf")
                               or "/" in k[len(prefix):] for k in keys.values())):
                    raise ValueError
            except (AttributeError, TypeError, ValueError, KeyError):
                gaps[key] = "invalid inventory"
                continue
            objects = set(keys.values())
            found = present(objects)
            verified_files += len(objects & found)
            if found != objects:
                gaps[key] = "missing or invalid PDF"
            elif m.get("partial") is not False or m.get("errors") != {}:
                gaps[key] = "partial or errors"
            elif any((key, n) not in proven_absent for n in missing):
                gaps[key] = "unverified absence"
    expected = len(ids) * len(scope)
    return dict(expected=expected, verified=expected-len(gaps), unresolved=len(gaps),
                pdfs_checked_ok=verified_files, reasons=dict(collections.Counter(gaps.values())))


def reconcile_s19(acs=None):
    """Run before archival. Read signed R2 objects without persisting PDFs or URLs."""
    import concurrent.futures as futures
    import requests

    projects = R.projects("S19")
    entries = [(stage, item["key"], status) for stage in ("fetch", "fetch_ar", "fetch_in")
               for status, items in EP.queue(projects[stage]).items() for item in items]
    hub = HubClient(projects["fetch"], note="S19 read-only reconciliation")
    def read(stage, key):
        return EP.read_json(hub, f"{projects[stage]}/parts/{key}.json")

    def check(pair):
        key, url = pair
        try:
            with requests.get(url, timeout=(8, 45), stream=True) as r:
                if r.status_code != 200:
                    return None
                first, tail = b"", b""
                for block in r.iter_content(65536):
                    if not first:
                        first = block[:5]
                    tail = (tail + block)[-1024:]
                return key if first == b"%PDF-" and b"%%EOF" in tail else None
        except requests.RequestException:
            return None

    def present(keys):
        keys = sorted(keys)
        project = keys[0].split("/", 1)[0]
        ok = set()
        for i in range(0, len(keys), 100):
            batch = keys[i:i+100]
            urls = hub.read_urls(project, batch)
            ok.update(k for k in pool.map(check, [(k, urls[k]) for k in batch]) if k)
        return ok

    try:
        with futures.ThreadPoolExecutor(6) as pool:
            report = audit_s19(entries, read, present, acs)
        print(json.dumps(report, sort_keys=True), flush=True)
        return 1 if report["unresolved"] else 0
    finally:
        hub.close(state="finished", note="inventory checked")


def main(code):
    S, P = R.state(code), R.projects(code)
    q = {st: EP.queue(P[st]) for st in P}
    status = {st: {i["key"]: (s, i.get("attempts") or 0, (i.get("error") or "")[:120]) for s, its in q[st].items() for i in its}
              for st in P}
    hub = HubClient(P["fetch"], note="completeness")
    rows, gaps = [], []
    ocr_parts = collections.defaultdict(set)          # (group or None, ac) -> parts done
    ocr_seeded = collections.defaultdict(set)         # (group or None, ac) -> parts with an OCR item in any status
    for key, (s, _, _) in status["ocr"].items():
        seg = key.split("/")
        g, ac, part = (None, seg[1], seg[2]) if len(seg) == 3 else (seg[1], seg[2], seg[3])
        ocr_seeded[(g, int(ac))].add(int(part))
        if s == "done":
            ocr_parts[(g, int(ac))].add(int(part))
    group_of = {r: gid for gid, rs in R.ocr_groups(code).items() for r in rs}
    try:
        for roll in S.get("run_rolls", R.all_rolls(code)):
            rid = R.roll_id(code, roll)
            stage = R.fetch_stage(code, roll)
            tot = collections.Counter()
            for ac in S["acs"]:
                fk = f"{rid}/{ac}"
                st_, att, err = next((status[s][fk] for s in ("fetch", "fetch_ar", "fetch_in") if fk in status[s]),
                                     (None, 0, ""))
                if st_ is None:
                    tot["not_seeded"] += 1
                    continue
                tot[st_] += 1
                if st_ == "failed":
                    gaps.append(f"{rid} AC {ac}: fetch FAILED (attempt {att}): {err}")
                if st_ != "done":
                    continue
                stg = next(s for s in ("fetch", "fetch_ar", "fetch_in") if fk in status[s])
                try:
                    pj = json.loads(hubloop.get_object(hub, f"{P[stg]}/parts/{rid}/{ac}.json", attempts=2))
                except FileNotFoundError:
                    gaps.append(f"{rid} AC {ac}: fetch done but parts index MISSING")
                    continue
                listed, stored = set(pj.get("listed", [])), set(pj.get("stored", []))
                missing, extra = set(pj.get("missing", [])), set(pj.get("extra", []))
                unexplained = listed - stored - missing
                tot["pdfs"] += len(stored)
                tot["missing_explained"] += len(missing)
                if pj.get("errors"):
                    gaps.append(f"{rid} AC {ac}: fetch errors {dict(list(pj['errors'].items())[:3])}")
                if unexplained:
                    gaps.append(f"{rid} AC {ac}: {len(unexplained)} listed parts neither stored nor explained: {sorted(unexplained)[:10]}")
                if missing:
                    # parts after the roll's last stored part are booths created later (checked 2026-12-01: AC 5's 2025
                    # rolls all end at 203, its part list at 220); a hole BELOW the last stored part is a real gap
                    top = max(map(int, stored)) if stored else 0
                    holes = sorted(p for p in map(int, missing) if p < top)
                    tot["later_booths"] += len(missing) - len(holes)
                    if holes:
                        gaps.append(f"{rid} AC {ac}: {len(holes)} parts missing inside the roll ({pj.get('source')}): {holes[:10]}")
                # OCR coverage of the rolls that are OCR'd
                g = None if roll in S["ocr_rolls"] else group_of.get(roll, "-")
                if g != "-" and roll != S.get("hint_roll"):
                    done, seeded = ocr_parts.get((g, ac), set()), ocr_seeded.get((g, ac), set())
                    tot["ocr_parts"] += len(stored & done)
                    # a gap is a stored part the planner never queued once the AC's OCR has started; queued = in progress
                    unqueued = {int(p) for p in stored} - seeded
                    if seeded and unqueued:
                        gaps.append(f"{rid} AC {ac}: {len(unqueued)} stored parts never queued for OCR: {sorted(unqueued)[:10]}")
            rows.append((rid, stage, tot))
    finally:
        hub.close()
    print(f"{'roll':22} {'door':9} {'done':>5} {'pend':>5} {'fail':>5} {'unseeded':>8} {'PDFs':>7} {'later booths':>12} {'OCR parts':>9}")
    for rid, stage, t in rows:
        print(f"{rid:22} {stage:9} {t['done']:5} {t['pending'] + t['claimed']:5} {t['failed']:5} {t['not_seeded']:8} "
              f"{t['pdfs']:7} {t['later_booths']:12} {t['ocr_parts']:9}")
    for st in ("ocr", "parquet", "analysis", "archive", "text"):
        f = [(k, v[2]) for k, v in status[st].items() if v[0] == "failed"]
        if f:
            gaps.append(f"{st}: {len(f)} FAILED items, e.g. {f[:3]}")
    print(f"\nGAPS ({len(gaps)}):" if gaps else "\nGAPS: none")
    for g_ in gaps[:60]:
        print(" -", g_)


if __name__ == "__main__":
    if sys.argv[1:] == ["S19"]:
        sys.exit(reconcile_s19())
    main(sys.argv[1] if len(sys.argv) > 1 else "S28")
