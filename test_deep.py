#!/usr/bin/env python3
"""Tests for deep_analysis.run on synthetic rolls with planted discrepancies. Run: python3 test_deep.py"""
import csv
import gzip
import io
import json
import os
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

import deep_analysis as D

S = "S28"
R1, R2 = "S28-2026-SIR-FIR-1", "S28-2027-DR"


LABEL = {"F": "पिता का नाम", "H": "पति का नाम", "M": "माता का नाम"}


def person(epic, ac, part, g="M", age=40, house="1", name=None, rel=None, rtype=None, flags="", section="1-अ"):
    return {"part": str(part), "epic": epic, "name": name or f"N{epic}", "relation_name": rel or f"R{epic}",
            "relation_label": LABEL.get(rtype, "अन्य"), "age": str(age), "gender": "महिला" if g == "F" else "पुरुष",
            "house_no": house, "not_voter_box": False, "flags": flags, "code": "", "code_ink": False, "section": section}


def base_roll():
    """2 ACs x 10 booths x 60 electors, balanced sexes, house numbers spread."""
    rows = []
    for ac in (1, 2):
        for part in range(1, 11):
            for i in range(60):
                rows.append(person(f"E{ac}{part:02d}{i:03d}", ac, part, "F" if i % 2 else "M", 20 + i, str(i)))
    return rows


def write(tmp, roll, rows):
    for ac in (1, 2):
        sub = [r for r in rows if r["epic"].startswith(f"E{ac}") or r.get("_ac") == ac]
        sub = [{k: v for k, v in r.items() if k != "_ac"} for r in sub]
        p = os.path.join(tmp, S, roll, f"ac_{ac}", "data.parquet")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pq.write_table(pa.Table.from_pylist(sub), p)


def build(tmp):
    r1 = base_roll()
    # sex skew: AC1 booth 2 becomes 54 men + 6 women  -> ~111 women per 1000 men
    for r in r1:
        if r["epic"].startswith("E102"):
            r["gender"] = "महिला" if int(r["epic"][-3:]) < 6 else "पुरुष"
    # centenarian cluster: AC1 booth 3 has 15 electors aged 101
    for r in r1:
        if r["epic"].startswith("E103") and int(r["epic"][-3:]) < 15:
            r["age"] = "101"
    # congested house: AC2 booth 1, 30 electors in house "7"
    for r in r1:
        if r["epic"].startswith("E201") and int(r["epic"][-3:]) < 30:
            r["house_no"] = "7"
    # the same person-like record under two EPICs in two ACs
    r1.append(dict(person("E1019999", 1, 1, "M", 55, "9", "RAMLAL", "SHYAMLAL")))
    r1.append(dict(person("E2019999", 2, 1, "M", 55, "9", "RAMLAL", "SHYAMLAL")))
    # irregularities in AC2 booth 6: a "son" older than his father in the same house, a correct father-son pair,
    # a married woman aged 16; in 2027 the correct father's age jumps by 20 and the son's gender flips
    r1 += [person("E2069001", 2, 6, "M", 30, "P1", "FATHERX", "GRANDX", "F"),
           person("E2069002", 2, 6, "M", 40, "P1", "SONX", "FATHERX", "F"),
           person("E2069003", 2, 6, "M", 65, "P2", "DADY", "GDADY", "F"),
           person("E2069004", 2, 6, "M", 35, "P2", "KIDY", "DADY", "F"),
           person("E2069005", 2, 6, "F", 16, "P3", "WIFEZ", "HUSBZ", "H"),
           # an OCR-uncertain age (flags) that jumps by 30 in 2027: an OCR artefact, must not be flagged
           person("E2079001", 2, 7, "M", 30, "Q1", "OCRX", "OCRDAD", None, "['age']"),
           # same house number "Z9" in two different sections of booth 8: unrelated families, never a parent pair
           person("E2089001", 2, 8, "M", 30, "Z9", "SECDAD", "SECGRAND", "F", section="1-पूर्व"),
           person("E2089002", 2, 8, "M", 40, "Z9", "SECKID", "SECDAD", "F", section="2-पश्चिम")]
    # 10 electors in AC1 booth 7 carry ECI's inked deletion code Q (deleted in this roll) and 3 an unclear '#' mark;
    # the Q ones are gone in 2027 and must count as deleted IN R1, not as removed in the next step
    for r in r1:
        if r["epic"].startswith("E107") and int(r["epic"][-3:]) < 10:
            r["code"], r["code_ink"] = "Q", True
        elif r["epic"].startswith("E107") and int(r["epic"][-3:]) < 15:
            r["code"], r["code_ink"] = "#", True      # 010-012 stay in 2027 (corrections); 013-014 vanish (misread deletions)
    write(tmp, R1, r1)
    # 2027 (text layer): everyone stays, 5 names in AC1 booth 1 read differently, and AC2 booth 2 gets 50 new electors
    lines = []
    for r in r1:
        if r["code"] == "Q" or r["epic"] in ("E107013", "E107014"):
            continue
        ac = 1 if r["epic"].startswith("E1") else 2
        name = r["name"] + ("X" if r["epic"].startswith("E101") and int(r["epic"][-3:]) < 5 else "")
        lines.append({"state": S, "roll": R2, "ac": str(ac), "part": r["part"], "epic": r["epic"], "name": name,
                      "relation_name": r["relation_name"], "relation_label": r["relation_label"],
                      "age": str(int(r["age"]) + (21 if r["epic"] == "E2069003" else 31 if r["epic"] == "E2079001" else 1)),
                      "gender": "महिला" if r["epic"] == "E2069004" else r["gender"], "house_no": r["house_no"]})
    for i in range(50):
        lines.append({"state": S, "roll": R2, "ac": "2", "part": "2", "epic": f"E2NEW{i:03d}", "name": f"NEW{i}",
                      "relation_name": f"RN{i}", "age": "19", "gender": "महिला" if i % 2 else "पुरुष", "house_no": "5"})
    # a booth whose PDF is missing from 2027 (inside its booth-number range): its electors are not "removed"
    lines = [x for x in lines if not (x["ac"] == "2" and x["part"] == "9")]
    for ac in (1, 2):
        blob = gzip.compress("\n".join(json.dumps(x) for x in lines if x["ac"] == str(ac)).encode())
        D.text_to_parquet(blob, os.path.join(tmp, S, R2, f"ac_{ac}", "data.parquet"))


def resurrection_test():
    rolls = ("S28-2025-FIR", "S28-2026-DR", "S28-2027-DR")
    with tempfile.TemporaryDirectory() as tmp:
        for i, roll in enumerate(rolls):
            rows = [person(f"E101{j:03d}", 1, 1, "F" if j % 2 else "M", 30 + j, str(j)) for j in range(60)]
            if i != 1:
                rows.append(person("E1019500", 1, 1, "M", 44 + i, "x"))
            p = os.path.join(tmp, S, roll, "ac_1", "data.parquet")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), p)
        out = {}
        D.run(S, tmp, out)
    rows = [r for r in read(out, "irregularities.csv") if r["check"] == "removed_then_back"]
    return rows == [{"scope": "S28-2025-FIR->S28-2026-DR", "check": "removed_then_back", "ac": "1", "part": "1",
                     "count": "1"}]


def whole_booth_marked_test():
    """A booth whose every elector is stamped deleted in the final roll is a real mass deletion, not a missing PDF."""
    with tempfile.TemporaryDirectory() as tmp:
        for roll in ("S28-2025-DR", "S28-2025-FIR"):
            rows = []
            for part in (1, 2, 3):
                for j in range(60):
                    r = person(f"E10{part}{j:03d}", 1, part, "F" if j % 2 else "M", 30 + j, str(j))
                    if roll == "S28-2025-FIR" and part == 2:
                        r["code"], r["code_ink"] = "S", True
                    rows.append(r)
            p = os.path.join(tmp, S, roll, "ac_1", "data.parquet")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), p)
        out = {}
        D.run(S, tmp, out)
    steps = read(out, "steps.csv")
    return read(out, "excluded_booths.csv") == [] and steps[0]["removed_statewide"] == "60"


def supplement_test():
    """Supplement-4 is a change list, analysed beside the chain: additions should appear in the next roll, deletions should
    be in the previous roll and gone from the next. It must never enter the roll chain."""
    prev, nxt = "S28-2025-FIR", "S28-2026-DR"
    with tempfile.TemporaryDirectory() as tmp:
        base = [person(f"E101{j:03d}", 1, 1, "F" if j % 2 else "M", 30 + j, str(j)) for j in range(60)]
        for roll, rows in ((prev, base), (nxt, [r for r in base if r["epic"] not in ("E101000", "E101001")]
                                         + [person("E1019001", 1, 1, "F", 19, "x"), person("E1019002", 1, 1, "M", 18, "y")])):
            p = os.path.join(tmp, S, roll, "ac_1", "data.parquet")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), p)
        sup = [dict(person("E1019001", 1, 1, "F", 19, "x"), section="1-घटक I - परिवर्धन की सूची"),
               dict(person("E1019002", 1, 1, "M", 18, "y"), section="1-घटक I - परिवर्धन की सूची"),
               dict(person("E101000", 1, 1, "M", 30, "0"), section="2-घटक II - विलोपन की सूची", code="E", code_ink=True),
               dict(person("E101001", 1, 1, "F", 31, "1"), section="2-घटक II - विलोपन की सूची", code="S", code_ink=True),
               dict(person("E101005", 1, 1, "F", 35, "5"), section="3-घटक III - संशोधन की सूची")]
        p = os.path.join(tmp, "supplements", S, "S28-2025-SUPP-4", "ac_1", "data.parquet")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pq.write_table(pa.Table.from_pylist(sup), p)
        out = {}
        D.run(S, tmp, out)
    steps = read(out, "steps.csv")
    sm = {r["list"]: r for r in read(out, "supplement_summary.csv") if r["ac"] == "1"}
    ok = [s_["step"] for s_ in steps] == [f"{prev}->{nxt}"]                       # the supplement is not a roll
    ok &= sm.get("additions", {}).get("records") == "2" and sm["additions"].get("in_next_roll") == "2"
    ok &= sm.get("deletions", {}).get("records") == "2" and sm["deletions"].get("in_prev_roll") == "2" \
        and sm["deletions"].get("gone_from_next_roll") == "2" and sm["deletions"].get("reasons") == "E:1 S:1"
    ok &= sm.get("corrections", {}).get("records") == "1"
    ok &= "## Supplement" in out["REPORT.md"].decode()
    return ok


def read(out, name):
    return list(csv.DictReader(io.StringIO(out[name].decode())))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        out = {}
        n = D.run(S, tmp, out)
    assert n == 2, n
    fails = []

    def check(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    steps = read(out, "steps.csv")
    check(any(s["step"] == f"{R1}->{R2}" for s in steps), "2027 text layer joins the step chain (26FIR -> 27DR)")
    check(any(s["step"] == f"{R1}->{R2}" and int(s["added"]) == 50 for s in steps), "state-wide additions = 50")

    ac = {(r["step"], r["ac"]): r for r in read(out, "ac_steps.csv")}
    a2 = ac.get((f"{R1}->{R2}", "2"), {})
    check(a2.get("added") == "50", f"AC2 additions counted per AC (got {a2.get('added')})")
    check(a2.get("removed_statewide") == "0", f"a booth missing from one roll is left out, not removed "
                                              f"(got {a2.get('removed_statewide')})")
    gaps = read(out, "excluded_booths.csv")
    check([(g["step"], g["ac"], g["part"], g["missing_in"]) for g in gaps] == [(f"{R1}->{R2}", "2", "9", R2)],
          f"left-out booths are listed (got {gaps})")
    check("left out" in out["REPORT.md"].decode(), "report says which booths were left out")
    check(a2.get("added_female_share") == "0.5", f"female share of additions per AC (got {a2.get('added_female_share')})")

    ba = [r for r in read(out, "booth_additions.csv") if r["flag"] == "True"]
    check([(r["ac"], r["part"]) for r in ba] == [("2", "2")], f"mass-addition booth flagged, only it (got {ba})")

    radar = {(r["roll"], r["ac"], r["part"]): r for r in read(out, "booth_radar.csv")}
    b = radar.get((R1, "1", "2"), {})
    check(b.get("sex_flag") == "True", f"booth sex-ratio skew flagged (got {b.get('females_per_1000_males')})")
    check(radar.get((R1, "1", "1"), {}).get("sex_flag") == "False", "balanced booth not flagged for sex ratio")
    c = radar.get((R1, "1", "3"), {})
    check(c.get("age_100_plus") == "15" and c.get("age_flag") == "True", f"centenarian cluster flagged (got {c})")
    check(radar.get((R1, "1", "4"), {}).get("age_flag") == "False", "normal booth not flagged for age")
    check(radar.get((R1, "2", "1"), {}).get("houses_over_25") == "1", "congested booth counts its house")

    houses = read(out, "congested_houses.csv")
    check(any(h["roll"] == R1 and h["ac"] == "2" and h["part"] == "1" and h["house_no"] == "7" and h["electors"] == "30"
              for h in houses), f"congested house listed with its size (got {houses[:3]})")

    cross = read(out, "dup_cross_ac.csv")
    check(any(r["roll"] == R1 and int(r["groups"]) == 1 for r in cross), f"same person under 2 EPICs in 2 ACs (got {cross})")

    ovs = {r["ac"]: r for r in read(out, "ocr_vs_2027.csv")}
    o1 = ovs.get("1", {})
    check(o1.get("matched_epics") == "589" and o1.get("name_exact") == str(round(584 / 589, 4)),
          f"OCR vs 2027 by EPIC: matched and name agreement (got {o1})")
    check(o1.get("age_within_1") == "1.0", f"OCR vs 2027 age agreement (got {o1.get('age_within_1')})")

    rep = out["REPORT.md"].decode()
    for h in ("Booths with unusual sex ratios", "Clusters of electors aged 100+", "Houses with more than 25 electors",
              "Booths with mass additions", "Same person-like record in more than one AC", "OCR checked against"):
        check(h in rep, f"report section: {h}")
    check("E2019999" not in rep and "RAMLAL" not in rep, "report carries no EPICs or names")

    check(not D.ac_flag(0.0017, 8.2) and D.ac_flag(0.3781, 2.71) and not D.ac_flag(0.05, 1.5),
          "AC flag needs substance (>= 1 % removed) as well as |z| >= 2")
    ex = [("S1", 26, 181, "R")]
    check("181" in D.near_gap(ex, "S1", 26, 182) and D.near_gap(ex, "S1", 26, 190) == ""
          and D.near_gap(ex, "S2", 26, 182) == "", "a flagged booth next to a missing booth is marked as such")
    check("of additions" in D.women_line(("S1", 7, 1000, 100, 0, 100, 0.1, 2.0, 0.6, 0.49, 10.8, 0.0,
                                          50, 0, 0.62, 0.05, 1.0)), "women line shows the female share of additions")

    import sys as _sys
    import types
    calls = {"n": 0}

    class Resp:
        status_code, content = 200, b"PARQ"

        def raise_for_status(self):
            pass

    def flaky(url, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("Broken pipe")
        return Resp()
    real = _sys.modules.get("requests")
    _sys.modules["requests"] = types.SimpleNamespace(get=flaky)
    try:
        got = D._get("http://x", "k", pause=0)
    finally:
        _sys.modules["requests"] = real
    check(got == b"PARQ" and calls["n"] == 3, f"a download survives 2 broken connections (calls {calls['n']})")

    irr = {(r["scope"], r["check"], r["ac"], r["part"]): int(r["count"]) for r in read(out, "irregularities.csv")}
    check(irr.get((R1, "parent_younger_than_child", "2", "6")) == 1, f"son older than his father flagged (got {irr})")
    check(not any(k[1].startswith("parent_") and k[:1] == (R1,) and k[2:] == ("2", "6") and k[1] != "parent_younger_than_child"
                  for k in irr), "a correct father-son pair is not flagged")
    check(irr.get((R1, "married_under_18", "2", "6")) == 1, "married woman aged 16 flagged")
    check(irr.get((f"{R1}->{R2}", "age_change_off_by_5plus", "2", "6")) == 1, "impossible age jump for one EPIC flagged")
    check(irr.get((f"{R1}->{R2}", "gender_flip", "2", "6")) == 1, "gender flip for one EPIC flagged")
    a1 = ac.get((f"{R1}->{R2}", "1"), {})
    check(a1.get("removed_statewide") == "0", f"electors marked deleted (Q) are not 'removed' in the next step "
                                              f"(got {a1.get('removed_statewide')})")
    marks = {(m["roll"], m["ac"], m["mark"]): int(m["electors"]) for m in read(out, "marked_in_roll.csv")}
    check(marks.get((R1, "1", "deleted:Q")) == 10 and marks.get((R1, "1", "unclear:#")) == 3
          and marks.get((R1, "1", "deleted:#gone")) == 2,
          f"deletion marks and unclear marks counted per roll and AC (got {marks})")
    check((R1, "parent_younger_than_child", "2", "8") not in irr,
          "a house number shared by two sections of a booth is not one household (no parent match across sections)")
    check((f"{R1}->{R2}", "age_change_off_by_5plus", "2", "7") not in irr,
          "an age the OCR itself flagged as uncertain is not counted as an irregularity")
    nb = {(r["roll"], r["scope"]): r for r in read(out, "namesake_baseline.csv")}
    o = nb.get((R1, "same_house"), {})
    check(o.get("pairs") == "2" and o.get("parent_younger") == "1",
          f"namesake baseline counts same-house parent pairs and hits (got {o})")
    check((R1, "other_house_placebo") in nb, "namesake baseline has the cross-house placebo row")
    check("## Irregularities" in rep and "SONX" not in rep and "E2069002" not in rep,
          "report has an irregularities section without names or EPICs")
    check("irregular_examples.parquet" in out, "examples with EPICs kept in a private file for checking against PDFs")
    check(resurrection_test(), "an EPIC removed in one roll and back in a later one is flagged")
    check(whole_booth_marked_test(), "a whole booth stamped deleted counts as 60 removals, not as a missing PDF")
    check(supplement_test(), "Supplement-4 analysed beside the chain (lists, reasons, cross-checks), never as a roll")

    check(D.hash_rule_applies(63693, 22377, 7117654, 2471) and not D.hash_rule_applies(24619, 1891, 8389498, 1526710)
          and not D.hash_rule_applies(64163, 529, 8259054, 98255),
          "'#'-gone rule applies only where '#' boxes vanish far above the background rate (2026 FIR yes; 2025 FIR, 2024 GE no)")

    item = D.deep_archive_item(S, "eci-s28-analysis", ["REPORT.md", "steps.csv"], "70-202612012300")
    check(item == {"key": "out/S28/_deep/70-202612012300", "payload": {"state": S, "keys": [
        "eci-s28-analysis/analysis/S28/deep/REPORT.md", "eci-s28-analysis/analysis/S28/deep/steps.csv"]}},
          f"deep outputs become one archive item for Drive (got {item})")

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
