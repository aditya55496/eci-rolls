"""T3: identity and EPIC checks A1–A5 (plan P3.A). Each returns CheckOut(rows, examples[, prefixes]).

rows: public aggregates in the plan P2.4 columns (no names, EPICs or house numbers).
examples: private, one per flagged record, with the PDF locator (roll, ac, part, page, serial_no) and the EPIC.
"""
from collections import namedtuple

from forensics import people as P
from forensics import stats as S
from forensics.calibrate import sim_sql

PUBLIC_COLUMNS = ("check_id", "scope", "unit", "ac", "part", "n", "count", "rate", "baseline", "expected", "ratio", "p",
                  "q", "robust_z", "flag", "count_all", "confirmed_2027", "threshold_variant")
CheckOut = namedtuple("CheckOut", "rows examples prefixes", defaults=(None,))
TEXT_ROLL = "S28-2027-DR"
NAME_T, REL_T = 0.88, 0.92          # T2b calibration (plan P10 v0.5)
DIFF_T = 0.5                        # 'different person' below this (A4's rule; AG2 on T2b, plan P10 v0.5.3)
MIN_BOOTH = 50


def _ratio(rate, baseline):
    if rate is None or baseline is None:
        return None
    if baseline == 0:
        return float("inf") if rate > 0 else None
    return rate / baseline


def row(check_id, scope, unit, ac=None, part=None, n=None, count=0, baseline=None, p=None, q=None, rz=None,
        flag=False, count_all=None, conf=None, variant="primary"):
    rate = count / n if n else None
    return {"check_id": check_id, "scope": scope, "unit": unit, "ac": ac, "part": part, "n": n, "count": count,
            "rate": rate, "baseline": baseline, "expected": n * baseline if (n and baseline is not None) else None,
            "ratio": _ratio(rate, baseline), "p": p, "q": q, "robust_z": rz,
            "flag": bool(flag), "count_all": count_all, "confirmed_2027": conf, "threshold_variant": variant}


def booth_rows(con, check_id, roll, counts, min_count, variant="primary", ratio=1.0):
    """Booth units of one roll: Poisson p of each booth's count against the roll's rate, BH q, robust z, plan P2.3 flag.
    counts: {(ac, part): (primary count with OCR-flagged fields excluded, count of all records, confirmed_2027)};
    the test and the flag use the primary count (plan P0.1 item 4). Booths under MIN_BOOTH electors are reported
    untested."""
    sizes = con.execute(f"""SELECT ac, part, count(*) FROM people WHERE roll = ? AND {P.elector_filter('a')}
                            GROUP BY ac, part ORDER BY ac, part""", [roll]).fetchall()
    tested = [(ac, part, n) for ac, part, n in sizes if n >= MIN_BOOTH]
    tot_n = sum(n for _, _, n in tested)
    tot_c = sum(counts.get((ac, part), (0,))[0] for ac, part, _ in tested)
    base = tot_c / tot_n if tot_n else 0.0
    ps = [S.poisson_sf(counts.get((ac, part), (0,))[0], n * base) if base else 1.0 for ac, part, n in tested]
    qs = S.bh(ps) if ps else []
    rates = [counts.get((ac, part), (0,))[0] / n for ac, part, n in tested]
    out = []
    for (ac, part, n), p, q, r in zip(tested, ps, qs, rates):
        c, al, cf = counts.get((ac, part), (0, 0, None))
        rz = S.robust_z(r, rates)
        out.append(row(check_id, roll, "booth", ac, part, n, c, base, p, q, rz,
                       S.flag(c, n, base, q=q, rz=rz, min_count=min_count, ratio=ratio), al, cf, variant))
    for ac, part, n in sizes:
        if n < MIN_BOOTH:
            c, al, cf = counts.get((ac, part), (0, 0, None))
            out.append(row(check_id, roll, "booth_untested", ac, part, n, c, base, count_all=al, conf=cf, variant=variant))
    return out


def _has_text(con, roll):
    return roll != TEXT_ROLL and con.execute("SELECT count(*) > 0 FROM people WHERE roll = ?", [TEXT_ROLL]).fetchone()[0]


def a1_duplicate_epic(con, roll, min_count=3):
    """A1: an EPIC with more than one elector record in one roll; each extra record is classed by where it sits
    relative to the first (same booth & serial / same booth / same AC / other AC) and by identity: same person
    (calibrated name/relation similarity, same sex, age within 1), collision of two people (name AND relation
    similarity < 0.5, or the sex differs: A4's rule), or uncertain (between the two; never a finding)."""
    el = P.elector_filter("a")
    text = _has_text(con, roll)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE a1 AS
        WITH e AS (SELECT * FROM people WHERE roll = '{roll}' AND {el}),
             d AS (SELECT epic, bool_or(fl_epic) AS anyfl FROM e GROUP BY epic HAVING count(*) > 1),
             r AS (SELECT e.*, d.anyfl, row_number() OVER (PARTITION BY e.epic ORDER BY ac, part, serial) AS rn
                   FROM e JOIN d USING (epic)),
             t AS (SELECT epic FROM people WHERE roll = '{TEXT_ROLL}' AND {el} GROUP BY epic HAVING count(*) > 1)
        SELECT r.*, f.ac AS f_ac, f.part AS f_part, f.serial AS f_serial,
               CASE WHEN r.rn = 1 THEN NULL
                    WHEN r.ac = f.ac AND r.part = f.part AND r.serial = f.serial THEN 'same_booth_same_serial'
                    WHEN r.ac = f.ac AND r.part = f.part THEN 'same_booth'
                    WHEN r.ac = f.ac THEN 'same_ac_other_booth' ELSE 'other_ac' END AS cls,
               CASE WHEN {sim_sql('r.name', 'f.name')} >= {NAME_T} AND {sim_sql('r.rel', 'f.rel')} >= {REL_T}
                         AND r.g = f.g AND abs(r.age - f.age) <= 1 THEN 'same_person'
                    WHEN ({sim_sql('r.name', 'f.name')} < {DIFF_T} AND {sim_sql('r.rel', 'f.rel')} < {DIFF_T})
                         OR (r.g IN ('M', 'F') AND f.g IN ('M', 'F') AND r.g <> f.g) THEN 'collision'
                    ELSE 'uncertain' END AS ident,
               {'r.epic IN (SELECT epic FROM t)' if text else 'NULL'} AS in_text
        FROM r JOIN r f ON f.epic = r.epic AND f.rn = 1""")
    counts = {(ac, part): (c, ex, cf) for ac, part, c, ex, cf in con.execute(f"""
        SELECT ac, part, count(*) FILTER (WHERE NOT anyfl), count(*),
               {'count(*) FILTER (WHERE in_text)' if text else 'NULL'} FROM a1 GROUP BY ac, part""").fetchall()}
    rows = booth_rows(con, "A1", roll, counts, min_count)
    for cls, ident, c, al in con.execute("""SELECT cls, ident, count(*) FILTER (WHERE NOT anyfl), count(*) FROM a1
                                            WHERE rn > 1 GROUP BY ALL ORDER BY ALL""").fetchall():
        rows.append(row("A1", roll, f"roll:{cls}:{ident}", count=c, count_all=al))
    examples = [{"check_id": "A1", "scope": roll, "roll": roll, "ac": ac, "part": part, "page": page,
                 "serial_no": serial, "epic": epic,
                 "detail": {"class": cls, "identity": ident, "first": [f_ac, f_part, f_serial]}}
                for ac, part, page, serial, epic, cls, ident, f_ac, f_part, f_serial in con.execute(
                    """SELECT ac, part, page, serial, epic, cls, ident, f_ac, f_part, f_serial FROM a1 WHERE rn > 1
                       ORDER BY ac, part, serial""").fetchall()]
    return CheckOut(rows, examples)


def a2_epic_format(con, roll, prefix_roll=None, min_count=3, rare_below=50):
    """A2: EPICs outside the standard (3 letters + 7 digits) and legacy (XX/00/000/000000) formats, per booth; the
    legacy_invalid variant also counts legacy EPICs. Prefix table of standard EPICs (3-letter series, no PII)."""
    el = P.elector_filter("a")
    rows = []
    for variant, cond in (("primary", "epic_class = 'invalid'"), ("legacy_invalid", "epic_class <> 'std'")):
        counts = {(ac, part): (c, al, None) for ac, part, c, al in con.execute(f"""
            SELECT ac, part, count(*) FILTER (WHERE {cond} AND NOT fl_epic), count(*) FILTER (WHERE {cond})
            FROM people WHERE roll = ? AND {el} GROUP BY ac, part""", [roll]).fetchall()}
        rows += booth_rows(con, "A2", roll, counts, min_count, variant)
    prefixes = [{"prefix": pre, "count": c, "acs": a, "rare": c < rare_below} for pre, c, a in con.execute(f"""
        SELECT substr(epic, 1, 3), count(*), count(DISTINCT ac) FROM people
        WHERE roll = ? AND {el} AND epic_class = 'std' GROUP BY 1 ORDER BY 2 DESC""", [prefix_roll or roll]).fetchall()]
    examples = [{"check_id": "A2", "scope": roll, "roll": roll, "ac": ac, "part": part, "page": page,
                 "serial_no": serial, "epic": epic, "detail": {"class": cl}}
                for ac, part, page, serial, epic, cl in con.execute(f"""
                    SELECT ac, part, page, serial, epic, epic_class FROM people
                    WHERE roll = ? AND {el} AND epic_class <> 'std' ORDER BY ac, part, serial""", [roll]).fetchall()]
    return CheckOut(rows, examples, prefixes)


# ---------------------------------------------------------------------------------------------------------------- A3
CONTROL_FLOOR = 0.2   # lowest control expectation used in a test (plan P2.5; was the 5-seed resolution, kept as a floor)


def a3_house_expectation(pairs, house_counts, n):
    """Exact expectation of the house-shuffle control: same-name pairs anywhere in the booth x the chance that two
    given records share a (non-placeholder) house after a random permutation of the booth's house keys."""
    if n < 2:
        return 0.0
    return pairs * sum(c * (c - 1) for c in house_counts.values()) / (n * (n - 1))


def _a3_pairs(con, src, tol, house, fuzzy, age_band=None):
    """Same-person-like pairs inside one booth of `src` (a table shaped like people): different EPICs, same sex,
    relation name and name (exact, or similarity >= 0.9 when fuzzy), age difference <= tol (or inside age_band for
    the namesake control), and the same non-placeholder house when `house`. Returns {(ac, part): (primary, all)}."""
    name = f"{sim_sql('a.name', 'b.name')} >= 0.9" if fuzzy else "a.name = b.name"
    age = (f"abs(a.age - b.age) BETWEEN {age_band[0]} AND {age_band[1]}" if age_band
           else f"abs(a.age - b.age) <= {tol}")
    hs = "AND a.house = b.house AND NOT a.house_placeholder" if house else ""
    fl = "(a.fl_name OR a.fl_rel OR a.fl_age OR a.fl_gender OR b.fl_name OR b.fl_rel OR b.fl_age OR b.fl_gender)"
    return {(ac, part): (pr, al) for ac, part, pr, al in con.execute(f"""
        SELECT a.ac, a.part, count(*) FILTER (WHERE NOT {fl}), count(*)
        FROM {src} a JOIN {src} b ON a.ac = b.ac AND a.part = b.part AND a.g = b.g AND a.rel = b.rel AND a.epic < b.epic
        WHERE a.g IN ('M', 'F') AND a.rel <> '' AND a.name <> '' AND a.age IS NOT NULL AND b.age IS NOT NULL
          AND {name} AND {age} {hs}
        GROUP BY ALL""").fetchall()}


def a3_one_person_many_epics(con, roll, min_pairs=3, ratio=3.0):
    """A3: one person listed under several EPICs in one roll. Variant (i) house: same house of the same booth;
    control = the exact expectation of shuffling house keys within each booth (a3_house_expectation). Variant (ii) booth:
    anywhere in the booth; control = pairs with the same name/relation whose ages differ by 5-15 years, scaled to the
    tolerance band (unordered pairs: a +-tol band holds 2*tol+1 signed differences, the 5..15 band 22). A booth is
    flagged when the primary count (OCR-flagged fields excluded) >= 3 pairs, >= 3x the control, and Poisson q < 0.01."""
    el = P.elector_filter("a")
    con.execute(f"CREATE OR REPLACE TEMP TABLE a3e AS SELECT * FROM people WHERE roll = '{roll}' AND {el}")
    sizes = {(ac, part): n for ac, part, n in con.execute(
        "SELECT ac, part, count(*) FROM a3e GROUP BY ac, part").fetchall()}
    rows, examples = [], []
    for variant, tol, fuzzy in (("primary", 1, False), ("age_pm0", 0, False), ("age_pm2", 2, False),
                                ("name_sim_0.9", 1, True)):
        for kind in ("house", "booth"):
            obs = _a3_pairs(con, "a3e", tol, kind == "house", fuzzy)
            if kind == "house":
                anyhouse = _a3_pairs(con, "a3e", tol, False, fuzzy)
                hc = {}
                for ac, part, h, c in con.execute("""SELECT ac, part, house, count(*) FROM a3e
                                                     WHERE NOT house_placeholder GROUP BY ALL""").fetchall():
                    hc.setdefault((ac, part), {})[h] = c
                ctrl = {k: a3_house_expectation(pr, hc.get(k, {}), sizes[k]) for k, (pr, _) in anyhouse.items()}
            else:
                band = _a3_pairs(con, "a3e", tol, False, fuzzy, age_band=(5, 15))
                ctrl = {k: pr * (2 * tol + 1) / 22 for k, (pr, _) in band.items()}
            tested = [(k, n) for k, n in sorted(sizes.items()) if n >= MIN_BOOTH]
            ps = [S.poisson_sf(obs.get(k, (0, 0))[0], max(ctrl.get(k, 0.0), CONTROL_FLOOR)) for k, _ in tested]
            qs = S.bh(ps) if ps else []
            for (k, n), p, q in zip(tested, ps, qs):
                c, al = obs.get(k, (0, 0))
                e = max(ctrl.get(k, 0.0), CONTROL_FLOOR)
                r = row("A3", roll, f"booth:{kind}", k[0], k[1], n, c, None, p, q, None,
                        c >= min_pairs and c >= ratio * e and q < 0.01, al, None, variant)
                r["expected"], r["ratio"] = e, c / e
                rows.append(r)
            if variant == "primary":
                hs = "AND a.house = b.house AND NOT a.house_placeholder" if kind == "house" else ""
                examples += [{"check_id": "A3", "scope": roll, "roll": roll, "ac": ac, "part": part, "page": page,
                              "serial_no": serial, "epic": epic,
                              "detail": {"variant": kind, "pair_epic": e2, "pair_serial": s2}}
                             for ac, part, page, serial, epic, e2, s2 in con.execute(f"""
                    SELECT b.ac, b.part, b.page, b.serial, b.epic, a.epic, a.serial
                    FROM a3e a JOIN a3e b ON a.ac = b.ac AND a.part = b.part AND a.g = b.g AND a.rel = b.rel
                      AND a.epic < b.epic AND a.name = b.name
                    WHERE a.g IN ('M', 'F') AND a.rel <> '' AND a.name <> '' AND abs(a.age - b.age) <= 1
                      AND NOT (a.fl_name OR a.fl_rel OR a.fl_age OR a.fl_gender OR b.fl_name OR b.fl_rel OR b.fl_age
                               OR b.fl_gender) {hs}
                    ORDER BY 1, 2, 4""").fetchall()]
    return CheckOut(rows, examples)


# ----------------------------------------------------------------------------------------------------------- A4, A5
QUALIFYING = {"S28-2024-GEN-FIR": (2024, 1), "S28-2025-DR": (2025, 1), "S28-2025-FIR": (2025, 1),
              "S28-2026-DR": (2026, 7), "S28-2026-FIR": (2026, 7), "S28-2027-DR": (2027, 1)}
# ages refer to these qualifying dates (printed "आयु <date>"; R25F, R26F read by CC2, the rest by AG2; R24 Plausible)


def dyears(a, b):
    (ya, ma), (yb, mb) = QUALIFYING[a], QUALIFYING[b]
    return (yb - ya) + (mb - ma) / 12


def _step_booth_rows(con, check_id, scope, roll, counts, ctrl, min_count, ratio, variant):
    """Booths of `roll` tested against a per-booth control expectation (Poisson, BH, floor CONTROL_FLOOR)."""
    sizes = con.execute(f"""SELECT ac, part, count(*) FROM people WHERE roll = ? AND {P.elector_filter('a')}
                            GROUP BY ac, part HAVING count(*) >= {MIN_BOOTH} ORDER BY ac, part""", [roll]).fetchall()
    exp = [max(ctrl.get((ac, part), 0.0), CONTROL_FLOOR) for ac, part, _ in sizes]
    ps = [S.poisson_sf(counts.get((ac, part), (0, 0))[0], e) for (ac, part, _), e in zip(sizes, exp)]
    qs = S.bh(ps) if ps else []
    out = []
    for (ac, part, n), e, p, q in zip(sizes, exp, ps, qs):
        c, al = counts.get((ac, part), (0, 0))
        r = row(check_id, scope, "booth", ac, part, n, c, None, p, q, None,
                c >= min_count and c >= ratio * e and q < 0.01, al, None, variant)
        r["expected"], r["ratio"] = e, c / e
        out.append(r)
    return out


def a4_one_epic_many_people(con, a, b, min_count=3):
    """A4: the same EPIC in rolls a and b held by a different person: name AND relation similarity below t, and the
    sex differs or the age is >= 10 years off the qualifying-date gap. Booths of roll b; Poisson vs the step's rate.
    Primary excludes pairs with any OCR-flagged name, relation, age or sex; confirmed_2027 = count when b is exact."""
    el = P.elector_filter("a")
    dy = dyears(a, b)
    scope = f"{a}->{b}"
    rows, examples = [], []
    for variant, t in (("primary", 0.5), ("sim_0.4", 0.4), ("sim_0.6", 0.6)):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE a4 AS
            SELECT B.ac, B.part, B.page, B.serial, B.epic,
                   (A.fl_name OR A.fl_rel OR A.fl_age OR A.fl_gender OR B.fl_name OR B.fl_rel OR B.fl_age
                    OR B.fl_gender) AS anyfl
            FROM (SELECT * FROM people WHERE roll = '{a}' AND {el}) A
            JOIN (SELECT * FROM people WHERE roll = '{b}' AND {el}) B USING (epic)
            WHERE A.name <> '' AND B.name <> '' AND {sim_sql('A.name', 'B.name')} < {t}
              AND {sim_sql('A.rel', 'B.rel')} < {t}
              AND ((A.g IN ('M', 'F') AND B.g IN ('M', 'F') AND A.g <> B.g) OR abs((B.age - A.age) - {dy}) >= 10)""")
        counts = {(ac, part): (c, al, (c if b == TEXT_ROLL else None)) for ac, part, c, al in con.execute(
            "SELECT ac, part, count(*) FILTER (WHERE NOT anyfl), count(*) FROM a4 GROUP BY ac, part").fetchall()}
        for r in booth_rows(con, "A4", b, counts, min_count, variant):
            r["scope"] = scope
            rows.append(r)
        if variant == "primary":
            examples = [{"check_id": "A4", "scope": scope, "roll": b, "ac": ac, "part": part, "page": page,
                         "serial_no": serial, "epic": epic, "detail": {"prev_roll": a}}
                        for ac, part, page, serial, epic in con.execute(
                            "SELECT ac, part, page, serial, epic FROM a4 WHERE NOT anyfl ORDER BY 1, 2, 4").fetchall()]
    return CheckOut(rows, examples)


def _a5_pairs(con, a, b, t, dy, new_src):
    lo, hi = int(dy // 1) - 2, -int(-dy // 1) + 2
    return con.execute(f"""
        SELECT g_.ac, g_.part, g_.page, g_.serial, g_.epic, n_.epic,
               (g_.fl_name OR g_.fl_rel OR g_.fl_age OR g_.fl_house OR n_.fl_name OR n_.fl_rel OR n_.fl_age
                OR n_.fl_house) AS anyfl
        FROM a5_gone g_ JOIN {new_src} n_ ON g_.ac = n_.ac AND g_.house = n_.house AND g_.g = n_.g
        WHERE NOT g_.house_placeholder AND g_.g IN ('M', 'F') AND g_.name <> '' AND g_.rel <> ''
          AND {sim_sql('g_.name', 'n_.name')} >= {t} AND {sim_sql('g_.rel', 'n_.rel')} >= {t}
          AND n_.age - g_.age BETWEEN {lo} AND {hi}""").fetchall()


def a5_epic_replaced(con, a, b, min_count=3, ratio=3.0):
    """A5: a person of roll a whose EPIC is gone from roll b state-wide, while roll b has a NEW EPIC (absent from roll
    a state-wide) in the same AC and house, same sex, name and relation similarity >= t, and age progressed by the
    gap +-2. Booths of roll a. Control: the exact expectation of shuffling roll b's house keys within each of b's
    booths: for each gone person, 1 - prod(1 - share of the candidate's booth living in the gone person's house)."""
    el = P.elector_filter("a")
    dy = dyears(a, b)
    scope = f"{a}->{b}"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE a5_gone AS SELECT * FROM people A WHERE roll = '{a}' AND {el}
                    AND NOT EXISTS (SELECT 1 FROM people B WHERE B.roll = '{b}' AND B.epic = A.epic)""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE a5_new AS SELECT * FROM people B WHERE roll = '{b}' AND {el}
                    AND NOT EXISTS (SELECT 1 FROM people A WHERE A.roll = '{a}' AND A.epic = B.epic)""")
    rows, examples = [], []
    for variant, t in (("primary", 0.9), ("sim_0.85", 0.85), ("sim_0.95", 0.95)):
        pairs = _a5_pairs(con, a, b, t, dy, "a5_new")
        counts = {}
        seen = set()
        for ac, part, page, serial, epic, new_epic, anyfl in pairs:
            if epic in seen:
                continue
            seen.add(epic)
            c, al = counts.get((ac, part), (0, 0))
            counts[(ac, part)] = (c + (not anyfl), al + 1)
        lo, hi = int(dy // 1) - 2, -int(-dy // 1) + 2
        ctrl = dict(con.execute(f"""
            WITH bs AS (SELECT ac, part, count(*) AS n FROM people WHERE roll = '{b}' AND {el} GROUP BY ac, part),
                 hc AS (SELECT ac, part, house, count(*) AS c FROM people WHERE roll = '{b}' AND {el}
                        AND NOT house_placeholder GROUP BY ALL),
                 cand AS (
                   SELECT g_.epic, g_.ac, g_.part, coalesce(hc.c, 0) / bs.n AS p
                   FROM a5_gone g_ JOIN a5_new n_ ON g_.ac = n_.ac AND g_.g = n_.g
                   JOIN bs ON bs.ac = n_.ac AND bs.part = n_.part
                   LEFT JOIN hc ON hc.ac = n_.ac AND hc.part = n_.part AND hc.house = g_.house
                   WHERE NOT g_.house_placeholder AND g_.g IN ('M', 'F') AND g_.name <> '' AND g_.rel <> ''
                     AND {sim_sql('g_.name', 'n_.name')} >= {t} AND {sim_sql('g_.rel', 'n_.rel')} >= {t}
                     AND n_.age - g_.age BETWEEN {lo} AND {hi}
                     AND NOT (g_.fl_name OR g_.fl_rel OR g_.fl_age OR g_.fl_house OR n_.fl_name OR n_.fl_rel
                              OR n_.fl_age OR n_.fl_house))
            SELECT (ac, part), sum(pg) FROM (SELECT ac, part, epic, 1 - product(1 - p) AS pg FROM cand GROUP BY ALL)
            GROUP BY ac, part""").fetchall())
        ctrl = {tuple(k.values()) if isinstance(k, dict) else tuple(k): v for k, v in ctrl.items()}
        rows += _step_booth_rows(con, "A5", scope, a, counts, ctrl, min_count, ratio, variant)
        if variant == "primary":
            done = set()
            for ac, part, page, serial, epic, new_epic, anyfl in pairs:
                if not anyfl and epic not in done:
                    done.add(epic)
                    examples.append({"check_id": "A5", "scope": scope, "roll": a, "ac": ac, "part": part, "page": page,
                                     "serial_no": serial, "epic": epic, "detail": {"new_epic": new_epic, "new_roll": b}})
    return CheckOut(rows, examples)
