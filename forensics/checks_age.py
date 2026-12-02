"""T4: age checks B6-B11 (plan P3.B). Primary counts leave out records whose age the OCR flagged (brief pitfall 5);
count_all keeps them as context. Public rows only; private examples carry the PDF locator."""
import math

from forensics import people as P
from forensics import stats as S
from forensics.checks_identity import CheckOut, MIN_BOOTH, TEXT_ROLL, booth_rows, dyears, row

EL = P.elector_filter("a")


def whipple(counts):
    """Whipple's index on ages 23-62: 500 x (ages ending in 0 or 5) / all. 100 = no heaping, 500 = all heaped."""
    tot = sum(c for a, c in counts.items() if 23 <= a <= 62)
    heaped = sum(c for a, c in counts.items() if 25 <= a <= 60 and a % 5 == 0)
    return 500 * heaped / tot if tot else None


def myers(counts, lo=20):
    """Myers' blended index on ages lo..lo+59: half the summed absolute deviation (in %) of each terminal digit's
    blended share from 10 %. 0 = no digit preference, 90 = every age ends in one digit."""
    blended = []
    for d in range(10):
        s1 = sum(counts.get(lo + d + 10 * k, 0) for k in range(5))
        s2 = sum(counts.get(lo + 10 + d + 10 * k, 0) for k in range(5))
        blended.append((d + 1) * s1 + (9 - d) * s2)
    tot = sum(blended)
    return 50 * sum(abs(b / tot - 0.1) for b in blended) if tot else None


def _rows_for(con, check_id, roll, sql_primary, sql_all, min_count, variant, ratio=2.0, extra_from=""):
    counts = {(ac, part): (c, al, None) for ac, part, c, al in con.execute(f"""
        SELECT ac, part, count(*) FILTER (WHERE {sql_primary}), count(*) FILTER (WHERE {sql_all})
        FROM people {extra_from} WHERE roll = '{roll}' AND {EL} GROUP BY ac, part""").fetchall()}
    return booth_rows(con, check_id, roll, counts, min_count, variant, ratio)


def b6_impossible_ages(con, roll):
    """B6: ages under 18, over 120 (over 110 as a variant) and missing, per booth."""
    rows = []
    for variant, cond in (("under18", "age < 18"), ("over120", "age > 120"), ("over110", "age > 110")):
        rows += _rows_for(con, "B6", roll, f"{cond} AND NOT fl_age", cond, 3, variant)
    rows += _rows_for(con, "B6", roll, "age IS NULL", "age IS NULL", 3, "missing")
    return CheckOut(rows, _examples(con, "B6", roll, "(age < 18 OR age > 110) AND NOT fl_age"))


def b7_old_clusters(con, roll):
    """B7: electors aged 100+ (min 5) and 90+ (min 10, 2x the roll's rate) per booth; 95+ and 105+ as variants."""
    rows = []
    for variant, lo, mn in (("age_100", 100, 5), ("age_95", 95, 5), ("age_105", 105, 5), ("age_90", 90, 10)):
        rows += _rows_for(con, "B7", roll, f"age >= {lo} AND NOT fl_age", f"age >= {lo}", mn, variant)
    return CheckOut(rows, _examples(con, "B7", roll, "age >= 100 AND NOT fl_age"))


def _age_counts(con, roll, by):
    out = {}
    for k1, k2, a, c in con.execute(f"""SELECT {by}, age, count(*) FROM people WHERE roll = '{roll}' AND {EL}
                                       AND age IS NOT NULL AND NOT fl_age GROUP BY ALL""").fetchall():
        out.setdefault((k1, k2), {})[a] = c
    return out


def b8_heaping(con, roll):
    """B8: Whipple per AC (flag > 125) and per booth with >= 200 people aged 23-62 (flag > 175; 100 and 400 as
    variants); Myers per AC (reported). count = people aged 23-62, rate = the index."""
    rows = []
    for (ac, _), cnt in sorted(_age_counts(con, roll, "ac, NULL").items()):
        w, n = whipple(cnt), sum(c for a, c in cnt.items() if 23 <= a <= 62)
        rows.append(row("B8_whipple", roll, "ac", ac, None, n, n, None, flag=w is not None and w > 125) | {"rate": w})
        rows.append(row("B8_myers", roll, "ac", ac, None, n, n, None) | {"rate": myers(cnt)})
    for (ac, part), cnt in sorted(_age_counts(con, roll, "ac, part").items()):
        w, n = whipple(cnt), sum(c for a, c in cnt.items() if 23 <= a <= 62)
        for variant, mn in (("primary", 200), ("n100", 100), ("n400", 400)):
            if n >= mn:
                rows.append(row("B8_whipple", roll, "booth", ac, part, n, n, None, flag=w > 175, variant=variant)
                            | {"rate": w})
    return CheckOut(rows, [])


def b9_age_change(con, a, b):
    """B9: the same EPIC's age between rolls a and b against the qualifying-date gap [floor, ceil]: off by >= 5 (3
    and 10 as variants), a decrease of 2+ years, frozen (no change over a gap of 2+ years). Booths of roll a; a booth
    is also flagged for a bulk rewrite when >= 20 % of >= 20 matched electors are off by 5+."""
    dy = dyears(a, b)
    lo, hi = math.floor(dy), math.ceil(dy)
    scope = f"{a}->{b}"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE b9 AS
        SELECT A.ac, A.part, A.page, A.serial, A.epic, B.age - A.age AS d, (A.fl_age OR B.fl_age) AS fl
        FROM (SELECT * FROM people WHERE roll = '{a}' AND {EL}) A
        JOIN (SELECT * FROM people WHERE roll = '{b}' AND {EL}) B USING (epic)
        WHERE A.age IS NOT NULL AND B.age IS NOT NULL""")
    rows = []
    conds = [("off_5", f"(d < {lo} - 5 OR d > {hi} + 5)"), ("off_3", f"(d < {lo} - 3 OR d > {hi} + 3)"),
             ("off_10", f"(d < {lo} - 10 OR d > {hi} + 10)"), ("decrease", "d <= -2")]
    if dy >= 2:
        conds.append(("frozen", "d = 0"))
    for variant, cond in conds:
        counts = {(ac, part): (c, al, (c if b == TEXT_ROLL else None)) for ac, part, c, al in con.execute(f"""
            SELECT ac, part, count(*) FILTER (WHERE {cond} AND NOT fl), count(*) FILTER (WHERE {cond})
            FROM b9 GROUP BY ac, part""").fetchall()}
        for r in booth_rows(con, "B9", a, counts, 5, variant):
            r["scope"] = scope
            rows.append(r)
    for ac, part, n, c in con.execute(f"""SELECT ac, part, count(*) FILTER (WHERE NOT fl),
            count(*) FILTER (WHERE (d < {lo} - 5 OR d > {hi} + 5) AND NOT fl) FROM b9 GROUP BY ac, part""").fetchall():
        rows.append(row("B9", scope, "booth", ac, part, n, c, None, flag=n >= 20 and c / n >= 0.2,
                        variant="bulk_rewrite"))
    ex = [{"check_id": "B9", "scope": scope, "roll": a, "ac": ac, "part": part, "page": page, "serial_no": s,
           "epic": e, "detail": {"age_change": d, "gap_years": dy}}
          for ac, part, page, s, e, d in con.execute(f"""SELECT ac, part, page, serial, epic, d FROM b9
              WHERE NOT fl AND (d < {lo} - 5 OR d > {hi} + 5 OR d <= -2) ORDER BY 1, 2, 4""").fetchall()]
    return CheckOut(rows, ex)


def b10_identical_ages(con, roll):
    """B10: (i) the booth's most common age against the roll's age distribution (Poisson, min 15, 4x, q < 0.01;
    the share of those records on one page is reported, since one page is one OCR crop); (ii) houses of >= 5
    electors (4 and 6 as variants) who all share one age, flagged per booth from 2 such houses."""
    dist = {a: c for (_, _), cnt in _age_counts(con, roll, "NULL, NULL").items() for a, c in cnt.items()}
    tot = sum(dist.values())
    by_booth = _age_counts(con, roll, "ac, part")
    sizes = {(ac, part): n for ac, part, n in con.execute(f"""SELECT ac, part, count(*) FROM people
        WHERE roll = '{roll}' AND {EL} AND age IS NOT NULL AND NOT fl_age GROUP BY ALL""").fetchall()}
    tested = [k for k in sorted(by_booth) if sizes.get(k, 0) >= MIN_BOOTH]
    modal = {k: max(by_booth[k].items(), key=lambda x: (x[1], -x[0])) for k in tested}
    exp = {k: sizes[k] * dist[modal[k][0]] / tot for k in tested}
    ps = [S.poisson_sf(modal[k][1], exp[k]) for k in tested]
    qs = S.bh(ps) if ps else []
    rows = []
    for k, p, q in zip(tested, ps, qs):
        age, c = modal[k]
        r = row("B10", roll, "booth", k[0], k[1], sizes[k], c, dist[age] / tot, p, q, None,
                c >= 15 and c >= 4 * exp[k] and q < 0.01, variant="modal_age")
        pg = con.execute(f"""SELECT max(c) FROM (SELECT page, count(*) AS c FROM people WHERE roll = '{roll}' AND {EL}
            AND ac = ? AND part = ? AND age = ? AND NOT fl_age GROUP BY page)""", [k[0], k[1], age]).fetchone()[0]
        r["page_share"] = (pg or 0) / c
        rows.append(r)
    for variant, size in (("house_5", 5), ("house_4", 4), ("house_6", 6)):
        for ac, part, n_houses in con.execute(f"""
            SELECT ac, part, count(*) FROM (
              SELECT ac, part, house FROM people WHERE roll = '{roll}' AND {EL} AND NOT house_placeholder
              AND age IS NOT NULL AND NOT fl_age GROUP BY ac, part, house
              HAVING count(*) >= {size} AND min(age) = max(age)) GROUP BY ac, part""").fetchall():
            rows.append(row("B10", roll, "booth", ac, part, None, n_houses, None, flag=n_houses >= 2,
                            variant=variant))
    for k in tested:
        if not any(r["ac"] == k[0] and r["part"] == k[1] and r["threshold_variant"] == "house_5" for r in rows):
            rows.append(row("B10", roll, "booth", k[0], k[1], None, 0, None, variant="house_5"))
    return CheckOut(rows, [])


def b11_addition_ages(con, a, b):
    """B11: additions = EPICs of roll b absent from roll a state-wide. Per booth of b, the share of additions aged
    60+ (40+ primary per the plan, 35+, 50+, 60+ reported as variants) against the step's additions (beta-binomial
    family test, min 10, 2x). Per AC, the share of first-time voters (18-19) among additions vs the state, two-sided
    (flag < 0.5x or > 2x with q < 0.01)."""
    scope = f"{a}->{b}"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE b11 AS SELECT * FROM people B WHERE roll = '{b}' AND {EL}
                    AND NOT EXISTS (SELECT 1 FROM people A WHERE A.roll = '{a}' AND A.epic = B.epic)
                    AND age IS NOT NULL AND NOT fl_age""")
    rows = []
    for variant, lo in (("new_40plus", 40), ("new_35plus", 35), ("new_50plus", 50), ("new_60plus", 60)):
        units = con.execute(f"""SELECT ac, part, count(*) FILTER (WHERE age >= {lo}), count(*) FROM b11
                                GROUP BY ac, part ORDER BY ac, part""").fetchall()
        ft = S.family_test([(c, n) for _, _, c, n in units], min_count=10, ratio=2)
        for (ac, part, c, n), (p, q, rz, f) in zip(units, ft.rows):
            r = row("B11", scope, "booth", ac, part, n, c, ft.p0, p, q, rz, flag=f, variant=variant)
            r["rho"] = ft.rho
            rows.append(r)
    ac_units = con.execute("""SELECT ac, count(*) FILTER (WHERE age BETWEEN 18 AND 19), count(*) FROM b11
                              GROUP BY ac ORDER BY ac""").fetchall()
    p0 = sum(c for _, c, _ in ac_units) / max(1, sum(n for *_, n in ac_units))
    ps = [min(1.0, 2 * min(S.binom_sf(c, n, p0), 1 - S.binom_sf(c + 1, n, p0))) for _, c, n in ac_units]
    qs = S.bh(ps) if ps else []
    for (ac, c, n), p, q in zip(ac_units, ps, qs):
        share = c / n if n else 0
        rows.append(row("B11", scope, "ac", ac, None, n, c, p0, p, q,
                        flag=q < 0.01 and (share < 0.5 * p0 or share > 2 * p0), variant="first_time_18_19"))
    return CheckOut(rows, [])


def _examples(con, check_id, roll, cond):
    return [{"check_id": check_id, "scope": roll, "roll": roll, "ac": ac, "part": part, "page": page, "serial_no": s,
             "epic": e, "detail": {"age": age}}
            for ac, part, page, s, e, age in con.execute(f"""SELECT ac, part, page, serial, epic, age FROM people
                WHERE roll = '{roll}' AND {EL} AND {cond} ORDER BY 1, 2, 4""").fetchall()]
