"""T3: identity and EPIC checks A1–A5 (plan P3.A). Each returns CheckOut(rows, examples[, prefixes]).

rows: public aggregates in the plan P2.4 columns (no names, EPICs or house numbers).
examples: private, one per flagged record, with the PDF locator (roll, ac, part, page, serial_no) and the EPIC.
"""
from collections import namedtuple

from forensics import people as P
from forensics import stats as S
from forensics.calibrate import sim_sql

PUBLIC_COLUMNS = ("check_id", "scope", "unit", "ac", "part", "n", "count", "rate", "baseline", "expected", "ratio", "p",
                  "q", "robust_z", "flag", "count_excl_flagged", "confirmed_2027", "threshold_variant")
CheckOut = namedtuple("CheckOut", "rows examples prefixes", defaults=(None,))
TEXT_ROLL = "S28-2027-DR"
NAME_T, REL_T = 0.88, 0.92          # T2b calibration (plan P10 v0.5)
MIN_BOOTH = 50


def row(check_id, scope, unit, ac=None, part=None, n=None, count=0, baseline=None, p=None, q=None, rz=None,
        flag=False, excl=None, conf=None, variant="primary"):
    rate = count / n if n else None
    return {"check_id": check_id, "scope": scope, "unit": unit, "ac": ac, "part": part, "n": n, "count": count,
            "rate": rate, "baseline": baseline, "expected": n * baseline if (n and baseline is not None) else None,
            "ratio": (rate / baseline) if (rate is not None and baseline) else None, "p": p, "q": q, "robust_z": rz,
            "flag": bool(flag), "count_excl_flagged": excl, "confirmed_2027": conf, "threshold_variant": variant}


def booth_rows(con, check_id, roll, counts, min_count, variant="primary", ratio=1.0):
    """Booth units of one roll: Poisson p of each booth's count against the roll's rate, BH q, robust z, plan P2.3 flag.
    counts: {(ac, part): (count, count_excl_flagged, confirmed_2027)}. Booths under MIN_BOOTH electors are reported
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
        c, ex, cf = counts.get((ac, part), (0, 0, None))
        rz = S.robust_z(r, rates)
        out.append(row(check_id, roll, "booth", ac, part, n, c, base, p, q, rz,
                       S.flag(c, n, base, q=q, rz=rz, min_count=min_count, ratio=ratio), ex, cf, variant))
    for ac, part, n in sizes:
        if n < MIN_BOOTH:
            c, ex, cf = counts.get((ac, part), (0, 0, None))
            out.append(row(check_id, roll, "booth_untested", ac, part, n, c, base, excl=ex, conf=cf, variant=variant))
    return out


def _has_text(con, roll):
    return roll != TEXT_ROLL and con.execute("SELECT count(*) > 0 FROM people WHERE roll = ?", [TEXT_ROLL]).fetchone()[0]


def a1_duplicate_epic(con, roll, min_count=3):
    """A1: an EPIC with more than one elector record in one roll; each extra record is classed by where it sits
    relative to the first (same booth & serial / same booth / same AC / other AC) and whether it is the same person
    (calibrated name/relation similarity, same sex, age within 1) or a collision of two people."""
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
                         AND r.g = f.g AND abs(r.age - f.age) <= 1 THEN 'same_person' ELSE 'collision' END AS ident,
               {'r.epic IN (SELECT epic FROM t)' if text else 'NULL'} AS in_text
        FROM r JOIN r f ON f.epic = r.epic AND f.rn = 1""")
    counts = {(ac, part): (c, ex, cf) for ac, part, c, ex, cf in con.execute(f"""
        SELECT ac, part, count(*), count(*) FILTER (WHERE NOT anyfl),
               {'count(*) FILTER (WHERE in_text)' if text else 'NULL'} FROM a1 GROUP BY ac, part""").fetchall()}
    rows = booth_rows(con, "A1", roll, counts, min_count)
    for cls, ident, c, ex in con.execute("""SELECT cls, ident, count(*), count(*) FILTER (WHERE NOT anyfl) FROM a1
                                            WHERE rn > 1 GROUP BY ALL ORDER BY ALL""").fetchall():
        rows.append(row("A1", roll, f"roll:{cls}:{ident}", count=c, excl=ex))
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
        counts = {(ac, part): (c, ex, None) for ac, part, c, ex in con.execute(f"""
            SELECT ac, part, count(*) FILTER (WHERE {cond}), count(*) FILTER (WHERE {cond} AND NOT fl_epic)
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
