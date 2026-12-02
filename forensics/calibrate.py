"""T2b: calibrate the name-similarity threshold before any check runs (plan P8, AG2-P-08).

True matches = the same EPIC in an un-hinted OCR roll (R25F, j5r4) and the exact 2027 text, same sex, age progressed by
the qualifying-date gap. The threshold is the 1st percentile of their similarity (keeps 99 % of true matches). The
false-match rate is measured on each record's neighbour (the next serial in the same 2027 booth: a different person).
"""
import math
import random

SIM = "(1 - levenshtein({x}, {y}) / greatest(length({x}), length({y}), 1))"


def sim_sql(x, y):
    return SIM.format(x=x, y=y)


def percentile(xs, pct):
    s = sorted(xs)
    return s[max(0, math.ceil(pct / 100 * len(s)) - 1)]


def ac_sample(seed, k, acs=range(1, 71)):
    return sorted(random.Random(seed).sample(list(acs), k))


def calibrate(con, roll_a, roll_b, dyears, pct=1):
    lo, hi = math.floor(dyears), math.ceil(dyears)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE cal_b AS
        SELECT *, lead(name) OVER w AS nb_name, lead(rel) OVER w AS nb_rel, lead(epic) OVER w AS nb_epic
        FROM people WHERE roll = '{roll_b}' WINDOW w AS (PARTITION BY ac, part ORDER BY serial)""")
    rows = con.execute(f"""
        SELECT {sim_sql('A.name', 'B.name')}, {sim_sql('A.rel', 'B.rel')},
               CASE WHEN B.nb_epic IS NOT NULL AND B.nb_epic <> A.epic THEN {sim_sql('A.name', 'B.nb_name')} END,
               CASE WHEN B.nb_epic IS NOT NULL AND B.nb_epic <> A.epic THEN {sim_sql('A.rel', 'B.nb_rel')} END
        FROM people A JOIN cal_b B USING (epic)
        WHERE A.roll = '{roll_a}' AND A.mark NOT LIKE 'deleted:%' AND A.g IN ('M', 'F') AND A.g = B.g
          AND A.name <> '' AND B.name <> '' AND A.age IS NOT NULL AND B.age IS NOT NULL
          AND B.age - A.age BETWEEN {lo} AND {hi}""").fetchall()
    if not rows:
        return {"pairs": 0}
    name_t = percentile([r[0] for r in rows], pct)
    rel_t = percentile([r[1] for r in rows], pct)
    nb = [r for r in rows if r[2] is not None]
    fm = sum(1 for r in nb if r[2] >= name_t and r[3] >= rel_t)
    return {"pairs": len(rows), "name_p1": name_t, "rel_p1": rel_t, "neighbour_pairs": len(nb),
            "false_match_rate": fm / len(nb) if nb else None,
            "name_share_below_0_85": sum(r[0] < 0.85 for r in rows) / len(rows)}
