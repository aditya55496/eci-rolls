"""T5: family and relation checks C12-C16 (plan P3.C). Matches are made only inside one house of one booth of one
roll. Name-based matches carry the exact house-shuffle control (CC2-M-02): the anomalous pairs found anywhere in
the booth x the chance that two given records share a house after a random shuffle of the booth's house keys."""
from forensics import people as P
from forensics import stats as S
from forensics.calibrate import sim_sql
from forensics.checks_identity import CONTROL_FLOOR, MIN_BOOTH, CheckOut, a3_house_expectation, booth_rows, row

EL = P.elector_filter("a")


def _controlled(con, check_id, roll, obs, anyhouse, variant, min_count=3, ratio=3.0):
    """Booth rows for a name-matched check: observed (same house) vs the exact house-shuffle expectation."""
    sizes = {(ac, part): n for ac, part, n in con.execute(f"""SELECT ac, part, count(*) FROM people
        WHERE roll = '{roll}' AND {EL} GROUP BY ac, part""").fetchall()}
    hc = {}
    for ac, part, h, c in con.execute(f"""SELECT ac, part, house, count(*) FROM people WHERE roll = '{roll}' AND {EL}
                                          AND NOT house_placeholder GROUP BY ALL""").fetchall():
        hc.setdefault((ac, part), {})[h] = c
    tested = [k for k in sorted(sizes) if sizes[k] >= MIN_BOOTH]
    exp = [max(a3_house_expectation(anyhouse.get(k, 0), hc.get(k, {}), sizes[k]), CONTROL_FLOOR) for k in tested]
    ps = [S.poisson_sf(obs.get(k, (0, 0))[0], e) for k, e in zip(tested, exp)]
    qs = S.bh(ps) if ps else []
    out = []
    for k, e, p, q in zip(tested, exp, ps, qs):
        c, al = obs.get(k, (0, 0))
        r = row(check_id, roll, "booth", k[0], k[1], sizes[k], c, None, p, q, None,
                c >= min_count and c >= ratio * e and q < 0.01, al, None, variant)
        r["expected"], r["ratio"] = e, c / e
        out.append(r)
    return out


def _pairs(con, roll, child_cond, match_sex):
    """Candidate (record, named relative) pairs inside one booth: the record's relation name equals the relative's
    name. Columns: same_house (non-placeholder), unique (the only such relative in that house), ages, flags."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE fam AS
        WITH e AS (SELECT * FROM people WHERE roll = '{roll}' AND {EL})
        SELECT c.ac, c.part, c.page, c.serial, c.epic, c.g AS cg, c.age AS cage, p.age AS page_, p.g AS pg,
               (c.house = p.house AND NOT c.house_placeholder) AS same_house,
               (c.fl_age OR p.fl_age OR c.fl_rel OR p.fl_name OR c.fl_rtype OR c.fl_gender OR p.fl_gender) AS fl
        FROM e c JOIN e p ON c.ac = p.ac AND c.part = p.part AND c.rel = p.name AND p.epic <> c.epic
        WHERE {child_cond} AND {match_sex} AND c.rel <> '' AND c.age IS NOT NULL AND p.age IS NOT NULL""")
    con.execute("""CREATE OR REPLACE TEMP TABLE fam AS SELECT *,
        count(*) FILTER (WHERE same_house) OVER (PARTITION BY ac, part, epic) AS n_same FROM fam""")


def _obs_any(con, cond):
    obs = {(ac, part): (c, al) for ac, part, c, al in con.execute(f"""
        SELECT ac, part, count(*) FILTER (WHERE NOT fl), count(*) FROM fam
        WHERE same_house AND n_same = 1 AND {cond} GROUP BY ac, part""").fetchall()}
    anyh = dict(((ac, part), c) for ac, part, c in con.execute(f"""
        SELECT ac, part, count(*) FILTER (WHERE NOT fl) FROM fam WHERE {cond} GROUP BY ac, part""").fetchall())
    return obs, anyh


def c12_parent_child(con, roll):
    """C12: a child (listed with a father's or mother's name) whose named parent is the only elector of that sex
    with that name in the same house: parent younger than the child; less than 12/15/18 years older; more than
    55/60/65 years older."""
    _pairs(con, roll, "c.rtype IN ('F', 'M')", "((c.rtype = 'F' AND p.g = 'M') OR (c.rtype = 'M' AND p.g = 'F'))")
    rows = []
    variants = [("younger", "page_ < cage")] + [(f"gap_{g}", f"page_ >= cage AND page_ - cage < {g}") for g in (12, 15, 18)] \
        + [(f"old_{o}", f"page_ - cage > {o}") for o in (55, 60, 65)]
    for v, cond in variants:
        obs, anyh = _obs_any(con, cond)
        rows += _controlled(con, "C12", roll, obs, anyh, v)
    ex = _ex(con, "C12", roll, "same_house AND n_same = 1 AND NOT fl AND (page_ < cage OR page_ - cage < 15 OR page_ - cage > 60)")
    return CheckOut(rows, ex)


def c13_spouses(con, roll):
    """C13: (i) a woman listed with a husband's name, aged under 18; (ii) her husband = the only man with that name in
    her house: husband older by more than 25/30/35, or wife older by more than 10/15/20 (house-shuffle control);
    (iii) the only person in her house with her husband's name is recorded female."""
    rows = []
    rows += booth_rows(con, "C13", roll, _counts(con, roll, "rtype = 'H' AND g = 'F' AND age < 18",
                                                "fl_age OR fl_rtype OR fl_gender"), 3, "wife_under18")
    _pairs(con, roll, "c.rtype = 'H' AND c.g = 'F'", "p.g = 'M'")
    for x in (25, 30, 35):
        obs, anyh = _obs_any(con, f"page_ - cage > {x}")
        rows += _controlled(con, "C13", roll, obs, anyh, f"husband_older_{x}")
    for x in (10, 15, 20):
        obs, anyh = _obs_any(con, f"cage - page_ > {x}")
        rows += _controlled(con, "C13", roll, obs, anyh, f"wife_older_{x}")
    ex = _ex(con, "C13", roll, "same_house AND n_same = 1 AND NOT fl AND (page_ - cage > 30 OR cage - page_ > 15)")
    _pairs(con, roll, "c.rtype = 'H' AND c.g = 'F'", "TRUE")
    counts = {(ac, part): (c, al, None) for ac, part, c, al in con.execute("""
        SELECT ac, part, count(*) FILTER (WHERE NOT fl), count(*) FROM fam
        WHERE same_house AND n_same = 1 AND pg = 'F' GROUP BY ac, part""").fetchall()}
    rows += booth_rows(con, "C13", roll, counts, 3, "husband_recorded_female")
    return CheckOut(rows, ex)


def _counts(con, roll, cond, flagged):
    return {(ac, part): (c, al, None) for ac, part, c, al in con.execute(f"""
        SELECT ac, part, count(*) FILTER (WHERE {cond} AND NOT ({flagged})), count(*) FILTER (WHERE {cond})
        FROM people WHERE roll = '{roll}' AND {EL} GROUP BY ac, part""").fetchall()}


def c14_relation_gender(con, roll):
    """C14: (i) a man listed with a husband's name; (ii) the relative's name is the elector's own (similarity >= 0.95)."""
    rows = booth_rows(con, "C14", roll, _counts(con, roll, "g = 'M' AND rtype = 'H'", "fl_gender OR fl_rtype"), 3,
                      "man_with_husband")
    rows += booth_rows(con, "C14", roll, _counts(con, roll, f"name <> '' AND {sim_sql('name', 'rel')} >= 0.95",
                                                 "fl_name OR fl_rel"), 3, "self_reference")
    return CheckOut(rows, [])


def c15_relation_change(con, a, b):
    """C15: the same EPIC's relative's name changes between rolls a and b (same relation type, similarity < 0.6;
    0.5 and 0.7 as variants). A woman whose father's name becomes a husband's name is counted apart (marriage)."""
    scope = f"{a}->{b}"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE c15 AS
        SELECT A.ac, A.part, A.page, A.serial, A.epic, A.rtype AS ra, B.rtype AS rb, A.g,
               {sim_sql('A.rel', 'B.rel')} AS s, (A.fl_rel OR B.fl_rel OR A.fl_rtype OR B.fl_rtype) AS fl
        FROM (SELECT * FROM people WHERE roll = '{a}' AND {EL}) A
        JOIN (SELECT * FROM people WHERE roll = '{b}' AND {EL}) B USING (epic) WHERE A.rel <> '' AND B.rel <> ''""")
    rows = []
    for v, cond in (("primary", "ra = rb AND s < 0.6"), ("sim_0.5", "ra = rb AND s < 0.5"),
                    ("sim_0.7", "ra = rb AND s < 0.7"), ("f_to_h_women", "g = 'F' AND ra = 'F' AND rb = 'H'")):
        counts = {(ac, part): (c, al, None) for ac, part, c, al in con.execute(f"""
            SELECT ac, part, count(*) FILTER (WHERE {cond} AND NOT fl), count(*) FILTER (WHERE {cond})
            FROM c15 GROUP BY ac, part""").fetchall()}
        for r in booth_rows(con, "C15", a, counts, 5, v):
            r["scope"] = scope
            if v == "f_to_h_women":
                r["flag"] = False          # benign by definition: reported, never flagged
            rows.append(r)
    return CheckOut(rows, [])


def c16_households(con, roll):
    """C16: within a house, records sharing one father's name: more than 8/12/16 such "children", or children whose
    ages span more than 35/40/45 years. Houses counted per booth. Reported without a flag in v1: its house-shuffle
    control is not built yet (stated in the plan's change log)."""
    rows = []
    con.execute(f"""CREATE OR REPLACE TEMP TABLE c16 AS
        SELECT ac, part, house, rel, count(*) AS n, max(age) - min(age) AS span FROM people
        WHERE roll = '{roll}' AND {EL} AND rtype = 'F' AND rel <> '' AND NOT house_placeholder AND age IS NOT NULL
          AND NOT fl_rel AND NOT fl_age GROUP BY ALL""")
    for v, cond in [(f"children_{k}", f"n > {k}") for k in (8, 12, 16)] + \
                   [(f"span_{s}", f"n >= 2 AND span > {s}") for s in (35, 40, 45)]:
        for ac, part, c in con.execute(f"SELECT ac, part, count(*) FROM c16 WHERE {cond} GROUP BY ac, part").fetchall():
            rows.append(row("C16", roll, "booth", ac, part, None, c, None, variant=v))
    return CheckOut(rows, [])


def _ex(con, check_id, roll, cond):
    return [{"check_id": check_id, "scope": roll, "roll": roll, "ac": ac, "part": part, "page": page, "serial_no": s,
             "epic": e, "detail": {"child_age": ca, "relative_age": pa}}
            for ac, part, page, s, e, ca, pa in con.execute(f"""SELECT ac, part, page, serial, epic, cage, page_
                FROM fam WHERE {cond} ORDER BY 1, 2, 4""").fetchall()]
