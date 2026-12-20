#!/usr/bin/env python3
"""State-wide deep analysis of the OCR'd rolls (DuckDB, in memory). Runs after the per-AC analysis, over every AC
that has parquet. Reads parquet/<state>/<roll id>/ac_<ac>/data.parquet (bucket, via hub signed links) and writes to
analysis/<state>/deep/ (+ Drive by the archive stage):

  steps.csv            per step (GE 2024 -> 2025 DR -> 2025 FIR -> 2026 DR -> 2026 FIR -> 2027 DR; 2027 is the exact
                       text layer, not OCR): base, removed state-wide, transferred (gone from one AC, present in
                       another), added
  ac_steps.csv         per AC and step: base, deleted from the AC, of which transferred / removed state-wide, rate,
                       z of the removal rate across ACs, female share removed vs base (binomial z, Benjamini-Hochberg q);
                       additions: new EPICs, transferred in, female share of the new, rate and its z
  booth_steps.csv      per booth of the older roll (>= 50 electors): removal rate, z vs the state, flag
  booth_additions.csv  per booth of the newer roll: new EPICs, rate, z vs the state, flag (mass additions)
  booth_radar.csv      per roll and booth: women per 1000 men (flag < 700 / > 1300), aged 100+ (Poisson vs the roll's
                       state rate, BH q, flag), under 18, houses with > 25 electors and the largest house
  congested_houses.csv every house number with > 25 electors (placeholders excluded) and its distinct relation names
  dup_candidates.csv   per AC: same name + relation name + gender + age band, different EPICs
  dup_cross_ac.csv     per roll: the same person-like record under different EPICs in different ACs
  dup_epics_cross_ac.csv  EPICs present in more than one AC of the same roll
  ocr_vs_2027.csv      per AC: the last OCR roll vs the 2027 text layer by EPIC (name exact, age within 1, gender)
  REPORT.md            the strongest findings, each with its numbers and a confidence tag
Draft -> final steps: ECI's final-roll PDFs carry the draft's electors plus additions; deletions decided between draft
and final are published in the supplement (not OCR'd, as in s1d-labs), so they surface in the next step instead.
Private: removed_epics.parquet (EPIC, AC, part, step) for manual checking. Aggregates only in the CSVs and the report.

Confidence: deletions are measured against OCR'd rolls (s1d-labs gold: v4a 98.74 % records; j5r4 GE EPIC 100 %);
'transferred' needs the other AC to be loaded, so partial runs undercount transfers. Booth (part) numbers change
between years: booth results compare a part with itself only inside one year.
"""
import io
import math
import os
import sys
import tempfile

import duckdb

import hubloop
import registry as R

ANALYSIS_PROJECT = os.environ.get("SCRAPE_POOL_PROJECT", "eci-s28-analysis")
MIN_BOOTH = 50


def bh(pvals):
    """Benjamini-Hochberg q-values, same order as pvals."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q, prev = [0.0] * n, 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, pvals[i] * n / rank)
        q[i] = prev
    return q


def to_arrow(con, sql):
    """An Arrow table from a query, across DuckDB versions (arrow / fetch_arrow_table / to_arrow_table)."""
    rel = con.sql(sql)
    for m in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        if hasattr(rel, m):
            t = getattr(rel, m)()
            return t.read_all() if hasattr(t, "read_all") else t
    raise RuntimeError("no Arrow export in this DuckDB")


def p_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2))


TEXT_COLS = ("part", "section_no", "epic", "name", "relation_name", "relation_label", "age", "gender", "house_no")
PLACEHOLDER_HOUSE = ("", "0", "00", "000", "-", ".", "nan", "none", "null", "na")
CONGESTION = 25


def text_to_parquet(blob, path):
    """The exact 2027 text layer (ssrtext jsonl.gz) as a parquet shaped like the OCR rolls', so it joins the step chain."""
    import gzip
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = []
    for line in gzip.decompress(blob).decode().splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({c: (None if r.get(c) is None else str(r.get(c))) for c in TEXT_COLS})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema([(c, pa.string()) for c in TEXT_COLS])), path)


def _fetch(hub, project, keys, tmp, convert=None):
    got = 0
    for i in range(0, len(keys), 500):
        links = hub.read_urls(project, keys[i:i + 500])
        for k, url in links.items():
            try:
                b = _get(url, k)
            except FileNotFoundError:
                continue
            if convert:
                convert(k, b)
            else:
                path = os.path.join(tmp, k.split("/parquet/", 1)[1])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").write(b)
            got += 1
    return got


def load(hub, state, tmp):
    """Download every AC parquet of every OCR'd roll, plus the hint roll's exact text layer (2027) converted to the same
    shape; returns the roll ids in year order and how many files arrived."""
    P = R.projects(state)
    st = R.state(state)
    rolls = R.year_order([R.roll_id(state, r) for r in st["ocr_rolls"]] +
                         [R.roll_id(state, r) for g in R.ocr_groups(state).values() for r in g])
    keys = [f"{P['parquet']}/parquet/{state}/{rid}/ac_{ac}/data.parquet" for rid in rolls for ac in st["acs"]]
    got = _fetch(hub, P["parquet"], keys, tmp)
    if st.get("hint_roll"):
        tid = R.roll_id(state, st["hint_roll"])

        def conv(k, b):
            ac = k.rsplit("/", 1)[1].split(".")[0]
            text_to_parquet(b, os.path.join(tmp, state, tid, f"ac_{ac}", "data.parquet"))
        got += _fetch(hub, P["text"], [f"{P['text']}/text/{tid}/{ac}.jsonl.gz" for ac in st["acs"]], tmp, conv)
        rolls = R.year_order(rolls + [tid])
    sup = [R.roll_id(state, r) for r in R.all_rolls(state) if "SUPP" in r.upper()]
    if sup:
        def conv_s(k, b):
            rel = k.split("/parquet/", 1)[1]
            path = os.path.join(tmp, "supplements", rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").write(b)
        got += _fetch(hub, P["parquet"], [f"{P['parquet']}/parquet/{state}/{rid}/ac_{ac}/data.parquet"
                                          for rid in sup for ac in st["acs"]], tmp, conv_s)
    return rolls, got


def hash_rule_applies(hash_n, hash_gone, base_n, base_gone, margin=0.10):
    """'#' boxes of a roll are treated as hidden deletions only if they vanish from the next roll far more often than
    unmarked electors do (2026-12-02: 2026 SIR final 35.1 % vs 0.03 % -> yes; 2025 final 7.7 % vs 18.2 % and 2024 GE
    0.8 % vs 1.2 % -> no, those '#' are corrections and their vanishing is ordinary turnover)."""
    if not hash_n or not base_n:
        return False
    return hash_gone / hash_n - base_gone / base_n > margin


def ac_flag(rate, z):
    """An AC stands out only with substance: |z| >= 2 AND at least 1 % removed (a draft->final step has almost no
    spread, so 0.17 % scored z 8 on the full S28 run)."""
    return abs(z) >= 2 and rate >= 0.01


def near_gap(excluded, step, ac, part, width=2):
    """A note when a flagged booth sits next to a booth left out for a missing PDF in the same step (booth numbers can
    shift by one between rolls, so the missing booth's electors can surface next door as 'new' or 'removed')."""
    for s, a, p, miss in excluded:
        if s == step and int(a) == int(ac) and abs(int(p) - int(part)) <= width:
            return f" [next to booth {p}, whose PDF is missing in {miss}: probably those electors, not a real change]"
    return ""


def women_line(r):
    """One ac_steps row -> the report line for the female share of removals, with the female share of additions beside
    it: the marriage-migration test (women removed here should reappear as additions elsewhere)."""
    added = f"{r[14]:.1%}" if r[14] != "" else "n/a"
    return (f"- {r[0]} AC {r[1]}: women {r[8]:.1%} of removed vs {r[9]:.1%} of electors (z {r[10]}, q {r[11]:.2g}); "
            f"women {added} of additions [Confirmed statistic; cause Unknown]")


def poisson_sf(k, lam):
    """P(X >= k) for X ~ Poisson(lam)."""
    if k <= 0:
        return 1.0
    term = math.exp(-lam)
    cdf = term
    for i in range(1, k):
        term *= lam / i
        cdf += term
    return max(0.0, 1.0 - cdf)


def _get(url, key, attempts=5, pause=5.0):
    """GET a signed link with retries: one broken connection among ~500 downloads must not fail a 20-minute state-wide
    run (2026-12-01 23:30 UTC: ChunkedEncodingError / Broken pipe killed the full S28 run). 404 is final."""
    import time
    import requests
    for i in range(attempts):
        try:
            r = requests.get(url, timeout=300)
            if r.status_code == 404:
                raise FileNotFoundError(key)
            r.raise_for_status()
            return r.content
        except FileNotFoundError:
            raise
        except Exception:  # noqa: BLE001  (connection resets, chunked-encoding breaks, 5xx)
            if i == attempts - 1:
                raise
            time.sleep(pause * (i + 1))


def run(state, tmp, out):
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    root = os.path.join(tmp, state)
    have = {d[0] for d in con.execute(f"SELECT * FROM read_parquet('{root}/*/*/data.parquet', union_by_name=true) LIMIT 0").description}
    parts_ = (["CAST(section_no AS VARCHAR)"] if "section_no" in have else []) + \
             ([r"regexp_extract(CAST(section AS VARCHAR), '^\s*([0-9]+)', 1)"] if "section" in have else [])
    sec_expr = "coalesce(" + ", ".join(parts_ + ["''"]) + ")"
    con.execute(f"""
      CREATE TABLE v AS
      SELECT regexp_extract(filename, '/{state}/([^/]+)/', 1) AS roll,
             CAST(regexp_extract(filename, 'ac_([0-9]+)', 1) AS INT) AS ac,
             TRY_CAST(part AS INT) AS part, upper(trim(CAST(epic AS VARCHAR))) AS epic,
             trim(CAST(name AS VARCHAR)) AS name, trim(CAST(relation_name AS VARCHAR)) AS rel,
             TRY_CAST(age AS INT) AS age, lower(trim(CAST(house_no AS VARCHAR))) AS house,
             -- a house is (booth, section, house number): small house numbers repeat across a booth's sections
             -- (2026-12-02, AG1's kin2027 audit: 4 of 5 'namesake' hits were different families in different sections)
             {sec_expr} AS sec,
             CASE WHEN CAST(relation_label AS VARCHAR) LIKE '%पिता%' THEN 'F'
                  WHEN CAST(relation_label AS VARCHAR) LIKE '%पति%' THEN 'H'
                  WHEN CAST(relation_label AS VARCHAR) LIKE '%माता%' THEN 'M' ELSE 'O' END AS rtype,
             coalesce(CAST(flags AS VARCHAR), '') AS fl,
             coalesce(CAST(code AS VARCHAR), '') AS mark, coalesce(TRY_CAST(code_ink AS BOOLEAN), false) AS ink,
             CASE WHEN CAST(gender AS VARCHAR) LIKE '%पुरुष%' OR CAST(gender AS VARCHAR) LIKE '%ਪੁਰਸ਼%' OR upper(CAST(gender AS VARCHAR)) IN ('M','MALE') THEN 'M'
                  WHEN CAST(gender AS VARCHAR) LIKE '%महिला%' OR CAST(gender AS VARCHAR) LIKE '%ਇਸਤਰੀ%' OR upper(CAST(gender AS VARCHAR)) IN ('F','FEMALE') THEN 'F'
                  WHEN CAST(gender AS VARCHAR) LIKE '%तृतीय%' OR CAST(gender AS VARCHAR) LIKE '%ਤੀਜਾ%' THEN 'T' ELSE '?' END AS g
      FROM read_parquet('{root}/*/*/data.parquet', filename=true, union_by_name=true)
      WHERE coalesce(TRY_CAST(not_voter_box AS BOOLEAN), false) = false
    """)
    con.execute("DELETE FROM v WHERE epic IS NULL OR epic = ''")
    # ECI stamps a code in coloured ink in the box of an elector deleted in that roll (S shifted, E expired, R repeated,
    # Q, and '5' = an S misread). 2026-12-02: the 2026 SIR final carried 82,303 such boxes; ignoring them put ECI's
    # 104,708 draft->final deletions into the next step. They are not electors of that roll: count them, then drop them.
    # '#' is an inked mark the OCR could not read as a letter: about a third vanish later, so it is reported, not dropped.
    marked = con.execute("""
        SELECT roll, ac, 'deleted:' || substr(mark, 1, 1) AS m, count(*)
        FROM v WHERE ink AND substr(mark, 1, 1) IN ('S', 'E', 'R', 'Q', '5') GROUP BY ALL ORDER BY roll, ac, m""").fetchall()
    # booths as printed (marked boxes included): a booth whose every elector is stamped deleted is a real mass deletion,
    # not a missing PDF (2026-12-02: AC 22 part 135, all 131 stamped S in the 2025 final, was hidden as 'missing')
    con.execute("CREATE TABLE parts_all AS SELECT DISTINCT roll, ac, part FROM v WHERE part IS NOT NULL")
    con.execute("DELETE FROM v WHERE ink AND substr(mark, 1, 1) IN ('S', 'E', 'R', 'Q', '5')")
    # '#' marks: ECI's booth summaries show a '#' box is either a correction ('B' on the summary page) or a deletion the OCR
    # could not read (2026-12-02: ECI_III - ours_III == '#' - B in 10/10 booths; state-wide 22,377 '#' boxes gone from
    # 2027 vs 22,405 predicted). A '#' box whose EPIC is absent from the NEXT roll state-wide is counted as deleted here.
    order = R.year_order([r[0] for r in con.execute("SELECT DISTINCT roll FROM v").fetchall()])
    hash_rule = []
    for i, r_ in enumerate(order[:-1]):
        nx = order[i + 1]
        hn, hg, bn, bg = con.execute(f"""
            SELECT count(*) FILTER (WHERE ink AND mark LIKE '#%'),
                   count(*) FILTER (WHERE ink AND mark LIKE '#%' AND epic NOT IN (SELECT epic FROM v WHERE roll = '{nx}')),
                   count(*) FILTER (WHERE NOT (ink AND mark LIKE '#%')),
                   count(*) FILTER (WHERE NOT (ink AND mark LIKE '#%') AND epic NOT IN (SELECT epic FROM v WHERE roll = '{nx}'))
            FROM v WHERE roll = '{r_}'""").fetchone()
        applies = hash_rule_applies(hn, hg, bn, bg)
        hash_rule.append((r_, nx, hn, hg, bn, bg, applies))
        if not applies:
            continue
        cond = f"roll = '{r_}' AND ink AND mark LIKE '#%' AND epic NOT IN (SELECT epic FROM v WHERE roll = '{nx}')"
        marked += [(r_, a_, "deleted:#gone", n_) for a_, n_ in
                   con.execute(f"SELECT ac, count(*) FROM v WHERE {cond} GROUP BY ac ORDER BY ac").fetchall()]
        con.execute(f"DELETE FROM v WHERE {cond}")
    marked += con.execute("""SELECT roll, ac, 'unclear:' || mark, count(*) FROM v WHERE ink AND mark <> ''
                             GROUP BY ALL ORDER BY roll, ac""").fetchall()
    marked.sort(key=lambda r: (r[0], r[1], r[2]))
    rolls = [r[0] for r in con.execute("SELECT DISTINCT roll FROM v").fetchall()]
    rolls = R.year_order(rolls)
    acs = sorted(r[0] for r in con.execute("SELECT DISTINCT ac FROM v").fetchall())
    lines = [f"# {state} deep analysis", "", f"ACs with data: {len(acs)}; rolls: {', '.join(rolls)}", ""]

    step_rows, ac_rows, booth_rows, removed_parts, add_rows, excluded, irr_ex = [], [], [], [], [], [], []
    for a, b in zip(rolls, rolls[1:]):
        step = f"{a}->{b}"
        con.execute(f"CREATE OR REPLACE TEMP TABLE A AS SELECT * FROM v WHERE roll='{a}'")
        con.execute(f"CREATE OR REPLACE TEMP TABLE B AS SELECT * FROM v WHERE roll='{b}'")
        # a booth absent from one roll but inside that roll's booth-number range is a missing PDF (ECI never published
        # it / its server failed), not a mass removal or addition: leave it out of this step on both sides and list it.
        # Booths above a roll's last number are later booths and stay in (their voters are real additions/transfers).
        con.execute(f"""CREATE OR REPLACE TEMP TABLE gaps AS
            WITH pa AS (SELECT ac, part FROM parts_all WHERE roll = '{a}'),
                 pb AS (SELECT ac, part FROM parts_all WHERE roll = '{b}'),
                 ma AS (SELECT ac, max(part) AS m FROM pa GROUP BY ac),
                 mb AS (SELECT ac, max(part) AS m FROM pb GROUP BY ac)
            SELECT pb.ac, pb.part, '{a}' AS missing_in FROM pb JOIN ma USING (ac)
              WHERE pb.part <= ma.m AND NOT EXISTS (SELECT 1 FROM pa WHERE pa.ac = pb.ac AND pa.part = pb.part)
            UNION ALL
            SELECT pa.ac, pa.part, '{b}' FROM pa JOIN mb USING (ac)
              WHERE pa.part <= mb.m AND NOT EXISTS (SELECT 1 FROM pb WHERE pb.ac = pa.ac AND pb.part = pa.part)""")
        excluded += [(step,) + tuple(r) for r in con.execute("SELECT ac, part, missing_in FROM gaps ORDER BY ac, part").fetchall()]
        con.execute("DELETE FROM A WHERE EXISTS (SELECT 1 FROM gaps g WHERE g.ac = A.ac AND g.part = A.part)")
        con.execute("DELETE FROM B WHERE EXISTS (SELECT 1 FROM gaps g WHERE g.ac = B.ac AND g.part = B.part)")
        # only ACs present in both rolls count, so a partial run does not inflate removals
        con.execute("CREATE OR REPLACE TEMP TABLE both_acs AS SELECT DISTINCT ac FROM A INTERSECT SELECT DISTINCT ac FROM B")
        con.execute("""CREATE OR REPLACE TEMP TABLE gone AS
            SELECT A.* FROM A JOIN both_acs USING (ac)
            WHERE NOT EXISTS (SELECT 1 FROM B WHERE B.epic = A.epic AND B.ac = A.ac)""")
        con.execute("""CREATE OR REPLACE TEMP TABLE gone2 AS
            SELECT gone.*, EXISTS (SELECT 1 FROM B WHERE B.epic = gone.epic) AS transferred FROM gone""")
        base, removed, transferred = con.execute("""SELECT (SELECT count(*) FROM A JOIN both_acs USING (ac)),
            count(*) FILTER (WHERE NOT transferred), count(*) FILTER (WHERE transferred) FROM gone2""").fetchone()
        added = con.execute("""SELECT count(*) FROM B JOIN both_acs USING (ac)
            WHERE NOT EXISTS (SELECT 1 FROM A WHERE A.epic = B.epic)""").fetchone()[0]
        step_rows.append((step, base, removed, transferred, added, round(removed / max(1, base), 5)))
        # additions: in B's AC but not in A's same AC; "moved_in" = the EPIC was in A in another AC (a transfer in)
        con.execute("""CREATE OR REPLACE TEMP TABLE arrived AS
            SELECT B.*, EXISTS (SELECT 1 FROM A WHERE A.epic = B.epic) AS moved_in FROM B JOIN both_acs USING (ac)
            WHERE NOT EXISTS (SELECT 1 FROM A WHERE A.epic = B.epic AND A.ac = B.ac)""")
        adds = {r[0]: r[1:] for r in con.execute("""
            SELECT ac, count(*) FILTER (WHERE NOT moved_in), count(*) FILTER (WHERE moved_in),
                   count(*) FILTER (WHERE NOT moved_in AND g = 'F') FROM arrived GROUP BY ac""").fetchall()}
        bsize = dict(con.execute("SELECT ac, count(*) FROM B JOIN both_acs USING (ac) GROUP BY ac").fetchall())
        for ac, part, n, new_n in con.execute("""
            SELECT B.ac, B.part, count(*), count(arrived.epic) FILTER (WHERE NOT arrived.moved_in)
            FROM B JOIN both_acs USING (ac)
            LEFT JOIN arrived ON arrived.epic = B.epic AND arrived.ac = B.ac AND arrived.part IS NOT DISTINCT FROM B.part
            GROUP BY B.ac, B.part HAVING count(*) >= ?""", [MIN_BOOTH]).fetchall():
            add_rows.append((step, ac, part, n, new_n, round(new_n / n, 4)))
        # the same EPIC in both rolls: an age change far from the years between them, or a gender flip (OCR caveat)
        gap_y = int(b.split("-")[1]) - int(a.split("-")[1])
        # a field the OCR itself flagged as uncertain is not evidence (2026-12-02: 279 of 283 'age jumps' in AC 45
        # part 53 were OCR-flagged 2026 ages, many misread as 36, while 2025 and the exact 2027 text agreed)
        for chk, cond in (("age_change_off_by_5plus", f"abs((B.age - A.age) - {gap_y}) >= 5 "
                                                      "AND A.fl NOT LIKE '%age%' AND B.fl NOT LIKE '%age%'"),
                          ("gender_flip", "A.g IN ('M','F') AND B.g IN ('M','F') AND A.g <> B.g "
                                          "AND A.fl NOT LIKE '%gender%' AND B.fl NOT LIKE '%gender%'")):
            irr_ex.append(to_arrow(con, f"""SELECT '{step}' AS scope, '{chk}' AS check, B.ac, B.part, B.epic,
                A.age AS age_before, B.age AS age_after, A.g AS g_before, B.g AS g_after
                FROM A JOIN B USING (epic) WHERE A.age IS NOT NULL AND B.age IS NOT NULL AND {cond}"""))
        per = con.execute("""
            SELECT A.ac, count(*) AS base,
                   count(gone2.epic) FILTER (WHERE NOT gone2.transferred) AS removed,
                   count(gone2.epic) FILTER (WHERE gone2.transferred) AS transferred,
                   count(*) FILTER (WHERE A.g='F') AS base_f,
                   count(gone2.epic) FILTER (WHERE NOT gone2.transferred AND gone2.g='F') AS removed_f
            FROM A JOIN both_acs USING (ac)
            LEFT JOIN gone2 ON gone2.epic = A.epic AND gone2.ac = A.ac AND gone2.part IS NOT DISTINCT FROM A.part
            GROUP BY A.ac ORDER BY A.ac""").fetchall()
        rates = [r[2] / max(1, r[1]) for r in per]
        mu = sum(rates) / max(1, len(rates))
        sd = math.sqrt(sum((x - mu) ** 2 for x in rates) / max(1, len(rates) - 1)) or 1e-9
        zs, ps = [], []
        for ac, base_n, rem, tr, base_f, rem_f in per:
            p0 = base_f / max(1, base_n)
            se = math.sqrt(max(p0 * (1 - p0) / max(1, rem), 1e-12))
            zf = ((rem_f / rem) - p0) / se if rem else 0.0
            zs.append(zf)
            ps.append(p_two_sided(zf) if rem else 1.0)
        qs = bh(ps) if ps else []
        arates = [adds.get(r[0], (0, 0, 0))[0] / max(1, bsize.get(r[0], 0)) for r in per]
        amu = sum(arates) / max(1, len(arates))
        asd = math.sqrt(sum((x - amu) ** 2 for x in arates) / max(1, len(arates) - 1)) or 1e-9
        for (ac, base_n, rem, tr, base_f, rem_f), rate, zf, q, arate in zip(per, rates, zs, qs, arates):
            new_n, in_n, new_f = adds.get(ac, (0, 0, 0))
            ac_rows.append((step, ac, base_n, rem + tr, tr, rem, round(rate, 5), round((rate - mu) / sd, 2),
                            round(rem_f / max(1, rem), 4), round(base_f / max(1, base_n), 4), round(zf, 2), round(q, 5),
                            new_n, in_n, round(new_f / new_n, 4) if new_n else "", round(arate, 5),
                            round((arate - amu) / asd, 2)))
        if True:   # a booth of the OLDER roll compared with itself: what share of its voters is gone in the next roll
            for ac, part, n, rem in con.execute("""
                SELECT A.ac, A.part, count(*), count(gone2.epic) FILTER (WHERE NOT gone2.transferred)
                FROM A JOIN both_acs USING (ac)
                LEFT JOIN gone2 ON gone2.epic = A.epic AND gone2.ac = A.ac AND gone2.part IS NOT DISTINCT FROM A.part
                GROUP BY A.ac, A.part HAVING count(*) >= ?""", [MIN_BOOTH]).fetchall():
                booth_rows.append((step, ac, part, n, rem, round(rem / n, 4)))
        removed_parts.append(to_arrow(con, f"SELECT epic, ac, part, '{step}' AS step FROM gone2 WHERE NOT transferred"))

    # booth z-scores against the state distribution of booth rates within each step
    import collections

    def zflag(rows):
        """rows (step, ac, part, n, count, rate) -> + (z vs the step's booths, flag). A flag needs substance, not just a
        tiny spread: >= 10 people, >= 5 % and >= 3x the step's mean booth rate (2026-12-01 test: a booth losing 1 voter
        scored z 19 on a draft->final step where almost no one is removed)."""
        by_step = collections.defaultdict(list)
        for r in rows:
            by_step[r[0]].append(r[5])
        stats = {}
        for s, xs in by_step.items():
            mu = sum(xs) / len(xs)
            stats[s] = (mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / max(1, len(xs) - 1)) or 1e-9)
        res = []
        for r in rows:
            mu, sd = stats[r[0]]
            z = (r[5] - mu) / sd
            res.append(r + (round(z, 2), z >= 3 and r[4] >= 10 and r[5] >= max(0.05, 3 * mu)))
        return res

    booth_out, add_out = zflag(booth_rows), zflag(add_rows)

    # booth radar, every roll: sex ratio, electors aged 100+ (Poisson against the roll's state rate, BH), under-18s,
    # houses with more than CONGESTION electors (house_no is noisy: placeholders excluded, [Plausible] until checked)
    ph = ", ".join(f"'{h}'" for h in PLACEHOLDER_HOUSE)
    houses = con.execute(f"""
        SELECT roll, ac, part, house, count(*) AS n, count(DISTINCT rel) AS relation_names FROM v
        WHERE house IS NOT NULL AND house NOT IN ({ph})
        GROUP BY roll, ac, part, sec, house HAVING count(*) > {CONGESTION}
        ORDER BY n DESC""").fetchall()
    hcount = collections.Counter((r[0], r[1], r[2]) for r in houses)
    hmax = {}
    for r in houses:
        hmax[(r[0], r[1], r[2])] = max(hmax.get((r[0], r[1], r[2]), 0), r[4])
    booths = con.execute("""
        SELECT roll, ac, part, count(*), count(*) FILTER (WHERE g = 'F'), count(*) FILTER (WHERE g = 'M'),
               count(*) FILTER (WHERE age >= 100), count(*) FILTER (WHERE age < 18)
        FROM v GROUP BY roll, ac, part HAVING count(*) >= ? ORDER BY roll, ac, part""", [MIN_BOOTH]).fetchall()
    old_rate = collections.defaultdict(lambda: [0, 0])
    for roll, ac, part, n, f, m, c100, young in booths:
        old_rate[roll][0] += c100
        old_rate[roll][1] += n
    pv = [poisson_sf(c100, n * old_rate[roll][0] / max(1, old_rate[roll][1])) for roll, ac, part, n, f, m, c100, y in booths]
    qv = bh(pv) if pv else []
    radar = []
    for (roll, ac, part, n, f, m, c100, young), q in zip(booths, qv):
        fpm = round(1000 * f / m) if m else None
        radar.append((roll, ac, part, n, f, m, fpm, fpm is not None and (fpm < 700 or fpm > 1300), c100, round(q, 6),
                      c100 >= 5 and q < 0.01, young, hcount.get((roll, ac, part), 0), hmax.get((roll, ac, part), 0)))

    # irregularities inside each roll. Parent: the child's relation (father/mother) names exactly one elector of that
    # sex in the same house of the same booth; flag a parent younger than the child or less than 15 years older.
    # Married under 18: a woman listed with her husband's name, aged < 18. 2027 is exact text (no OCR doubt).
    irr_ex.append(to_arrow(con, f"""
        WITH pairs AS (
          SELECT c.roll, c.ac, c.part, c.epic, p.age AS parent_age, c.age AS child_age,
                 count(*) OVER (PARTITION BY c.roll, c.epic) AS candidates
          FROM v c JOIN v p ON c.roll = p.roll AND c.ac = p.ac AND c.part IS NOT DISTINCT FROM p.part AND c.sec = p.sec
                           AND c.house = p.house AND c.rel = p.name AND p.epic <> c.epic
          WHERE c.rtype IN ('F', 'M') AND ((c.rtype = 'F' AND p.g = 'M') OR (c.rtype = 'M' AND p.g = 'F'))
            AND c.house IS NOT NULL AND c.house NOT IN ({ph}) AND c.rel <> '' AND c.age IS NOT NULL AND p.age IS NOT NULL
            AND c.fl NOT LIKE '%age%' AND p.fl NOT LIKE '%age%' AND c.fl NOT LIKE '%name%' AND p.fl NOT LIKE '%name%'
            AND c.fl NOT LIKE '%relation%')
        SELECT roll AS scope, CASE WHEN parent_age < child_age THEN 'parent_younger_than_child'
                                   ELSE 'parent_under_15_years_older' END AS check,
               ac, part, epic, parent_age AS age_before, child_age AS age_after, NULL AS g_before, NULL AS g_after
        FROM pairs WHERE candidates = 1 AND parent_age - child_age < 15
        UNION ALL
        SELECT roll, 'married_under_18', ac, part, epic, NULL, age, NULL, g FROM v
        WHERE rtype = 'H' AND g = 'F' AND age IS NOT NULL AND age < 18
          AND fl NOT LIKE '%age%' AND fl NOT LIKE '%relation%' AND fl NOT LIKE '%gender%'"""))
    # namesake baseline for the parent checks: the same matching rule, (a) inside the house, (b) across OTHER houses of
    # the same booth (a placebo: any "parent" found there is a namesake). If (a) shows "parent younger" far less often
    # than (b), house matching works and its remaining hits are mostly data errors; if the rates are close, it is noise.
    def kin(house_cond):
        rows = con.execute(f"""
            WITH pairs AS (
              SELECT c.roll, c.epic, p.age AS pa, c.age AS ca, count(*) OVER (PARTITION BY c.roll, c.epic) AS k
              FROM v c JOIN v p ON c.roll = p.roll AND c.ac = p.ac AND c.part IS NOT DISTINCT FROM p.part AND {house_cond}
                               AND c.rel = p.name AND p.epic <> c.epic
              WHERE c.rtype IN ('F', 'M') AND ((c.rtype = 'F' AND p.g = 'M') OR (c.rtype = 'M' AND p.g = 'F'))
                AND c.house IS NOT NULL AND c.house NOT IN ({ph}) AND c.rel <> '' AND c.age IS NOT NULL AND p.age IS NOT NULL
                AND c.fl NOT LIKE '%age%' AND p.fl NOT LIKE '%age%' AND c.fl NOT LIKE '%name%' AND p.fl NOT LIKE '%name%'
                AND c.fl NOT LIKE '%relation%')
            SELECT roll, count(*), count(*) FILTER (WHERE pa < ca), count(*) FILTER (WHERE pa - ca < 15)
            FROM pairs WHERE k = 1 GROUP BY roll""").fetchall()
        return {r[0]: r[1:] for r in rows}
    k_same = kin("c.sec = p.sec AND c.house = p.house")
    k_other = kin(f"NOT (c.sec = p.sec AND c.house = p.house) AND p.house IS NOT NULL AND p.house NOT IN ({ph})")
    namesake = []
    for roll in rolls:
        for scope, d in (("same_house", k_same), ("other_house_placebo", k_other)):
            n, y, u = d.get(roll, (0, 0, 0))
            namesake.append((roll, scope, n, y, u, round(y / n, 4) if n else "", round(u / n, 4) if n else ""))

    # removed, then back: an EPIC absent from the next roll state-wide but present in a later one (e.g. deleted in the
    # SIR draft, present again in the 2027 SSR). Booths left out for a missing PDF are not counted.
    for i in range(len(rolls) - 2):
        a, b, later = rolls[i], rolls[i + 1], rolls[i + 2:]
        step = f"{a}->{b}"
        lat = ", ".join(f"'{r}'" for r in later)
        ex = [(int(x[1]), x[2]) for x in excluded if x[0] == step]
        skip = " AND NOT (" + " OR ".join(f"(A.ac = {ac_} AND A.part = {p_})" for ac_, p_ in ex) + ")" if ex else ""
        irr_ex.append(to_arrow(con, f"""
            SELECT '{step}' AS scope, 'removed_then_back' AS check, A.ac, A.part, A.epic, NULL AS age_before,
                   NULL AS age_after, NULL AS g_before, NULL AS g_after
            FROM (SELECT DISTINCT ac, part, epic FROM v WHERE roll = '{a}') A
            WHERE NOT EXISTS (SELECT 1 FROM v WHERE roll = '{b}' AND v.epic = A.epic)
              AND EXISTS (SELECT 1 FROM v WHERE roll IN ({lat}) AND v.epic = A.epic){skip}"""))
    import pyarrow as pa
    irr_tab = pa.concat_tables([t.cast(irr_ex[0].schema) for t in irr_ex]) if irr_ex else None
    con.register("irr_tab", irr_tab)
    irr_rows = con.execute("""SELECT scope, "check", ac, part, count(*) FROM irr_tab
                              GROUP BY ALL ORDER BY scope, "check", ac, part""").fetchall()
    irr_tot = con.execute("""SELECT scope, "check", count(*), count(DISTINCT ac) FROM irr_tab GROUP BY ALL
                             ORDER BY "check", scope""").fetchall()

    # the same person-like record (name, relation name, gender, age band) under different EPICs in different ACs
    cross_dups = con.execute("""
        SELECT roll, count(*) AS groups, sum(n) AS records FROM (
          SELECT roll, name, rel, g, age // 2 AS ab, count(DISTINCT epic) AS n FROM v
          WHERE name <> '' AND rel <> '' AND age IS NOT NULL
          GROUP BY roll, name, rel, g, age // 2 HAVING count(DISTINCT ac) > 1 AND count(DISTINCT epic) > 1)
        GROUP BY roll ORDER BY roll""").fetchall()

    # Supplement (a change list published between rolls, e.g. Supplement-4 of Oct 2025): analysed beside the chain.
    # Additions should appear in the next roll; deletions should be in the previous roll and gone from the next.
    supp_rows = []
    import glob as _glob
    sroot = os.path.join(tmp, "supplements", state)
    if _glob.glob(f"{sroot}/*/*/data.parquet"):
        con.execute(f"""
          CREATE TABLE s AS
          SELECT regexp_extract(filename, '/{state}/([^/]+)/', 1) AS roll,
                 CAST(regexp_extract(filename, 'ac_([0-9]+)', 1) AS INT) AS ac, upper(trim(CAST(epic AS VARCHAR))) AS epic,
                 CASE WHEN CAST(section AS VARCHAR) LIKE '%परिवर्धन%' THEN 'additions'
                      WHEN CAST(section AS VARCHAR) LIKE '%विलोपन%' THEN 'deletions'
                      WHEN CAST(section AS VARCHAR) LIKE '%संशोधन%' THEN 'corrections' ELSE 'other' END AS list,
                 TRY_CAST(age AS INT) AS age,
                 CASE WHEN CAST(gender AS VARCHAR) LIKE '%महिला%' OR CAST(gender AS VARCHAR) LIKE '%ਇਸਤਰੀ%' OR upper(CAST(gender AS VARCHAR)) IN ('F','FEMALE') THEN 'F'
                      WHEN CAST(gender AS VARCHAR) LIKE '%पुरुष%' OR CAST(gender AS VARCHAR) LIKE '%ਪੁਰਸ਼%' OR upper(CAST(gender AS VARCHAR)) IN ('M','MALE') THEN 'M'
                      WHEN CAST(gender AS VARCHAR) LIKE '%ਤੀਜਾ%' THEN 'T'
                      ELSE '?' END AS g,
                 CASE WHEN coalesce(TRY_CAST(code_ink AS BOOLEAN), false) THEN substr(coalesce(CAST(code AS VARCHAR), ''), 1, 1)
                      ELSE '' END AS reason
          FROM read_parquet('{sroot}/*/*/data.parquet', filename=true, union_by_name=true)
          WHERE coalesce(TRY_CAST(not_voter_box AS BOOLEAN), false) = false
            AND epic IS NOT NULL AND trim(CAST(epic AS VARCHAR)) <> ''""")
        for srid in [r[0] for r in con.execute("SELECT DISTINCT roll FROM s ORDER BY 1").fetchall()]:
            sy = int(srid.split("-")[1])
            prev = next((r for r in reversed(rolls) if int(r.split("-")[1]) <= sy), None)
            nxt = next((r for r in rolls if int(r.split("-")[1]) > sy), None)
            for ac_, lst, n, f_, inp, inn, reasons in con.execute(f"""
                SELECT ac, list, count(*), count(*) FILTER (WHERE g = 'F'),
                       count(*) FILTER (WHERE epic IN (SELECT epic FROM v WHERE roll = '{prev}')),
                       count(*) FILTER (WHERE epic IN (SELECT epic FROM v WHERE roll = '{nxt}')),
                       string_agg(DISTINCT reason, '') FILTER (WHERE reason <> '')
                FROM s WHERE roll = '{srid}' GROUP BY ac, list ORDER BY ac, list""").fetchall():
                rc = con.execute(f"""SELECT string_agg(reason || ':' || n, ' ' ORDER BY reason) FROM (
                    SELECT reason, count(*) AS n FROM s WHERE roll = '{srid}' AND ac = {ac_} AND list = '{lst}'
                    AND reason <> '' GROUP BY reason)""").fetchone()[0] or ""
                supp_rows.append((srid, prev, nxt, ac_, lst, n, f_, inp, inn, n - inn, rc))

    # OCR quality on real data: the last OCR'd roll against the exact text layer, joined by EPIC inside each AC
    hint = R.state(state).get("hint_roll")
    text_roll = R.roll_id(state, hint) if hint else None
    ocr_vs = []
    if text_roll and text_roll in rolls and rolls.index(text_roll) > 0:
        prev = rolls[rolls.index(text_roll) - 1]
        ocr_vs = con.execute("""
            SELECT a.ac, count(*), round(avg(CASE WHEN a.name = b.name THEN 1 ELSE 0 END), 4),
                   round(avg(CASE WHEN abs(a.age - b.age) <= 1 THEN 1 ELSE 0 END), 4),
                   round(avg(CASE WHEN a.g = b.g THEN 1 ELSE 0 END), 4)
            FROM v a JOIN v b ON a.epic = b.epic AND a.ac = b.ac
            WHERE a.roll = ? AND b.roll = ? GROUP BY a.ac ORDER BY a.ac""", [prev, text_roll]).fetchall()
        ocr_vs = [(prev, text_roll) + tuple(r) for r in ocr_vs]

    # possible duplicate voters (different EPIC, same person-like fields), per roll and AC
    dups = con.execute("""
        SELECT roll, ac, count(*) AS groups, sum(n) AS records FROM (
          SELECT roll, ac, name, rel, g, age // 2 AS ab, count(DISTINCT epic) AS n FROM v
          WHERE name <> '' AND rel <> '' AND age IS NOT NULL
          GROUP BY roll, ac, name, rel, g, age // 2 HAVING count(DISTINCT epic) > 1)
        GROUP BY roll, ac ORDER BY roll, ac""").fetchall()
    cross = con.execute("""SELECT roll, count(*) FROM (SELECT roll, epic FROM v GROUP BY roll, epic HAVING count(DISTINCT ac) > 1)
        GROUP BY roll""").fetchall()

    def csv(name, header, rows):
        import csv as _csv
        buf = io.StringIO()
        w = _csv.writer(buf)
        w.writerow(header)
        w.writerows(rows)
        out[name] = buf.getvalue().encode()

    csv("steps.csv", ["step", "base", "removed_statewide", "transferred", "added", "removal_rate"], step_rows)
    csv("ac_steps.csv", ["step", "ac", "base", "deleted_from_ac", "transferred", "removed_statewide", "removal_rate",
                         "rate_z", "removed_female_share", "base_female_share", "female_z", "female_q_bh",
                         "added", "transferred_in", "added_female_share", "added_rate", "added_rate_z"], ac_rows)
    csv("booth_steps.csv", ["step", "ac", "part", "electors", "removed", "rate", "rate_z_state", "flag_z3"], booth_out)
    csv("booth_additions.csv", ["step", "ac", "part", "electors", "added", "rate", "rate_z_state", "flag"], add_out)
    csv("booth_radar.csv", ["roll", "ac", "part", "electors", "female", "male", "females_per_1000_males", "sex_flag",
                            "age_100_plus", "age_100_q_bh", "age_flag", "age_under_18", "houses_over_25",
                            "largest_house"], radar)
    csv("congested_houses.csv", ["roll", "ac", "part", "house_no", "electors", "relation_names"], houses)
    csv("dup_candidates.csv", ["roll", "ac", "groups", "records"], dups)
    csv("dup_cross_ac.csv", ["roll", "groups", "records"], cross_dups)
    csv("dup_epics_cross_ac.csv", ["roll", "epics_in_more_than_one_ac"], cross)
    csv("ocr_vs_2027.csv", ["ocr_roll", "text_roll", "ac", "matched_epics", "name_exact", "age_within_1",
                            "gender_match"], ocr_vs)
    csv("excluded_booths.csv", ["step", "ac", "part", "missing_in"], excluded)
    csv("marked_in_roll.csv", ["roll", "ac", "mark", "electors"], marked)
    csv("supplement_summary.csv", ["supplement", "prev_roll", "next_roll", "ac", "list", "records", "women", "in_prev_roll",
                                   "in_next_roll", "gone_from_next_roll", "reasons"], supp_rows)
    csv("namesake_baseline.csv", ["roll", "scope", "pairs", "parent_younger", "parent_under_15", "rate_younger",
                                  "rate_under_15"], namesake)
    csv("irregularities.csv", ["scope", "check", "ac", "part", "count"], irr_rows)
    import pyarrow as pa
    import pyarrow.parquet as pq
    if irr_tab is not None and irr_tab.num_rows:
        buf = io.BytesIO()
        pq.write_table(irr_tab, buf, compression="zstd")
        out["irregular_examples.parquet"] = buf.getvalue()             # private: EPICs, for checking against the PDFs
    if removed_parts:
        buf = io.BytesIO()
        pq.write_table(pa.concat_tables(removed_parts), buf, compression="zstd")
        out["removed_epics.parquet"] = buf.getvalue()

    mtot = {}
    for roll, _ac, m, n in marked:
        mtot[(roll, m.split(":")[0])] = mtot.get((roll, m.split(":")[0]), 0) + n
    lines += ["## Electors marked in the roll itself", "",
              "Final rolls print the electors deleted since the draft with an inked code in their box (S, E, R, Q) and a "
              "DELETED stamp. They are counted as deleted in that roll and left out of it below. A '#' box is either a "
              "correction or a deletion the OCR could not read (ECI's booth summaries match this exactly in a 10-booth "
              "check); a '#' box whose EPIC is gone from the next roll is counted as deleted (#gone), the rest are kept as "
              "corrections (marked_in_roll.csv).", ""]
    lines += [f"- {r}: {mtot.get((r, 'deleted'), 0):,} marked deleted, {mtot.get((r, 'unclear'), 0):,} unclear marks"
              for r in rolls if mtot.get((r, "deleted")) or mtot.get((r, "unclear"))]
    lines += ["", "'#' rule per roll ('#' vanish rate vs unmarked vanish rate in the next roll; applied only if more than "
              "10 points higher):", ""]
    lines += [f"- {r_} -> {nx}: '#' {hg:,}/{hn:,} gone ({hg / max(1, hn):.1%}) vs unmarked {bg:,}/{bn:,} "
              f"({bg / max(1, bn):.2%}): {'applied' if ap else 'not applied (corrections)'}"
              for r_, nx, hn, hg, bn, bg, ap in hash_rule if hn]
    lines += ["", "## Steps (state-wide, ACs present in both rolls)", "",
              "| step | base | removed | transferred | added | removal rate |", "|---|---|---|---|---|---|"]
    lines += [f"| {s} | {b:,} | {r:,} | {t:,} | {a:,} | {rr:.2%} |" for s, b, r, t, a, rr in step_rows]
    lines += ["", f"Booths left out of a step because their PDF is missing from one of its two rolls (inside that roll's "
                  f"booth range): {len(excluded)}. Each would otherwise read as a false mass removal or addition "
                  f"(excluded_booths.csv)."]
    lines += [f"- {s} AC {ac} part {p}: missing in {m}" for s, ac, p, m in excluded[:20]]
    lines += ["", "## ACs whose removal rate is far from the others (|z| >= 2 and >= 1 % removed)", ""]
    for r in sorted((r for r in ac_rows if ac_flag(r[6], r[7])), key=lambda r: -abs(r[7]))[:30]:
        lines.append(f"- {r[0]} AC {r[1]}: removed {r[5]:,} of {r[2]:,} ({r[6]:.2%}), z {r[7]} [Confirmed numbers; cause Unknown]")
    lines += ["", "## Women over- or under-represented among the removed (BH q < 0.01)", "",
              "Caveat: women who marry and move are removed from their parents' AC and added where they settle, so a "
              "higher female share among removals has a known benign cause. Compare with the female share of additions "
              "in the receiving ACs before reading more into it.", ""]
    lines += [women_line(r) for r in sorted((r for r in ac_rows if r[11] < 0.01), key=lambda r: r[11])[:30]]
    flagged = sorted((r for r in booth_out if r[7]), key=lambda r: -r[6])[:30]
    lines += ["", f"## Booths with removal rate z >= 3 against the state ({sum(1 for r in booth_out if r[7])} flagged)", ""]
    lines += [f"- {r[0]} AC {r[1]} part {r[2]}: {r[4]} of {r[3]} removed ({r[5]:.1%}), z {r[6]} [Plausible: check booth "
              f"reorganisation]{near_gap(excluded, r[0], r[1], r[2])}" for r in flagged]
    lines += ["", "## Possible duplicate voters (same name, relation, gender, age band; different EPIC)", ""]
    base_by = {(r_, a_): n_ for r_, a_, n_ in con.execute("SELECT roll, ac, count(*) FROM v GROUP BY roll, ac").fetchall()}
    lines += [f"- {roll} AC {ac}: {g} groups, {n} records ({1000 * n / max(1, base_by.get((roll, ac), 1)):.1f} per 1,000 "
              f"electors) [Plausible: OCR spelling and namesakes inflate this]"
              for roll, ac, g, n in sorted(dups, key=lambda r: -r[2])[:20]]
    lines += ["", "## EPICs in more than one AC of the same roll", ""] + [f"- {r}: {n:,}" for r, n in cross]
    fl = sorted((r for r in add_out if r[7]), key=lambda r: -r[6])
    lines += ["", f"## Booths with mass additions (z >= 3 against the state; {len(fl)} flagged)", "",
              "New EPICs only (people moving in from another AC are counted separately as transferred_in). New booths "
              "and boundary changes also add many electors at once.", ""]
    lines += [f"- {r[0]} AC {r[1]} part {r[2]}: {r[4]} of {r[3]} electors are new ({r[5]:.1%}), z {r[6]} "
              f"[Confirmed count; cause Unknown]{near_gap(excluded, r[0], r[1], r[2])}" for r in fl[:30]]
    sx = [r for r in radar if r[7]]
    lines += ["", f"## Booths with unusual sex ratios (< 700 or > 1300 women per 1000 men; {len(sx)} of {len(radar)} "
              f"booth-rolls)", "", "Caveat: cantonments, hostels, barracks and work camps skew a booth legitimately.", ""]
    lines += [f"- {r[0]} AC {r[1]} part {r[2]}: {r[6]} women per 1000 men ({r[3]} electors) [Confirmed count; cause "
              f"Unknown]" for r in sorted(sx, key=lambda r: abs((r[6] or 0) - 1000), reverse=True)[:30]]
    ag = [r for r in radar if r[10]]
    lines += ["", f"## Clusters of electors aged 100+ (Poisson against the roll's state rate, BH q < 0.01; {len(ag)} "
              f"booth-rolls)", "", "OCR can misread an age; check the PDF before quoting a booth.", ""]
    lines += [f"- {r[0]} AC {r[1]} part {r[2]}: {r[8]} aged 100+ of {r[3]}, q {r[9]:.2g} [Plausible until the PDF is "
              f"checked]" for r in sorted(ag, key=lambda r: r[9])[:30]]
    lines += ["", f"## Houses with more than 25 electors ({len(houses)} house-rolls)", "",
              "House numbers are noisy (blank, '0' and similar placeholders excluded). Large families, hostels and "
              "institutions are legitimate; relation_names counts distinct relatives' names as a rough 'unrelated' signal.",
              ""]
    lines += [f"- {r[0]} AC {r[1]} part {r[2]}: {r[4]} electors in one house, {r[5]} distinct relation names "
              f"[Plausible]" for r in houses[:30]]
    lines += ["", "## Same person-like record in more than one AC (name, relation name, gender, age band; different EPIC)",
              "An upper bound dominated by namesakes (common names and fathers' names across 70 ACs): context, not a "
              "finding. Individual pairs need checking against the PDFs before anything is said about them.", ""]
    lines += [f"- {r}: {g:,} groups, {n:,} records [Unknown: mostly namesakes]" for r, g, n in cross_dups]
    what = {"parent_younger_than_child": "parent younger than the child (same house, relation name = parent's name)",
            "parent_under_15_years_older": "parent less than 15 years older than the child",
            "married_under_18": "woman listed with a husband, aged under 18",
            "age_change_off_by_5plus": "same EPIC, age change 5+ years off the years between the rolls",
            "gender_flip": "same EPIC, gender changed between the rolls",
            "removed_then_back": "EPIC gone from the next roll state-wide, back in a later roll"}
    lines += ["", "## Irregularities (counts; EPICs only in the private irregular_examples.parquet)", "",
              "2027 is the exact text layer, so its counts carry no OCR error. On OCR'd rolls, records whose relevant "
              "field the OCR flagged as uncertain are left out; unflagged misreads can remain. Parent checks match by name inside one house, so namesakes can create false hits. "
              "Check examples against the PDFs before quoting any.", "",
              "| check | roll / step | records | ACs |", "|---|---|---|---|"]
    lines += [f"| {what.get(c, c)} | {sc} | {n:,} | {na} |" for sc, c, n, na in irr_tot]
    lines += ["", "Namesake baseline for the parent checks (same rule inside the house vs across other houses of the booth, "
              "where every match is a namesake):", "",
              "| roll | same-house pairs | parent younger | rate | placebo pairs | placebo parent younger | placebo rate |",
              "|---|---|---|---|---|---|---|"]
    nbd = {(r[0], r[1]): r for r in namesake}
    for roll in rolls:
        a_, b_ = nbd.get((roll, "same_house")), nbd.get((roll, "other_house_placebo"))
        if a_ and b_ and (a_[2] or b_[2]):
            lines.append(f"| {roll} | {a_[2]:,} | {a_[3]:,} | {a_[5]} | {b_[2]:,} | {b_[3]:,} | {b_[5]} |")
    worst = sorted(irr_rows, key=lambda r: -r[4])[:15]
    lines += ["", "Booths with the most irregular records:", ""]
    lines += [f"- {r[0]} AC {r[2]} part {r[3]}: {r[4]} x {what.get(r[1], r[1])}{near_gap(excluded, r[0], r[2], r[3])}"
              for r in worst]
    if supp_rows:
        agg = collections.defaultdict(lambda: [0, 0, 0, 0])
        for r in supp_rows:
            a_ = agg[(r[0], r[1], r[2], r[4])]
            a_[0] += r[5]; a_[1] += r[6]; a_[2] += r[7]; a_[3] += r[8]
        lines += ["", "## Supplement (change lists between rolls, analysed beside the chain; OCR accuracy on supplements "
                  "about 96 %, see the method notes)", "",
                  "| supplement | list | records | women | in previous roll | in next roll |", "|---|---|---|---|---|---|"]
        for (srid, prev, nxt, lst), (n, f_, inp, inn) in sorted(agg.items()):
            lines.append(f"| {srid} ({prev} -> {nxt}) | {lst} | {n:,} | {f_ / max(1, n):.1%} | {inp:,} | {inn:,} |")
    if ocr_vs:
        tot = sum(r[3] for r in ocr_vs)
        w = lambda i: sum(r[i] * r[3] for r in ocr_vs) / max(1, tot)   # noqa: E731
        lines += ["", f"## OCR checked against the exact {ocr_vs[0][1]} text layer ({ocr_vs[0][0]}, by EPIC)", "",
                  f"- {tot:,} EPICs matched in {len(ocr_vs)} ACs: names identical {w(4):.2%}, age within 1 year "
                  f"{w(5):.2%}, gender {w(6):.2%} [Confirmed; lower bound for OCR accuracy, since real changes between "
                  f"the rolls also count as mismatches]"]
    lines += ["", "Method and limits: see the header of deep_analysis.py. Removal = EPIC absent from the next roll "
              "state-wide; transferred = present in another AC. Booth numbers only compare inside one year."]
    out["REPORT.md"] = "\n".join(lines).encode()
    return len(acs)


def deep_archive_item(state, project, names, tag):
    """One archive-stage item that copies this run's outputs to Drive (the archive stage copies and md5-verifies any keys
    it is given; derived outputs are never deleted from the bucket)."""
    return {"key": f"out/{state}/_deep/{tag}",
            "payload": {"state": state, "keys": [f"{project}/analysis/{state}/deep/{n}" for n in names]}}


def main():
    from scrape_hub_client import HubClient
    state = sys.argv[1] if len(sys.argv) > 1 else "S28"
    hub = HubClient(ANALYSIS_PROJECT, note="deep analysis")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            rolls, got = load(hub, state, tmp)
            print(f"loaded {got} parquet files", flush=True)
            out = {}
            n = run(state, tmp, out)
            hub.upload_many([(f"analysis/{state}/deep/{name}", data,
                              "text/markdown" if name.endswith(".md") else "application/octet-stream")
                             for name, data in out.items()])
            print(out["REPORT.md"].decode()[:3000], flush=True)
            print(f"deep analysis: {n} ACs -> analysis/{state}/deep/", flush=True)
            # hand the outputs to the archive stage (Drive); private removed_epics.parquet goes too (Drive is private)
            if os.environ.get("ECI_DEEP_ARCHIVE", "1") == "1":
                import time as _t
                from scrape_hub_client import seed_queue
                item = deep_archive_item(state, ANALYSIS_PROJECT, sorted(out), f"{n}-{_t.strftime('%Y%m%d%H%M')}")
                print("archive:", seed_queue(R.projects(state)["archive"], [item]), flush=True)
        hub.close()
    except BaseException as e:
        hub.close("failed", f"{type(e).__name__}: {e}"[:200])
        raise


if __name__ == "__main__":
    main()
