"""Deadline module (DEADLINE_CC2_AG2_1200IST.md): the four high-value checks on narrow columns only.

  load(con, root, roll)      narrow table n (roll, ac, part, epic, g, age, mark, fl_age, fl_g) from the parquet / 2027 text
  steps(con, rolls)          per step: base, removed state-wide, transferred, added; by AC, gender, age band (marks applied)
  marks(con, roll)           ECI deletion stamps by letter x AC x gender x age band ('#'/other kept as 'unclear')
Electors of a roll = rows not stamped S/E/R/M/Q (ECI's legend); a stamped row is a deletion published in that roll.
"""
import glob
import os

from forensics import people as P

BANDS = "CASE WHEN age IS NULL OR fl_age THEN 'unknown' WHEN age < 30 THEN '18-29' WHEN age < 45 THEN '30-44' " \
        "WHEN age < 60 THEN '45-59' WHEN age < 80 THEN '60-79' ELSE '80+' END"


def load(con, root, roll, state="S28"):
    P._setup(con)
    con.execute("""CREATE TABLE IF NOT EXISTS n (roll VARCHAR, ac INT, part INT, epic VARCHAR, g VARCHAR, age INT,
                   mark VARCHAR, fl_age BOOLEAN, fl_g BOOLEAN)""")
    text = sorted(glob.glob(os.path.join(root, "text", roll, "*.jsonl.gz")))
    codes = ", ".join(f"'{c}'" for c in P.DELETE_CODES)
    if text:
        con.execute(f"""INSERT INTO n SELECT '{roll}', CAST(ac AS INT), CAST(part AS INT), e,
            coalesce(nullif(CAST(gender_std AS VARCHAR), ''), '?'), TRY_CAST(age AS INT), '', false, false
            FROM (SELECT *, upper(regexp_replace(coalesce(CAST(epic AS VARCHAR), ''), '\\s', '', 'g')) AS e
                  FROM read_json({text!r}, format='newline_delimited', columns={{'ac': 'VARCHAR', 'part': 'VARCHAR',
                  'epic': 'VARCHAR', 'gender_std': 'VARCHAR', 'age': 'VARCHAR'}})) WHERE e <> ''""")
    else:
        src = f"read_parquet('{os.path.join(root, state, roll, 'ac_*', 'data.parquet')}', union_by_name=true)"
        con.execute(f"""INSERT INTO n SELECT '{roll}', CAST(ac AS INT), CAST(part AS INT), e,
            CASE WHEN gender LIKE '%पुरुष%' THEN 'M' WHEN gender LIKE '%महिला%' THEN 'F'
                 WHEN gender LIKE '%तृतीय%' THEN 'T' ELSE '?' END, TRY_CAST(age AS INT),
            CASE WHEN coalesce(code_ink, false) AND coalesce(code, '') <> '' THEN
                 CASE WHEN substr(code, 1, 1) IN ({codes}) THEN 'deleted:' || substr(code, 1, 1)
                      ELSE 'unclear:' || code END ELSE '' END,
            list_contains(flags, 'age'), list_contains(flags, 'gender')
            FROM (SELECT ac, part, gender, age, code, code_ink, flags, not_voter_box,
                         upper(regexp_replace(coalesce(CAST(epic AS VARCHAR), ''), '\\s', '', 'g')) AS e FROM {src})
            WHERE NOT coalesce(not_voter_box, false) AND e <> ''""")
    return con.execute("SELECT count(*), count(*) FILTER (WHERE mark LIKE 'deleted:%') FROM n WHERE roll = ?",
                       [roll]).fetchone()


def steps(con, a, b):
    """One step a -> b. Electors = rows of the roll not stamped deleted. Removed = an elector of a whose EPIC is no
    elector of b anywhere; transferred = present in b in another AC; added = an elector of b absent from a. Returns
    {'state': row, 'ac': rows, 'g': rows, 'band': rows, 'booth': rows}."""
    el = "mark NOT LIKE 'deleted:%'"
    con.execute(f"CREATE OR REPLACE TEMP TABLE A AS SELECT * FROM n WHERE roll = '{a}' AND {el}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE B AS SELECT * FROM n WHERE roll = '{b}' AND {el}")
    con.execute("""CREATE OR REPLACE TEMP TABLE BE AS SELECT epic, min(ac) AS ac, count(DISTINCT ac) AS nac FROM B
                   GROUP BY epic""")
    con.execute("""CREATE OR REPLACE TEMP TABLE AE AS SELECT DISTINCT epic FROM A""")
    con.execute("""CREATE OR REPLACE TEMP TABLE S AS
        SELECT A.*, CASE WHEN BE.epic IS NULL THEN 'removed'
                         WHEN NOT EXISTS (SELECT 1 FROM B WHERE B.epic = A.epic AND B.ac = A.ac) THEN 'transferred'
                         ELSE 'kept' END AS fate
        FROM A LEFT JOIN BE USING (epic)""")
    out = {}
    add = "(SELECT count(*) FROM B WHERE epic NOT IN (SELECT epic FROM AE))"
    out["state"] = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE fate = 'removed'),
        count(*) FILTER (WHERE fate = 'transferred'), {add} FROM S""").fetchone()
    for key, by in (("ac", "ac"), ("g", "g"), ("band", BANDS), ("booth", "ac, part")):
        out[key] = con.execute(f"""SELECT {by} AS k, count(*), count(*) FILTER (WHERE fate = 'removed'),
            count(*) FILTER (WHERE fate = 'transferred') FROM S GROUP BY ALL ORDER BY ALL""").fetchall()
    out["added_ac"] = dict(con.execute("""SELECT ac, count(*) FROM B WHERE epic NOT IN (SELECT epic FROM AE)
                                          GROUP BY ac""").fetchall())
    out["added_g"] = dict(con.execute("""SELECT g, count(*) FROM B WHERE epic NOT IN (SELECT epic FROM AE)
                                         GROUP BY g""").fetchall())
    return out


def marks(con, roll):
    """ECI's stamps in `roll` by letter (and unclear codes) x AC x gender x age band."""
    return con.execute(f"""SELECT CASE WHEN mark LIKE 'deleted:%' THEN substr(mark, 9) ELSE 'unclear' END AS code,
        ac, g, {BANDS} AS band, count(*) FROM n WHERE roll = '{roll}' AND mark <> '' GROUP BY ALL ORDER BY ALL""").fetchall()
