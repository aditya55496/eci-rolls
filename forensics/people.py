"""T2: one normalised `people` table per roll (plan P2.1). Every check reads this table, never the raw parquet.

OCR rolls: <root>/<state>/<roll>/ac_<n>/data.parquet (deep_analysis.load's layout). The exact 2027 text layer is read
from <root>/text/<roll>/<ac>.jsonl.gz directly, because deep_analysis.text_to_parquet drops page and serial, which
G34 and the private PDF locators need.

Exclusions (counted): not_voter_box rows and rows without an EPIC. Rows marked deleted in their own roll (inked
S/E/R/M/Q, ECI's legend) stay in the table with `mark`; elector counts use elector_filter().
"""
import glob
import os

PLACEHOLDER_HOUSE = ("", "0", "00", "000", "-", "--", ".", "nan", "none", "null", "na", "n/a", "nil")
DELETE_CODES = ("S", "E", "R", "M", "Q")

COLUMNS = """roll VARCHAR, ac INT, part INT, page INT, serial INT, section VARCHAR, epic VARCHAR, epic_class VARCHAR,
  name VARCHAR, rel VARCHAR, rtype VARCHAR, age INT, g VARCHAR, house VARCHAR, house_placeholder BOOLEAN, mark VARCHAR,
  fl_epic BOOLEAN, fl_name BOOLEAN, fl_rel BOOLEAN, fl_age BOOLEAN, fl_gender BOOLEAN, fl_house BOOLEAN,
  fl_rtype BOOLEAN, src VARCHAR"""


def _setup(con):
    con.execute(f"CREATE TABLE IF NOT EXISTS people ({COLUMNS})")
    con.execute("""CREATE OR REPLACE MACRO f_nm(x) AS
        trim(regexp_replace(regexp_replace(nfc_normalize(coalesce(CAST(x AS VARCHAR), '')), '[.,''-]', '', 'g'),
                            '\\s+', ' ', 'g'))""")
    con.execute("""CREATE OR REPLACE MACRO f_epic_class(e) AS CASE
        WHEN regexp_full_match(e, '[A-Z]{3}[0-9]{7}') THEN 'std'
        WHEN regexp_full_match(e, '[A-Z]{2}/[0-9]{2}/[0-9]{3}/[0-9]{6,7}') THEN 'legacy' ELSE 'invalid' END""")
    con.execute("""CREATE OR REPLACE MACRO f_house(h) AS
        lower(trim(regexp_replace(coalesce(CAST(h AS VARCHAR), ''), '\\s+', ' ', 'g')))""")


def _ph():
    return ", ".join("'" + h.replace("'", "''") + "'" for h in PLACEHOLDER_HOUSE)


def build_people(con, root, roll, state="S28"):
    """Append roll's rows to `people`; returns {'kept', 'excluded_not_voter_box', 'excluded_empty_epic'}."""
    _setup(con)
    text = sorted(glob.glob(os.path.join(root, "text", roll, "*.jsonl.gz")))
    if text:
        src = f"read_json({text!r}, format='newline_delimited')"
        con.execute(f"""INSERT INTO people
            SELECT '{roll}', CAST(ac AS INT), CAST(part AS INT), TRY_CAST(page AS INT), TRY_CAST(serial_no AS INT),
                   CAST(section_no AS VARCHAR), e, f_epic_class(e), f_nm(name), f_nm(relation_name),
                   CASE relation_type WHEN 'Father' THEN 'F' WHEN 'Husband' THEN 'H' WHEN 'Mother' THEN 'M' ELSE 'O' END,
                   TRY_CAST(age AS INT), coalesce(nullif(CAST(gender_std AS VARCHAR), ''), '?'), f_house(house_no),
                   f_house(house_no) IN ({_ph()}), '',
                   false, false, false, false, false, false, false, 'text'
            FROM (SELECT *, upper(regexp_replace(coalesce(CAST(epic AS VARCHAR), ''), '\\s', '', 'g')) AS e FROM {src})
            WHERE e <> ''""")
        empty = con.execute(f"""SELECT count(*) FROM {src}
            WHERE upper(regexp_replace(coalesce(CAST(epic AS VARCHAR), ''), '\\s', '', 'g')) = ''""").fetchone()[0]
        kept = con.execute("SELECT count(*) FROM people WHERE roll = ?", [roll]).fetchone()[0]
        return {"kept": kept, "excluded_not_voter_box": 0, "excluded_empty_epic": empty}
    src = f"read_parquet('{os.path.join(root, state, roll, 'ac_*', 'data.parquet')}', union_by_name=true)"
    raw = f"(SELECT *, upper(regexp_replace(coalesce(CAST(epic AS VARCHAR), ''), '\\s', '', 'g')) AS e FROM {src})"
    nvb, empty = con.execute(f"""SELECT count(*) FILTER (WHERE coalesce(not_voter_box, false)),
        count(*) FILTER (WHERE NOT coalesce(not_voter_box, false) AND e = '') FROM {raw}""").fetchone()
    codes = ", ".join(f"'{c}'" for c in DELETE_CODES)
    con.execute(f"""INSERT INTO people
        SELECT '{roll}', CAST(ac AS INT), CAST(part AS INT), TRY_CAST(page AS INT), TRY_CAST(serial_no AS INT),
               CAST(section AS VARCHAR), e, f_epic_class(e), f_nm(name), f_nm(relation_name),
               CASE WHEN relation_label LIKE '%पिता%' THEN 'F' WHEN relation_label LIKE '%पति%' THEN 'H'
                    WHEN relation_label LIKE '%माता%' THEN 'M' ELSE 'O' END,
               TRY_CAST(age AS INT),
               CASE WHEN gender LIKE '%पुरुष%' THEN 'M' WHEN gender LIKE '%महिला%' THEN 'F'
                    WHEN gender LIKE '%तृतीय%' THEN 'T' ELSE '?' END,
               f_house(house_no), f_house(house_no) IN ({_ph()}),
               CASE WHEN coalesce(code_ink, false) AND coalesce(code, '') <> '' THEN
                    CASE WHEN substr(code, 1, 1) IN ({codes}) THEN 'deleted:' || substr(code, 1, 1)
                         ELSE 'unclear:' || code END
                    ELSE '' END,
               list_contains(flags, 'epic'), list_contains(flags, 'name'), list_contains(flags, 'relation_name'),
               list_contains(flags, 'age'), list_contains(flags, 'gender'), list_contains(flags, 'house_no'),
               list_contains(flags, 'relation_label'), 'ocr'
        FROM {raw} WHERE NOT coalesce(not_voter_box, false) AND e <> ''""")
    kept = con.execute("SELECT count(*) FROM people WHERE roll = ?", [roll]).fetchone()[0]
    return {"kept": kept, "excluded_not_voter_box": nvb, "excluded_empty_epic": empty}


def elector_filter(variant="a"):
    """SQL predicate for 'is an elector of its roll' (plan P2.1 marks rule): a primary drops S/E/R/M/Q; b also '5';
    c also '5', '7' and '#'; d applies no marks (old behaviour, comparison only)."""
    a = "mark NOT LIKE 'deleted:%'"
    return {"a": a,
            "b": f"{a} AND mark <> 'unclear:5'",
            "c": f"{a} AND mark NOT IN ('unclear:5', 'unclear:7') AND mark NOT LIKE 'unclear:#%'",
            "d": "TRUE"}[variant]
