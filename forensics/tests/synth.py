"""Synthetic rolls for the forensics tests: the same columns and on-disk layout as the real parquet and 2027 text."""
import gzip
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

LABEL = {"F": "पिता का नाम", "H": "पति का नाम", "M": "माता का नाम", "O": "अन्य"}


def person(epic, ac, part, g="M", age=40, house="1", name=None, rel=None, rtype="F", serial=1, page=3, flags=None,
           code="", ink=False, not_voter=False, section="1"):
    return {"ac": ac, "part": part, "page": page, "serial_no": str(serial), "section": section, "epic": epic,
            "name": name if name is not None else f"N{epic}", "relation_name": rel if rel is not None else f"R{epic}",
            "relation_label": LABEL[rtype], "age": str(age), "gender": "महिला" if g == "F" else "पुरुष",
            "house_no": house, "flags": list(flags or []), "code": code, "code_ink": ink, "not_voter_box": not_voter}


def write_roll(tmp, roll, rows, state="S28"):
    by_ac = {}
    for r in rows:
        by_ac.setdefault(r["ac"], []).append(r)
    for ac, sub in by_ac.items():
        p = os.path.join(tmp, state, roll, f"ac_{ac}", "data.parquet")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pq.write_table(pa.Table.from_pylist(sub), p)


def write_text(tmp, roll, rows, state="S28"):
    """2027 exact text layer as jsonl.gz per AC, at <tmp>/text/<roll>/<ac>.jsonl.gz (the bucket layout)."""
    by_ac = {}
    for r in rows:
        full = {"state": state, "roll": roll, "name": f"N{r['epic']}", "relation_name": f"R{r['epic']}",
                "relation_label": "", "gender": "", "section_no": 1, "section_name": "", **r}
        by_ac.setdefault(r["ac"], []).append(full)
    for ac, sub in by_ac.items():
        p = os.path.join(tmp, "text", roll, f"{ac}.jsonl.gz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(gzip.compress("\n".join(json.dumps(x, ensure_ascii=False) for x in sub).encode()))
