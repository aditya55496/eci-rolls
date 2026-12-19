"""The one place a state is declared. Adding a state = adding an entry here; setup,
planner, runners and the orchestrator read everything else from it.

Roll ids are the portal's own (s1d-labs' layout): <state>-<year>-DR / -FIR, and for the captcha-only
General Election roll the portal's publishedRollId (<state>-2024-GEN-FIR).
Two doors (measured, see eci_api.py): the public path serves only the newest EROLLGEN rolls (2026 SIR
draft/final, 2027 SSR draft) from any IP; every other roll needs the captcha form, whose file server
(gateway-vpd) answers only from India (Modal/US: ConnectTimeout, codespace/IN: 200; 2026-12-01).
hint_roll: the 2027 SSR draft whose text layer gives the OCR its hints. Model sets: s1d-labs model_sets.json.
"""
import os

SPECS = {   # portal spellings (get-publish-eroll-type), as in s1d-labs eci_api.EROLL / GER
    "2026-DR": {"year": 2026, "ref": "SIR-DraftRoll", "gen": "EROLLGEN", "rev": 1, "door": "public"},
    "2026-FIR": {"year": 2026, "ref": "SIR-FinalRoll", "gen": "EROLLGEN", "rev": 1, "door": "public"},
    "2027-DR": {"year": 2027, "ref": "SSR-DraftRoll", "gen": "EROLLGEN", "rev": 1, "door": "public"},
    "2024-GE": {"year": 2024, "ref": "FinalRoll", "gen": "FC-EROLLGEN", "rev": 2, "door": "captcha",
                "portal_id": "2024-GEN-FIR"},
    # portal records for S28 (get-publish-eroll-type, 2026-12-01): S28-2025-DR / -FIR (EROLLGEN rev 1, not on the
    # public path any more) and S28-2025-SUPP-4 (SUPPLEMENTGEN, rollTypeRefId all_together, rev 4)
    "2025-DR": {"year": 2025, "ref": "DraftRoll", "gen": "EROLLGEN", "rev": 1, "door": "captcha"},
    "2025-FIR": {"year": 2025, "ref": "FinalRoll", "gen": "EROLLGEN", "rev": 1, "door": "captcha"},
    "2025-SUPP4": {"year": 2025, "ref": "all_together", "gen": "SUPPLEMENTGEN", "rev": 4, "door": "captcha",
                   "portal_id": "2025-SUPP-4"},
}

STATES = {
    "S28": {
        "name": "Uttarakhand",
        "lang": "HIN",
        "acs": list(range(1, 71)),
        "rolls": ["2026-DR", "2026-FIR", "2027-DR"],   # public door: what `fetch` gets by default
        # what the hands-off run (window mode) fetches for every AC: all rolls, so each AC is OCR'd and analysed across
        # GE 2024 -> 2025 -> 2026 in one pass
        "run_rolls": ["2026-DR", "2026-FIR", "2027-DR", "2024-GE", "2025-DR", "2025-FIR", "2025-SUPP4"],
        "captcha_rolls": ["2024-GE", "2025-DR", "2025-FIR", "2025-SUPP4"],   # captcha form: fetched only when asked (--rolls)
        # rolls already downloaded by the old Mac fetcher and kept on Drive (35,163 PDFs, name+size checked
        # 2026-12-01): the "archive" door reads them from there (any IP) instead of solving ~1,200 captchas.
        # Folder layout: <dir>/AC_<n>/<portal file name>. Parts Drive lacks (GE: AC 19 p19, AC 26 p181) are recorded missing.
        "archives": {"2024-GE": "eci-rolls-archive/S28-Uttarakhand/2024-GE-Final",
                     "2025-DR": "eci-rolls-archive/S28-Uttarakhand/2025-Draft",
                     "2025-FIR": "voter-engine/S28-2025-FinalRoll"},
        # OCR roll groups for the older rolls (s1d-labs formocr): GE alone; the 2025 draft + final of one year
        # together (draft first: its readings are the final's cache). Supplements are not OCR'd: his supplement
        # gold was 95.65 % (< his 97 % bar), so they are fetched and archived only.
        "ocr_groups": {"2024-GEN-FIR": ["2024-GE"], "2025-SSR": ["2025-DR", "2025-FIR"]},
        "ocr_rolls": ["2026-DR", "2026-FIR"],          # what OCR reads (draft first; its readings are the final's cache)
        "hint_roll": "2027-DR",                        # text layer -> hints; None for states without a 2027 SSR roll
        "hint_set": "v4a",                             # model set with hints (gold: 98.74% records, 3.44% flagged)
        "nohint_set": "j2Ps",                          # model set without hints
        "form_set": "j5r4",                            # captcha-roll OCR (GE 2024): s1d-labs' formocr set, no hints
    },
    "S19": {
        "name": "Punjab",
        "lang": "PAN",
        "acs": list(range(1, 118)),
        "rolls": ["2026-DR", "2026-FIR", "2027-DR"],
        "run_rolls": ["2026-DR", "2026-FIR", "2027-DR", "2024-GE", "2025-DR", "2025-FIR", "2025-SUPP4"],
        "captcha_rolls": ["2024-GE", "2025-DR", "2025-FIR", "2025-SUPP4"],
        # No pre-downloaded Drive archive for Punjab (unlike S28): every captcha roll goes through the form
        # door (fetch_in), served only from an Indian IP (GCP Mumbai, proven 2026-12-19/20).
        "archives": {},
        "ocr_groups": {"2024-GEN-FIR": ["2024-GE"], "2025-SSR": ["2025-DR", "2025-FIR"]},
        "ocr_rolls": ["2026-DR", "2026-FIR"],
        "hint_roll": "2027-DR",
        # Punjabi (Gurmukhi): model_sets.json panH4 = "Punjab SIR (lang-pan r3, owner 2026-11-26): every S19 AC has a
        # 2027 Punjabi roll (hints); 3 int8 CRNNs + Tesseract pan; Punjabi canon hint compare". Only pan set upstream;
        # form-route 2024/2025 coverage [Unknown] - verify on canary, request a pan form set from s1d-labs if low.
        "hint_set": "panH4",
        "nohint_set": "panH4",
        "form_set": "panH4",
    },
}

PREFIX = "eci"                       # hub project names: eci-<state>-<stage>
STAGES = ("fetch", "fetch_ar", "fetch_in", "text", "ocr", "parquet", "analysis", "archive")
WINDOW_ACS = 30                      # ACs in flight; PDFs leave R2 right after their OCR / text
                                     # (measured PDF sizes 2026-12-01), so 2 keep the bucket near 6 of its free 10 GB
ARCHIVE_ROOT = "eci-hub-archive"     # Drive folder (app-only access: the archiver sees only what it wrote)


def state(code):
    if code not in STATES:
        raise SystemExit(f"state {code} is not in registry.py (have: {', '.join(STATES)})")
    return STATES[code]


def all_rolls(code):
    s = state(code)
    return s["rolls"] + s.get("captcha_rolls", [])


def roll_id(code, roll):
    sp = SPECS[roll]
    return f"{code}-{sp['portal_id']}" if "portal_id" in sp else f"{code}-{roll}"


def spec(code, roll):
    """The fetch payload's spec: portal spelling + language + door (+ the portal id the captcha form needs, + the Drive
    folder when the roll is already archived there: door 'archive')."""
    sp = {k: v for k, v in SPECS[roll].items() if k != "portal_id"}
    arch = state(code).get("archives", {}).get(roll)
    # The archive door needs Drive read access (rclone scope drive.readonly); until that is granted it is off and
    # these rolls go through the captcha door like any other. Switch on with ECI_ARCHIVE_DOOR=1.
    if arch and os.environ.get("ECI_ARCHIVE_DOOR") == "1":
        sp.update(door="archive", archive_dir=arch)
    return dict(sp, lang=state(code)["lang"], id=roll_id(code, roll))


def year_order(roll_ids):
    """Roll ids oldest first, draft before final within a year: GE 2024 < 2025 DR < 2025 FIR < 2026 DR < 2026 FIR."""
    def key(r):
        y = int(r.split("-")[1])
        return (y, 0 if r.endswith("-DR") else 1, r)
    return sorted(roll_ids, key=key)


def ocr_groups(code):
    """{group id: [roll names]} for the form-route OCR (older rolls), group id prefixed with the state."""
    return {f"{code}-{g}": rolls for g, rolls in state(code).get("ocr_groups", {}).items()}


def projects(code):
    s = f"{PREFIX}-{code.lower()}"
    return {st: f"{s}-{st.replace('_', '-')}" for st in STAGES}


def fetch_stage(code, roll):
    """Which fetch project a roll goes to. Each door gets the workers that can run it: public -> eci-<st>-fetch (any IP:
    Modal and the GitHub Actions pool); archive -> eci-<st>-fetch-ar (needs the Drive key: Modal only); captcha ->
    eci-<st>-fetch-in (needs an Indian IP: the codespace)."""
    return {"captcha": "fetch_in", "archive": "fetch_ar"}.get(spec(code, roll)["door"], "fetch")


def archive_dir(code):
    return f"{ARCHIVE_ROOT}/{code}-{state(code)['name']}"
