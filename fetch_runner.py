#!/usr/bin/env python3
"""Fetch stage: claim one AC of one roll -> every part PDF into the bucket -> parts/<roll>/<ac>.json
(what the later stages seed from) -> complete. Two doors, chosen by the item's spec["door"]:

  public   the newest EROLLGEN rolls (2026 SIR draft/final, 2027 SSR draft): portal part list, then a plain GET of
           each part's public path. Any IP. Project eci-<st>-fetch.
  captcha  every other roll (e.g. the 2024 General Election roll): s1d-labs' fetch_ger_task method, for any state --
           chunks of CHUNK parts per captcha, solved by the offline model in captcha/ (top-5 guesses; a wrong answer
           leaves the captcha valid), generate-published-pdfs -> single-use file ids that expire within minutes ->
           all downloaded at once from gateway-vpd. A part whose id fails goes into a later chunk (new captcha), at
           most MAX_ROUNDS; a part the portal gives no file for 3 times is recorded missing. Captchas are paced
           (>= CAPTCHA_GAP_S apart: ECI answered 429 after ~15 in 10 minutes from one IP). gateway-vpd answers only
           from India, so this door has its own project (eci-<st>-fetch-in) that only an Indian-IP worker drains.
           A captcha with no accepted guess is kept (captcha-miss/...) for retraining.

Queue item: key "<roll id>/<ac>", payload {"state", "ac", "roll", "spec": {year, ref, gen, rev, lang, door, id}}.
Bucket: pdf/<roll id>/<ac>/<portal file name> + parts/<roll id>/<ac>.json. Hub records: "<roll id>/<ac>/<part>" per PDF
(key, bytes, sha256) and "<roll id>/<ac>" per AC. Any part error fails the item so the hub retries it; parts already
stored (record exists) are skipped on the retry.
"""
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import requests

import hubloop

try:
    import eci_api as E          # s1d-labs' portal client (encrypted requests, captcha decode)
except Exception:                # noqa: BLE001 - optional for the public door: without it we probe part numbers
    E = None

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ.get("FETCH_PROJECT", "eci-s28-fetch")
SITE = "https://voters.eci.gov.in"
HDRS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36",
        "Accept": "*/*", "Referer": SITE + "/"}
MAX_ABSENT = int(os.environ.get("ECI_MAX_ABSENT", "12"))     # public walk mode: stop after this many misses in a row
EXTRA_PROBE = int(os.environ.get("ECI_EXTRA_PROBE", "3"))    # public list mode: probe past the last listed part
PART_LIMIT = int(os.environ.get("ECI_PART_LIMIT", "0"))      # tests only: fetch at most this many parts
CAPTCHA_GAP_S = float(os.environ.get("ECI_CAPTCHA_GAP_S", "40"))
CHUNK = int(os.environ.get("ECI_GER_CHUNK", "30"))
SUPP_CHUNK = int(os.environ.get("ECI_SUPP_CHUNK", "100"))         # 30 measured fine on S28 GE; 60 got "File not found"
THREADS = int(os.environ.get("ECI_GER_THREADS", "8"))
CDN_THREADS = int(os.environ.get("ECI_CDN_THREADS", "8"))   # public path: parallel parts per AC (s1d-labs default 8)
MAX_ROUNDS = 40                                             # room for halving on top of ~n/CHUNK rounds
_last_captcha = [0.0]
_local = threading.local()


def pdf_name(spec, state, ac, part):
    if spec["gen"] == "SUPPLEMENTGEN":       # the portal names supplements differently (probe 2026-12-01, S28 AC 12):
        # 2025-SUPPLEMENTGEN-S28-12-4-all_together-HIN-1-WI.pdf  (revision before the type, no 'Revision')
        return f"{spec['year']}-{spec['gen']}-{state}-{ac}-{spec['rev']}-{spec['ref']}-{spec.get('lang', 'HIN')}-{part}-WI.pdf"
    return (f"{spec['year']}-{spec['gen']}-{state}-{ac}-{spec['ref']}-Revision{spec['rev']}-"
            f"{spec.get('lang', 'HIN')}-{part}-WI.pdf")


def pdf_url(spec, state, ac, part):
    return f"{SITE}/eroll/{spec['year']}/{state.lower()}/{spec['ref'].lower()}/{ac}/{pdf_name(spec, state, ac, part)}"


def is_pdf(b):
    return b[:5] == b"%PDF-" and b.rstrip()[-5:] == b"%%EOF"      # rejects truncated downloads


def portal_session():
    """Thread-local session with the portal page's own headers (gateway calls)."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update(E.HEADERS)
    return _local.s


def part_list(s, spec, state, ac, attempts=3):
    """The portal's part records (dicts with partNumber, districtCd, ...), or None if the list can't be had."""
    if E is None:
        return None
    url, body = E.roll_part_list_request(spec, state, ac)
    for attempt in range(attempts):
        try:
            r = s.post(url, json=body, headers=E.HEADERS, timeout=60)
            if r.status_code == 200:
                payload = r.json().get("payload")
                if isinstance(payload, list) and payload:
                    return payload
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (attempt + 1))
    return None


class Store:
    """Stores PDFs in the bucket, one hub record each (shared by all doors). Each PDF is uploaded by the thread that got it,
    as s1d-labs' fetch_hi does: the SDK merges link requests that arrive within 0.2 s into one hub call and the bytes go
    out in parallel. (2026-12-01: batching 20 PDFs under a lock made every download thread wait while the SDK PUT them
    one after another: 5.4 s per PDF with 8 threads.)"""

    def __init__(self, hub, state, roll, ac):
        self.hub, self.state, self.roll, self.ac = hub, state, roll, ac
        self.keys = {}
        self.lock = threading.Lock()

    def rid(self, n):
        return f"{self.roll}/{self.ac}/{n}"

    def add(self, n, name, b, extra=None):
        up = self.hub.upload_many([(f"pdf/{self.roll}/{self.ac}/{name}", b, "application/pdf")])[0]
        with self.lock:
            self.keys[n] = up["key"]
        self.hub.record(self.rid(n), dict({"state": self.state, "roll": self.roll, "ac": self.ac, "part": n, "key": up["key"],
                                           "bytes": len(b), "sha256": up["sha256"], "fetched": int(time.time())}, **(extra or {})))
        self.hub.metric("pdf_bytes", len(b))

    def flush(self):
        self.hub.flush()                         # the records (the PDFs are already stored)


def finish(hub, store, state, roll, ac, spec, source, listed, stored, missing, extra, errors):
    """parts/<roll>/<ac>.json + the AC record; raises on errors so the hub retries the item."""
    store.flush()
    keys = {str(n): store.keys.get(n, f"{PROJECT}/pdf/{roll}/{ac}/{pdf_name(spec, state, ac, n)}") for n in sorted(stored)}
    summary = {"state": state, "roll": roll, "ac": ac, "source": source, "listed": listed or [], "stored": sorted(stored),
               "missing": sorted(missing), "extra": sorted(extra), "errors": {str(k): v for k, v in sorted(errors.items())},
               "partial": bool(PART_LIMIT), "keys": keys}
    hub.upload_many([(f"parts/{roll}/{ac}.json", json.dumps(summary).encode(), "application/json")])
    hub.record(f"{roll}/{ac}", {"state": state, "roll": roll, "ac": ac, "part_numbers": listed or [], "extra_parts": sorted(extra),
                                "missing": sorted(missing), "stored": len(stored), "source": source, "partial": bool(PART_LIMIT)})
    hub.metric("fetched_pdfs", len(stored))
    if missing:
        hub.metric("parts_listed_but_absent", len(missing))
    if errors:
        raise RuntimeError(f"{len(errors)} parts failed after retries (stored {len(stored)}): {dict(list(errors.items())[:5])}")
    if not stored:
        raise RuntimeError(f"no PDFs found ({source})")
    return len(stored)


# -- public door -------------------------------------------------------------------------------------------------

def public_session():
    """Thread-local session for the public path (requests.Session is not safe to share across threads)."""
    if not hasattr(_local, "p"):
        _local.p = requests.Session()
        _local.p.headers.update(HDRS)
    return _local.p


def get_pdf(url):
    """(bytes, 'ok') | (None, '404') | (None, 'err: ...') after retries. As s1d-labs fetch_hi get_cdn: a body shorter than
    its Content-Length or without %PDF-...%%EOF is retried; an overloaded server (429 / 5xx) gets a longer pause."""
    last = "err"
    for i in range(4):
        try:
            r = public_session().get(url, timeout=180)
            if r.status_code == 404:
                return None, "404"
            b, cl = r.content, r.headers.get("Content-Length")
            if r.status_code == 200 and is_pdf(b) and not (cl and int(cl) != len(b)):
                return b, "ok"
            last = f"err: HTTP {r.status_code}, {len(b)} bytes (Content-Length {cl}), pdf={is_pdf(b)}"
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(15 * (i + 1))
                continue
        except requests.RequestException as e:
            last = f"err: {type(e).__name__}"
        time.sleep(5 * (i + 1))
    return None, last


def do_public(hub, state, ac, roll, spec):
    st = Store(hub, state, roll, ac)
    plist = part_list(public_session(), spec, state, ac)
    listed = sorted({int(p["partNumber"]) for p in plist}) if plist else None
    source = "partlist" if listed else "walk"
    have = set(hub.known([st.rid(n) for n in listed])) if listed else set()
    stored, missing, extra, errors = [], [], [], {}

    def one(n):
        """'ok' | '404' | 'err' for part n."""
        if st.rid(n) in have:
            stored.append(n)
            return "ok"
        b, how = get_pdf(pdf_url(spec, state, ac, n))
        if b is None:
            if how != "404":
                errors[n] = how
            return "404" if how == "404" else "err"
        st.add(n, pdf_name(spec, state, ac, n), b)
        stored.append(n)
        return "ok"

    if listed:
        todo = listed[:PART_LIMIT] if PART_LIMIT else listed
        # s1d-labs fetch_hi: the parts of one AC download in parallel (his default 8 threads)
        with cf.ThreadPoolExecutor(max(1, CDN_THREADS)) as ex:
            for n, res in zip(todo, ex.map(one, todo)):
                if res == "404":
                    missing.append(n)
        if not PART_LIMIT:                       # parts the list doesn't show yet
            n, misses = listed[-1] + 1, 0
            while misses < EXTRA_PROBE:          # only a stored part resets the count, so a dead site can't loop forever
                res = one(n)
                misses = 0 if res == "ok" else misses + 1
                if res == "ok":
                    extra.append(n)
                n += 1
    else:                                         # no list: walk until MAX_ABSENT misses in a row
        n, misses = 1, 0
        while misses < MAX_ABSENT and not (PART_LIMIT and len(stored) >= PART_LIMIT):
            res = one(n)
            misses = 0 if res == "ok" else misses + 1
            n += 1
    return finish(hub, st, state, roll, ac, spec, source, listed, stored, missing, extra, errors)


# -- captcha door (s1d-labs fetch_ger_task, any state) ---------------------------------------------------------------

_solve = None


def solve(jpg):
    global _solve
    if _solve is None:
        sys.path.insert(0, os.path.join(HERE, "captcha"))
        from captcha_solver import solve as s   # offline ONNX model, no network
        _solve = s
    return _solve(jpg, k=5)


def file_ids(hub, spec, state, ac, district, parts):
    """One captcha (solved offline, up to 5 guesses) -> single-use file ids (sometimes fewer than asked)."""
    s = portal_session()
    for attempt in range(4):
        wait = _last_captcha[0] + CAPTCHA_GAP_S - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_captcha[0] = time.time()
        try:
            r = s.get(E.captcha_url(), headers={"appName": "VSP"}, timeout=30)
        except requests.RequestException:
            r = None
        if r is None or r.status_code != 200:
            time.sleep(30 * (attempt + 1))
            continue
        cid, jpg = E.captcha_decode(r.json()["data"])
        hub.metric("captchas", 1)
        for guess in solve(jpg):
            url, body = E.roll_generate_request(spec, state, ac, district, parts, guess, cid, spec.get("lang", "HIN"))
            try:
                g = s.post(url, json=body, timeout=120)
            except requests.RequestException:
                continue
            if g.status_code == 200:
                j = g.json() or {}
                hub.metric("captcha_ok", 1)
                if j.get("payload"):
                    return j["payload"]             # each file's part comes from its file name, not from the order
                # captcha accepted but no file ids ("File not found"): the batch is too big for this roll or holds a
                # part without a PDF (S28 GE AC 12: 1, 10 and 30 parts fine, 60 not; 2026-12-01). The caller splits it.
                hub.metric("generate_no_file", 1)
                return None
            if g.status_code == 400 and "aptcha" in g.text:
                hub.metric("captcha_wrong_guess", 1)
                continue
            raise RuntimeError(f"generate: HTTP {g.status_code} {g.text[:120]}")
        hub.metric("captcha_miss", 1)
        hub.upload_many([(f"captcha-miss/{int(time.time())}-{hashlib.md5(jpg).hexdigest()[:8]}.jpg", jpg, "image/jpeg")])
    raise RuntimeError("no captcha accepted in 4 tries")


def get_file(fid):
    """(bytes, portal file name, '') or (None, None, why)."""
    try:
        r = portal_session().get(E.file_url(fid), headers={"CurrentRole": "citizen", "Accept": "application/json"}, timeout=180)
    except requests.RequestException as e:
        return None, None, type(e).__name__
    if r.status_code != 200:
        return None, None, f"HTTP {r.status_code}"
    try:
        j = r.json()
    except ValueError:
        return None, None, "not JSON"
    if not j.get("payload"):
        return None, None, str(j.get("message") or "empty")
    b = base64.b64decode(j["payload"])
    return (b, j.get("refId"), "") if is_pdf(b) else (None, None, "not a PDF")


def base_roll_end(hub, state, ac, spec):
    """Last stored part of the same year's main roll for this AC, or None. A supplement only covers booths that existed
    then; the current part list also has booths made later (AC 5: 2025 rolls end at 203, list at 220; 2026-12-01)."""
    import registry as R
    P = R.projects(state)
    for roll in R.state(state).get("run_rolls", []):
        s = R.spec(state, roll)
        if s.get("year") != spec.get("year") or s.get("gen") == "SUPPLEMENTGEN":
            continue
        try:
            pj = json.loads(hubloop.get_object(hub, f"{P[R.fetch_stage(state, roll)]}/parts/{R.roll_id(state, roll)}/{ac}.json", attempts=2))
        except Exception:
            continue
        if pj.get("stored"):
            return max(map(int, pj["stored"]))
    return None


def do_captcha(hub, state, ac, roll, spec):
    if E is None:
        raise RuntimeError("eci_api is required for the captcha door")
    st = Store(hub, state, roll, ac)
    plist = part_list(portal_session(), spec, state, ac, attempts=5)
    if not plist:
        raise RuntimeError(f"part list failed for {roll} AC {ac}")
    byno = {int(p["partNumber"]): p for p in plist}
    listed = sorted(byno)
    scope = listed[:PART_LIMIT] if PART_LIMIT else listed
    have = set(hub.known([st.rid(n) for n in scope]))
    stored = [n for n in scope if st.rid(n) in have]
    todo = [n for n in scope if st.rid(n) not in have]
    district = next((str(p.get("districtCd") or p.get("districtCode"))
                     for p in plist if p.get("districtCd") or p.get("districtCode")), "")
    if not district:
        raise RuntimeError(f"no districtCd/districtCode in part-list for {roll} AC {ac} "
                           f"({len(plist)} parts); portal schema changed or wrong roll")
    part_re = re.compile(rf"-{re.escape(spec.get('lang', 'HIN'))}-(\d+)-WI\.pdf$")
    # supplements: 100 parts per captcha (AC 7: 173 PDFs in 2 captchas, 54 s, 2026-12-01); other rolls CHUNK (GE: 60 failed)
    rounds, why, absent, missing = 0, {}, {}, []
    size = SUPP_CHUNK if spec.get("gen") == "SUPPLEMENTGEN" else CHUNK
    base = size
    # booths after the roll's last booth were made later: a supplement takes the end from its year's main roll, any roll
    # with parts already stored from its own last one (2026-12-01: 2024 GE AC 19 lists 234 parts, the 2024 roll ends earlier)
    end = base_roll_end(hub, state, ac, spec) if spec.get("gen") == "SUPPLEMENTGEN" else (max(stored) if stored else None)
    if end:
        later = [n for n in todo if n > end]
        # one probe checks the assumption: no file just past the main roll's end -> skip the later booths, else fetch all
        if later and file_ids(hub, spec, state, ac, district, sorted({later[0], later[-1]})) is None:
            missing += later
            todo = [n for n in todo if n <= end]
            print(f"{roll}/{ac}: parts {later[0]}-{later[-1]} come after the main roll's last booth {end}: skipped", flush=True)
    while todo and rounds < MAX_ROUNDS:
        rounds += 1
        chunk, todo = todo[:size], todo[size:]
        ids = file_ids(hub, spec, state, ac, district, chunk)
        if ids is None:                                  # no file for the batch: halve it (a size cap settles in one
            if len(chunk) > 1:                           # split; a part without a PDF is isolated in ~log2(n) captchas)
                size = max(1, len(chunk) // 2)
                todo = chunk + todo
                continue
            missing.append(chunk[0])
            hub.failure("pdf", st.rid(chunk[0]), "the portal has no file for this part (captcha accepted, File not found)")
            continue
        got, errs = set(), []

        def get_and_store(fid):                  # download + upload in the same thread (ids expire within minutes)
            b, name, err = get_file(fid)
            m = part_re.search(name or "")
            n = int(m.group(1)) if m else None
            if b is None or n not in byno:
                return None, err or f"unexpected file {name}"
            p = byno[n]
            st.add(n, name, b, {"part_name": p.get("partName"), "district": p.get("districtCd"), "part_id": p.get("partId")})
            return n, ""

        with cf.ThreadPoolExecutor(max(1, THREADS)) as ex:
            for n, err in ex.map(get_and_store, ids):
                if n is None:
                    errs.append(err)
                else:
                    got.add(n)
        stored += sorted(got)
        if got:
            size = min(base, size * 2)                   # grow back after a missing part forced small batches
        for n in chunk:
            if n in got:
                why.pop(n, None)
                continue
            if len(ids) < len(chunk) and not errs:      # the portal gave no file id for this part
                absent[n] = absent.get(n, 0) + 1
            why[n] = errs[0] if errs else "no file id"
            if absent.get(n, 0) >= 3:
                missing.append(n)
                hub.failure("pdf", st.rid(n), "the portal gives no file for this part (3 tries)")
                why.pop(n, None)
                continue
            todo.append(n)                               # a later chunk: new captcha, new ids
    errors = {n: f"{why.get(n, 'not fetched')} (after {rounds} rounds)" for n in todo}
    return finish(hub, st, state, roll, ac, spec, "captcha", listed, stored, missing, [], errors)


# -- archive door: rolls the old Mac fetcher already downloaded, kept on Google Drive ------------------------------

ARCHIVE_REMOTE = os.environ.get("ECI_ARCHIVE_REMOTE", "gdrive")      # rclone remote (Modal secret `gdrive`)
ARCHIVE_BATCH = 40                                                   # PDFs per rclone copy: bounds disk and memory


def rclone(*args):
    r = subprocess.run(["rclone", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"rclone {args[0]} exited {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout


def do_archive(hub, state, ac, roll, spec):
    """<archive_dir>/AC_<ac>/<portal file name> on Drive -> the bucket, exactly as the other doors store PDFs. Each file
    is checked three ways: rclone's md5 against Drive during the copy, its size against Drive's listing, and the
    %PDF- ... %%EOF markers. Part numbers absent between 1 and the highest part are recorded as missing (the old fetcher
    found them absent on the portal: S28 GE AC 19 p19, AC 26 p181), so a captcha pass can fill exactly those."""
    st = Store(hub, state, roll, ac)
    folder = f"{ARCHIVE_REMOTE}:{spec['archive_dir']}/AC_{ac}"
    files = json.loads(rclone("lsjson", folder, "--files-only") or "[]")
    prefix = f"{spec['year']}-{spec['gen']}-{state}-{ac}-{spec['ref']}-Revision{spec['rev']}-{spec.get('lang', 'HIN')}-"
    part_re = re.compile(rf"^{re.escape(prefix)}(\d+)-WI\.pdf$")
    byno = {}
    for f in files:
        m = part_re.match(f.get("Name", ""))
        if m:
            byno[int(m.group(1))] = f
    if not byno:
        raise RuntimeError(f"no {roll} PDFs for AC {ac} in {folder} (checked {len(files)} files)")
    listed = sorted(byno)
    scope = listed[:PART_LIMIT] if PART_LIMIT else listed
    have = set(hub.known([st.rid(n) for n in scope]))
    stored = [n for n in scope if st.rid(n) in have]
    todo = [n for n in scope if st.rid(n) not in have]
    errors = {}
    tmp = tempfile.mkdtemp(prefix="archive-in-")
    try:
        for i in range(0, len(todo), ARCHIVE_BATCH):
            chunk = todo[i:i + ARCHIVE_BATCH]
            lst = os.path.join(tmp, "files.txt")
            with open(lst, "w") as fh:
                fh.write("\n".join(byno[n]["Name"] for n in chunk))
            rclone("copy", folder, os.path.join(tmp, "in"), "--files-from", lst, "--checksum", "--transfers", "8",
                   "--retries", "5")
            def check_and_store(n):              # uploads in parallel threads (one upload per thread, as above)
                p = os.path.join(tmp, "in", byno[n]["Name"])
                b = open(p, "rb").read() if os.path.exists(p) else None
                if b is None or len(b) != int(byno[n].get("Size", -1)) or not is_pdf(b):
                    return n, "missing after copy" if b is None else f"bad file ({len(b)} bytes, Drive says {byno[n].get('Size')})"
                st.add(n, byno[n]["Name"], b, {"source": "drive-archive"})
                os.unlink(p)
                return n, ""

            with cf.ThreadPoolExecutor(8) as ex:
                for n, err in ex.map(check_and_store, chunk):
                    if err:
                        errors[n] = err
                    else:
                        stored.append(n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    missing = [n for n in range(1, max(listed) + 1) if n not in byno] if not PART_LIMIT else []
    if missing:
        for n in missing:
            hub.failure("pdf", st.rid(n), "not in the Drive archive (the old fetcher found no file on the portal)")
    return finish(hub, st, state, roll, ac, spec, "drive-archive", listed, stored, missing, [], errors)


def do_item(hub, item):
    pl = item["payload"]
    state, ac, roll, spec = str(pl["state"]), int(pl["ac"]), str(pl["roll"]), pl["spec"]
    door = spec.get("door") or ("public" if spec.get("gen") == "EROLLGEN" else "captcha")
    if door == "archive":
        return do_archive(hub, state, ac, roll, spec)
    if door == "public":
        if spec.get("gen") != "EROLLGEN":
            raise ValueError(f"{roll} ({spec.get('gen')}) is not on the public path; it needs the captcha door")
        return do_public(hub, state, ac, roll, spec)
    if not spec.get("id"):
        raise ValueError(f"{roll}: the captcha door needs the portal roll id (spec.id)")
    return do_captcha(hub, state, ac, roll, spec)


if __name__ == "__main__":
    sys.exit(hubloop.run(PROJECT, do_item, "PDFs"))
