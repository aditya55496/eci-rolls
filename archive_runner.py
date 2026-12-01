#!/usr/bin/env python3
"""Archive stage: copy to Google Drive, verify, and only then free the bucket (10 GB free tier vs ~95 GB of S28 PDFs).
s1d-labs keeps everything in his (paid) bucket; we keep the same layout, mirrored on Drive:
    <Drive>/<registry.archive_dir(state)>/<bucket key>      e.g. eci-hub-archive/S28-Uttarakhand/eci-s28-fetch/pdf/...

Items (seeded by eci_plan.py archive):
  "pdf/<roll id>/<ac>"   payload {"state", "ac", "roll", "parts_key"}  -> every PDF in parts/<roll>/<ac>.json + that json.
                         After Drive's md5 matches every file (rclone check), the PDFs are deleted from the bucket
                         (hub delete-objects, which only accepts <project>/pdf/... keys). The parts json stays: it is the
                         index the later stages and a re-fetch read.
  "out/<state>/<ac>"     payload {"state", "ac", "keys": [...]}       -> derived outputs (text, hints, OCR, parquet,
  "out/<state>/_state/<n>"                                               analysis); copied and verified, never deleted.
Drive access is rclone with app-only scope (drive.file): it sees only what it wrote. Config comes from the environment
(RCLONE_CONFIG_GDRIVE_*, the Modal secret `gdrive`). Nothing is deleted unless the copy was verified in this same item.
"""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import requests

import hubloop
import registry as R

PROJECT = os.environ.get("SCRAPE_POOL_PROJECT", "eci-s28-archive")
REMOTE = os.environ.get("ECI_ARCHIVE_REMOTE", "gdrive")
THREADS = int(os.environ.get("ECI_ARCHIVE_THREADS", "16"))


def rclone(*args):
    r = subprocess.run(["rclone", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"rclone {args[0]} exited {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def read_links(hub, keys):
    """{key: signed GET url}, asked in batches of up to 1000 per project (s1d-labs' download helper batches too;
    one hub call per file was most of the archive's hub load)."""
    out, by_proj = {}, {}
    for k in keys:
        by_proj.setdefault(k.split("/", 1)[0], []).append(k)
    for proj, ks in by_proj.items():
        for i in range(0, len(ks), 1000):
            out.update(hub.read_urls(proj, ks[i:i + 1000]))
    return out


def get_url(url, key, attempts=4):
    last = None
    for i in range(attempts):
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(key)
            last = RuntimeError(f"GET {key}: HTTP {r.status_code}")
        except requests.RequestException as e:
            last = e
        time.sleep(2 ** i)
    raise RuntimeError(f"GET {key} failed: {last}")


def fetch_all(hub, keys, tmp):
    """Download every key to tmp/<key>; returns total bytes. Missing objects raise (FileNotFoundError)."""
    links = read_links(hub, keys)

    def one(k):
        b = get_url(links[k], k)
        if "/pdf/" in k and not (b[:5] == b"%PDF-" and b.rstrip()[-5:] == b"%%EOF"):
            raise RuntimeError(f"{k} is not a complete PDF in the bucket")
        path = os.path.join(tmp, k)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(b)
        return len(b)
    with cf.ThreadPoolExecutor(THREADS) as ex:
        return sum(ex.map(one, keys))


def copy_and_verify(tmp, dest):
    """Upload tmp/ to dest/ and verify every file by md5 against Drive. Raises unless all match."""
    rclone("copy", tmp, dest, "--checksum", "--transfers", str(THREADS), "--drive-chunk-size", "32M", "--retries", "5")
    rclone("check", tmp, dest, "--one-way", "--checksum")      # exit 0 only if every local file is on Drive, same md5


PACK = os.environ.get("ECI_ARCHIVE_PACK", "1") == "1"


def pack(tmp, key):
    """Derived outputs -> one uncompressed tar (the files are already gzip/zstd) at <new dir>/packed/<key>.tar. Drive
    takes only a few new files per second, so an AC's thousands of per-booth outputs crawled at ~0.5 MB/s
    (2026-12-01 23:45 UTC); one tar per item goes at full speed and is still md5-verified."""
    import tarfile
    out = tempfile.mkdtemp(prefix="pack-")
    os.makedirs(os.path.join(out, "packed"))
    with tarfile.open(os.path.join(out, "packed", key.replace("/", "_") + ".tar"), "w") as t:
        for name in sorted(os.listdir(tmp)):
            t.add(os.path.join(tmp, name), arcname=name)
    return out


def delete_pdfs(hub, keys):
    pdfs = [k for k in keys if k.split("/")[1:2] == ["pdf"]]
    n = 0
    for i in range(0, len(pdfs), 1000):
        n += hub.call("POST", f"/api/v1/runs/{hub.run_id}/delete-objects", {"keys": pdfs[i:i + 1000]})["deleted"]
    return n


def free_drive_sourced(hub, key, state, pl, parts, keys):
    """PDFs that came FROM the Drive archive (door 'archive') are not uploaded back: check that every one of them is still
    in its Drive folder, record that, then free the bucket. The parts index is copied (it is new)."""
    roll = next(r for r in R.all_rolls(state) if R.roll_id(state, r) == pl["roll"])
    src = R.state(state)["archives"][roll]
    on_drive = set(rclone("lsf", f"{REMOTE}:{src}/AC_{pl['ac']}", "--files-only").split())
    names = {k.rsplit("/", 1)[1] for k in parts["keys"].values()}
    lost = sorted(names - on_drive)
    if lost:
        raise RuntimeError(f"{len(lost)} source PDFs no longer in {src}/AC_{pl['ac']} (e.g. {lost[:3]}); bucket copy kept")
    tmp = tempfile.mkdtemp(prefix="archive-")
    try:
        fetch_all(hub, [pl["parts_key"]], tmp)
        copy_and_verify(tmp, f"{REMOTE}:{R.archive_dir(state)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    hub.record(key, {"state": state, "files": len(names), "drive": f"{src}/AC_{pl['ac']} (source, not re-uploaded)",
                     "verified": "present on Drive by name"})
    hub.flush()
    deleted = delete_pdfs(hub, keys)
    hub.metric("freed_pdfs", deleted)
    return len(names)


def do_item(hub, item):
    pl, key = item["payload"], item["key"]
    state = pl["state"]
    dest = f"{REMOTE}:{R.archive_dir(state)}"
    if key.startswith("pdf/"):
        parts = json.loads(hubloop.get_object(hub, pl["parts_key"]))
        keys = sorted(set(parts["keys"].values())) + [pl["parts_key"]]
    else:
        parts, keys = {}, sorted(set(pl["keys"]))
    if hub.known([key]):                         # verified on an earlier attempt: only finish freeing the bucket
        return delete_pdfs(hub, keys) if key.startswith("pdf/") else len(keys)
    if parts.get("source") == "drive-archive":
        return free_drive_sourced(hub, key, state, pl, parts, keys)
    tmp = tempfile.mkdtemp(prefix="archive-")
    packed = None
    try:
        nbytes = fetch_all(hub, keys, tmp)
        if PACK and not key.startswith("pdf/"):
            packed = pack(tmp, key)
            copy_and_verify(packed, dest)
        else:
            copy_and_verify(tmp, dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if packed:
            shutil.rmtree(packed, ignore_errors=True)
    # the record is the proof of a verified copy; it is written (and flushed) before anything is deleted
    hub.record(key, {"state": state, "files": len(keys), "bytes": nbytes, "drive": R.archive_dir(state), "verified": "md5"})
    hub.flush()
    deleted = delete_pdfs(hub, keys) if key.startswith("pdf/") else 0
    hub.metric("archived_bytes", nbytes)
    hub.metric("freed_pdfs", deleted)
    return len(keys)


if __name__ == "__main__":
    sys.exit(hubloop.run(PROJECT, do_item, "files"))
