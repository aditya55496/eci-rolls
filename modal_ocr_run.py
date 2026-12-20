"""Modal OCR burst: N containers each run s1d-labs' ocr_any_task.py against our hub.
Code + models are COPIED from the local checkout (the repo can stay private). Run from
the codespace, in /workspaces/eci-rolls:
    export MODAL_TOKEN_ID=$MODALID1 MODAL_TOKEN_SECRET=$MODAL_TOKEN_SECRET
    modal run modal_ocr_run.py --project eci-s28-ocr --n 2 --hours 1
Provenance: every record names the code commit. The image has no .git (517 MB), so the
launcher reads the commit from the checkout, refuses if tracked files are modified, and
stamps it into hi_common.CODE inside the container (the image can't change under a run).
The hub's daily budget pauses work before Cloudflare's free limits; workers then exit.
"""
import os
import subprocess
import time

import modal

REPO = os.environ.get("ECI_REPO", "/workspaces/eci-rolls")
CORES = 4.0                  # physical cores per container; the governor prices this
USD_PER_CORE_HOUR = 0.047
MAX_HOURS = 23               # Modal's hard function timeout is 24 h
ITEM_SLACK_H = 1.0           # a worker past its deadline still finishes the part it holds

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "tesseract-ocr", "tesseract-ocr-hin", "tesseract-ocr-eng", "tesseract-ocr-pan")
    .pip_install(
        "requests>=2.31", "cryptography>=42", "pymupdf>=1.24", "fonttools>=4.50",
        "onnxruntime==1.32.0", "opencv-python-headless==4.10.0.84", "numpy==2.3.5",
        "rapidfuzz==3.14.6", "pyarrow>=16",
        "scrape-hub-client @ git+https://github.com/s1d-labs/runner@sdk-stable#subdirectory=sdk",
    )
    .add_local_dir(REPO + "/eciocr", "/root/app/eciocr", copy=True)
    .add_local_dir(REPO + "/models", "/root/app/models", copy=True)
    .add_local_file(REPO + "/model_sets.json", "/root/app/model_sets.json", copy=True)
    .add_local_file(REPO + "/hi_common.py", "/root/app/hi_common.py", copy=True)
    .add_local_file(REPO + "/common.py", "/root/app/common.py", copy=True)
    .add_local_file(REPO + "/ocr_any_task.py", "/root/app/ocr_any_task.py", copy=True)
)

app = modal.App("eci-ocr")

ENTRY = ("import os, sys, hi_common as H; H.CODE = os.environ['ECI_CODE']; H.code_commit = lambda: H.CODE; "
         "import ocr_any_task as T; sys.exit(T.main())")


@app.function(image=image, secrets=[modal.Secret.from_name("scrape-hub")],
              cpu=CORES, timeout=24 * 3600, retries=modal.Retries(max_retries=2))
def worker(idx: int, n: int, deadline: float, project: str, code: str):
    left_h = (deadline - time.time()) / 3600
    if left_h <= 0:
        return                                   # a retry that starts after the deadline does nothing
    env = dict(os.environ, SCRAPE_JOB_INDEX=str(idx), SCRAPE_TOTAL_JOBS=str(n), SCRAPE_POOL_PROJECT=project,
               SCRAPE_MAX_HOURS=f"{left_h:.3f}", ECI_CODE=code, ECI_OCR_WORKERS=str(int(CORES * 2)))
    r = subprocess.run(["python3", "-c", ENTRY], cwd="/root/app", env=env)
    if r.returncode not in (0, 75):              # 75 = needs newer code: retrying the same image won't help
        raise RuntimeError(f"ocr_any_task exited {r.returncode}")


def checkout_commit():
    run = lambda *a: subprocess.run(a, cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731
    if run("git", "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked files in the checkout are modified: commit or restore them first (provenance)")
    code = run("git", "rev-parse", "--short=12", "HEAD")
    if len(code) != 12:
        raise SystemExit(f"cannot read the checkout's commit ({code!r})")
    return code


@app.local_entrypoint()
def main(project: str, n: int = 2, hours: float = 1.0, cap_usd: float = 5.0, yes: bool = False):
    if not (1 <= n <= 100) or not (0 < hours <= MAX_HOURS):
        print(f"[governor] REFUSED: need 1 <= n <= 100 and 0 < hours <= {MAX_HOURS}")
        return
    code = checkout_commit()
    worst_h = hours + ITEM_SLACK_H
    est = n * worst_h * CORES * USD_PER_CORE_HOUR
    print(f"[governor] worst case {n} x {worst_h:.1f}h x {CORES:g} cores = ${est:.2f} (cap ${cap_usd})")
    if est > cap_usd and not yes:
        print(f"[governor] REFUSED: ${est:.2f} > cap ${cap_usd}. Lower --n/--hours or pass --yes.")
        return
    deadline = time.time() + hours * 3600
    print(f"spawning {n} OCR workers on {project}, code {code}, no new parts after {hours}h")
    for i, r in enumerate(worker.map(range(n), [n] * n, [deadline] * n, [project] * n, [code] * n,
                                     return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"worker {i} failed: {r}")
    print("burst complete")
