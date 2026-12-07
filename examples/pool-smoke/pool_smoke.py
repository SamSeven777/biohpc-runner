"""Bounded synthetic compute/output probe; no research data are read."""
import hashlib
import json
import os
from pathlib import Path
import time

started = time.time()
output = Path(os.environ["BIOHPC_OUTPUT_DIR"])
reference = Path("data/reference.json")
assert json.loads(reference.read_text())["exit_code"] == 0
digest = hashlib.sha256()
with (output / "random.bin").open("wb") as stream:
    for _ in range(16):
        block = os.urandom(4 * 1024 * 1024)
        stream.write(block)
        digest.update(block)
for _ in range(128):
    hashlib.sha256(block).digest()
(output / "report.json").write_text(json.dumps({
    "task": os.environ["BIOHPC_TASK_ID"], "hostname": os.uname().nodename,
    "job_id": os.environ["SLURM_JOB_ID"], "cwd": os.getcwd(), "tmp": os.environ["TMPDIR"],
    "input_inode": reference.stat().st_ino, "bytes": 64 * 1024 * 1024,
    "sha256": digest.hexdigest(), "started": started, "finished": time.time(),
    "threads": {key: os.environ[key] for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
}, indent=2) + "\n")
