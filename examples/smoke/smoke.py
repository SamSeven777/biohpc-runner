import json
import os
from pathlib import Path
import subprocess

output = Path(os.environ["BIOHPC_OUTPUT_DIR"])
assert os.environ.get("SLURM_JOB_ID")
source_fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", os.getcwd()], text=True).strip()
assert source_fs not in {"cifs", "nfs", "nfs4", "gpfs", "lustre"}
(output / "smoke.json").write_text(json.dumps({
    "hostname": os.uname().nodename,
    "job_id": os.environ["SLURM_JOB_ID"],
    "cwd": os.getcwd(),
    "tmpdir": os.environ["TMPDIR"],
    "source_fs": source_fs,
    "answer": 6 * 7
}, indent=2) + "\n")
print("Incubyte → Slurm → local scratch → verified result: 42")
