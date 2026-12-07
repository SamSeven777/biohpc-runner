#!/usr/bin/env python3
"""Single-node Slurm worker; compatible with BioHPC's Python 3.9."""
import datetime
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import uuid

NETWORK_FS = {"cifs", "smb3", "nfs", "nfs4", "gpfs", "lustre", "fuse.sshfs", "ceph"}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack(path, target):
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            p = PurePosixPath(member.name)
            if p.is_absolute() or ".." in p.parts or not member.isfile():
                raise ValueError("source archive has an unsafe member: " + member.name)
        for member in members:
            destination = target / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            destination.chmod(member.mode & 0o777)


def publish(local, remote):
    tmp = remote.with_name(remote.name + "." + uuid.uuid4().hex + ".tmp")
    shutil.copyfile(local, tmp)
    with tmp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(tmp, remote)


def execute(manifest):
    started = time.monotonic()
    spec = json.loads(Path(manifest).read_text())
    remote = Path(spec["remote_run"])
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if "array" in spec:
        if not task or not task.isdigit():
            raise ValueError("array worker requires SLURM_ARRAY_TASK_ID")
        remote = remote / "tasks" / task
    remote.mkdir(parents=True, exist_ok=True)
    root = Path(spec["scratch_root"]).resolve()
    fstype = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(root)], text=True).strip()
    if fstype in NETWORK_FS:
        raise ValueError("scratch_root is a network filesystem: " + fstype)
    if shutil.disk_usage(root).free < spec["min_free_gb"] * 2**30:
        raise ValueError("insufficient local scratch space")
    work = Path(tempfile.mkdtemp(prefix="incubyte-" + spec["run_id"] + "-", dir=root))
    code, output = work / "code", work / "results" / "outputs"
    code.mkdir()
    output.mkdir(parents=True)
    result = {"run_id": spec["run_id"], "job_id": os.environ.get("SLURM_JOB_ID"),
              "task_id": task, "hostname": os.uname().nodename, "scratch": str(work),
              "scratch_fstype": fstype, "source_identity": spec["source_identity"],
              "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "command": spec.get("command"), "inputs": [], "exit_code": 1, "timings_seconds": {}}
    commands = spec.get("tasks", [spec.get("command")])
    pooled = "tasks" in spec
    workers = spec.get("workers", 1)
    budget = spec["cpus"] // workers
    result.update(workers=workers, threads_per_task=budget, task_count=len(commands))
    active, received = {}, []
    lock, cancelled = threading.RLock(), threading.Event()
    executing = False

    def stop(signum, frame):
        received.append(signum)
        cancelled.set()
        if not executing:
            raise InterruptedError("worker interrupted during staging")
        with lock:
            for process in active.values():
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)

    def execute_task(index, command):
        if cancelled.is_set():
            return {"index": index, "state": "not_started", "exit_code": 128 + received[0]}
        task_start = time.monotonic()
        base = work / "tasks" / str(index) if pooled else work
        base.mkdir(parents=True, exist_ok=True)
        cwd = base / "code" if pooled else code
        logs = work / "results" / "tasks" / str(index) if pooled else work / "results"
        task_output = output / "tasks" / str(index) if pooled else output
        logs.mkdir(parents=True, exist_ok=True)
        task_output.mkdir(parents=True, exist_ok=True)
        if pooled:
            cwd.mkdir()
            for child in code.iterdir():
                (cwd / child.name).symlink_to(child, target_is_directory=child.is_dir())
        env = {**os.environ, **spec["env"]}
        for name in ("TMPDIR", "TMP", "TEMP"):
            env[name] = str(base / "tmp")
        Path(env["TMPDIR"]).mkdir()
        env.update(BIOHPC_OUTPUT_DIR=str(task_output), BIOHPC_RUN_ID=spec["run_id"],
                   BIOHPC_SOURCE_DIR=str(code), BIOHPC_TASK_ID=str(index),
                   PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(base / "cache"))
        blas = max(int(spec["env"].get(name, "1")) for name in
                   ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"))
        for name in THREAD_VARS:
            default = str(budget // blas) if name == "OMP_NUM_THREADS" else str(budget) if name == "NUMEXPR_NUM_THREADS" else "1"
            env[name] = spec["env"].get(name, default)
        env["OMP_MAX_ACTIVE_LEVELS"] = spec["env"].get("OMP_MAX_ACTIVE_LEVELS", "1")
        details = {"index": index, "command": command, "cwd": str(cwd), "output": str(task_output),
                   "threads": {name: env[name] for name in THREAD_VARS}}
        try:
            with (logs / "stdout.log").open("wb") as out, (logs / "stderr.log").open("wb") as err:
                with lock:
                    if cancelled.is_set():
                        return {**details, "state": "not_started", "exit_code": 128 + received[0]}
                    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=err, start_new_session=True)
                    active[index] = process
                try:
                    value = process.wait()
                finally:
                    with lock:
                        active.pop(index, None)
            details["exit_code"] = value if value >= 0 else 128 - value
        except Exception:
            (logs / "launch-error.log").write_text(traceback.format_exc())
            details["exit_code"] = 1
        details.update(state="completed" if details["exit_code"] == 0 else "failed",
                       seconds=time.monotonic() - task_start)
        return details

    def run_task(index, command):
        try:
            return execute_task(index, command)
        except Exception:
            # Preserve other task summaries even when private-directory preparation fails.
            return {"index": index, "command": command, "state": "failed", "exit_code": 1,
                    "error": traceback.format_exc()}

    try:
        phase = time.monotonic()
        if digest(spec["source_bundle"]) != spec["source_identity"]["sha256"]:
            raise ValueError("source archive checksum mismatch")
        unpack(spec["source_bundle"], code)
        result["timings_seconds"]["source"] = time.monotonic() - phase
        phase = time.monotonic()
        for entry in spec["inputs"]:
            source = Path(entry["source"])
            info = source.stat()
            target = code / entry["target"]
            if target.exists() or target.is_symlink():
                raise ValueError("input would overwrite source code: " + str(target))
            if source.is_dir():
                target.mkdir(parents=True)
                src = str(source) + "/"
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                src = str(source)
            if shutil.which("rsync"):
                subprocess.run(["rsync", "-rtpL", "--", src, str(target)], check=True)
            elif source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True, symlinks=False)
            else:
                shutil.copy2(source, target, follow_symlinks=True)
            result["inputs"].append({**entry, "size": info.st_size, "mtime_ns": info.st_mtime_ns,
                                     "identity_method": "source path + stat; directory contents not hashed"})
        result["timings_seconds"]["inputs"] = time.monotonic() - phase
        if pooled:
            # Each task has a writable working directory and read-only links to one shared input copy.
            for parent, dirs, files in os.walk(code):
                for name in files:
                    path = Path(parent) / name
                    path.chmod(path.stat().st_mode & 0o555)
                Path(parent).chmod(Path(parent).stat().st_mode & 0o555)
        result["env_overrides"] = spec["env"]
        phase = time.monotonic()
        executing = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            result["tasks"] = list(pool.map(lambda item: run_task(*item), enumerate(commands)))
        executing = False
        result["timings_seconds"]["commands"] = time.monotonic() - phase
        result["exit_code"] = next((item["exit_code"] for item in result["tasks"] if item["exit_code"]), 0)
        if received:
            result["exit_code"] = 128 + received[0]
    except BaseException:
        (work / "results" / "worker-error.log").write_text(traceback.format_exc())
        result["exit_code"] = 128 + received[0] if received else 1
    # Reserve Slurm's final minute for copying an aggregate result. SIGKILL/node failure cannot be recovered here.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    result["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result["state"] = "completed" if result["exit_code"] == 0 else "failed"
    (work / "results" / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    archive = work / "results.tar.gz"
    phase = time.monotonic()
    with tarfile.open(archive, "w:gz", compresslevel=spec.get("compression_level", 1)) as tar:
        for path in sorted((work / "results").rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("results must contain regular files/directories: " + str(path))
            tar.add(path, arcname=path.relative_to(work / "results").as_posix(), recursive=False)
    result["timings_seconds"]["archive"] = time.monotonic() - phase
    result.update(archive_sha256=digest(archive), archive_bytes=archive.stat().st_size)
    phase = time.monotonic()
    publish(archive, remote / "results.tar.gz")
    result["timings_seconds"]["publish"] = time.monotonic() - phase
    result["timings_seconds"]["total_before_receipt"] = time.monotonic() - started
    receipt = work / "status.json"
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    publish(receipt, remote / "status.json")
    if pooled:
        for parent, _, _ in os.walk(code):
            Path(parent).chmod(Path(parent).stat().st_mode | 0o700)
    shutil.rmtree(work)
    print(json.dumps(result), flush=True)
    return result["exit_code"]


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("worker must run inside a Slurm allocation")
    sys.exit(execute(sys.argv[1]))
