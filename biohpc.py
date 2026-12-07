#!/usr/bin/env python3
"""Incubyte's small, persistent BioHPC client. Python standard library only."""
import argparse
import concurrent.futures
import datetime as dt
import fcntl
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("BIOHPC_CONFIG", "~/.config/biohpc/config.json")).expanduser()
DEFAULTS = {"host": "biohpc", "remote_root": "/work/SCCC/s441857/incubyte",
            "cache": "/srv/lab-next/work/biohpc", "partition": "256GBv2",
            "scratch_root": "/tmp", "max_source_mb": 128, "compression_level": 1,
            "ssh_control_dir": "~/.cache/biohpc/ssh", "ssh_control_persist": 120,
            "download_streams": 4, "parallel_min_mb": 64}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
EXCLUDE = {".git", ".env", ".env.*", ".ssh", ".aws", ".credentials", ".venv", "venv",
           "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
           "data", "datasets", "outputs", "results", "analysis", "runs", "run", "logs"}
NETWORK_FS = {"cifs", "smb3", "nfs", "nfs4", "gpfs", "lustre", "fuse.sshfs", "ceph"}


def fail(message):
    raise ValueError(message)


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config():
    cfg = {**DEFAULTS, **(load_json(CONFIG) if CONFIG.exists() else {})}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", cfg["host"]):
        fail("host must be an SSH alias or hostname")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", cfg["remote_root"]):
        fail("remote_root must be an absolute path without shell metacharacters")
    if ".." in PurePosixPath(cfg["remote_root"]).parts or cfg["remote_root"] == "/":
        fail("remote_root must name a dedicated directory")
    cfg["cache"] = str(Path(cfg["cache"]).expanduser().resolve())
    if type(cfg["download_streams"]) is not int or not 1 <= cfg["download_streams"] <= 8:
        fail("download_streams must be between 1 and 8")
    if type(cfg["compression_level"]) is not int or not 0 <= cfg["compression_level"] <= 9:
        fail("compression_level must be between 0 and 9")
    return cfg


def run(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def ssh_options(cfg, multiplex=True):
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "Compression=no",
               "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
    if multiplex:
        sockets = Path(cfg.get("ssh_control_dir", DEFAULTS["ssh_control_dir"])).expanduser()
        sockets.mkdir(parents=True, exist_ok=True, mode=0o700)
        sockets.chmod(0o700)
        if len(str(sockets / ("x" * 40))) > 100:
            fail("ssh_control_dir is too long for a Unix control socket")
        options += ["-o", "ControlMaster=auto", "-o", "ControlPersist=" + str(cfg.get("ssh_control_persist", 120)),
                    "-o", "ControlPath=" + str(sockets / "%C")]
    else:
        options += ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
    return options


def ssh(cfg, command, **kwargs):
    return run(["ssh", *ssh_options(cfg), cfg["host"], command], **kwargs)


def rsync(cfg, source, target, *, dry_run=False, ignore_existing=False, relative=False):
    argv = ["rsync", "-rtp", "--safe-links", "--protect-args", "--partial",
            "--partial-dir=.rsync-partial", "--info=stats1", "-e",
            shlex.join(["ssh", *ssh_options(cfg)])]
    if relative:
        argv.append("--relative")
    if dry_run:
        argv += ["--dry-run", "--itemize-changes"]
    if ignore_existing:
        argv.append("--ignore-existing")
    sources = source if isinstance(source, list) else [source]
    return run(argv + ["--", *sources, target])


def parallel_download(cfg, remote, target, size, checksum, streams):
    """Range-read an immutable published archive over independent SSH transports."""
    begin = time.monotonic()
    if target.exists() and target.stat().st_size == size and sha256(target) == checksum:
        return {"streams": 0, "cache_hit": True, "bytes": size, "seconds": time.monotonic() - begin}
    parts = target.with_name(target.name + ".parts-" + checksum[:16] + "-s" + str(streams))
    parts.mkdir(mode=0o700, exist_ok=True)
    width = (size + streams - 1) // streams
    ranges = [(i, i * width, min(width, size - i * width)) for i in range(streams) if i * width < size]
    cached = sum(count for index, _, count in ranges
                 if (parts / str(index)).exists() and (parts / str(index)).stat().st_size == count)
    if shutil.disk_usage(target.parent).free < 2 * size - cached:
        fail("insufficient space for parallel archive assembly; use --streams 1")

    def receive(item):
        index, offset, count = item
        part = parts / str(index)
        if part.exists() and part.stat().st_size == count:
            return
        temporary = part.with_suffix(".tmp")
        command = "exec dd " + shlex.quote("if=" + remote) + f" bs=4194304 iflag=skip_bytes,count_bytes skip={offset} count={count} status=none"
        with temporary.open("wb") as out:
            run(["ssh", *ssh_options(cfg, multiplex=False), cfg["host"], command], stdout=out, stderr=subprocess.PIPE)
        if temporary.stat().st_size != count:
            fail(f"short archive range {index}; retry fetch")
        os.replace(temporary, part)

    with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as pool:
        list(pool.map(receive, ranges))
    temporary = target.with_suffix(target.suffix + ".parallel.tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as out:
        for index, _, _ in ranges:
            with (parts / str(index)).open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                    out.write(block)
    if digest.hexdigest() != checksum:
        temporary.unlink()
        shutil.rmtree(parts)
        fail("parallel result archive checksum mismatch; retry fetch")
    os.replace(temporary, target)
    shutil.rmtree(parts)
    elapsed = time.monotonic() - begin
    return {"streams": len(ranges), "cache_hit": False, "bytes": size, "seconds": elapsed,
            "MiB_per_second": size / 2**20 / elapsed}


def local_path(path):
    """Refuse network mounts before walking a tree or creating a cache."""
    path = Path(path).expanduser().resolve()
    existing = path
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    result = subprocess.run(["findmnt", "-n", "-o", "FSTYPE", "-T", str(existing)],
                            text=True, capture_output=True, check=True)
    if result.stdout.strip() in NETWORK_FS:
        fail(f"{path} is on {result.stdout.strip()}; use a local working copy or direct SSH transfer")
    return path


def relative_target(value):
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or p == PurePosixPath("."):
        fail(f"target must be a nonempty relative path: {value!r}")
    return str(p)


def validate_spec(raw, base, cfg):
    allowed = {"name", "source", "command", "tasks", "workers", "partition", "cpus", "memory", "time",
               "account", "array", "inputs", "env", "exclude", "scratch_root", "min_free_gb", "compression_level"}
    if set(raw) - allowed:
        fail(f"unknown spec fields: {sorted(set(raw) - allowed)}")
    spec = {"name": "run", "source": ".", "partition": cfg["partition"], "cpus": 4,
            "memory": "8G", "time": "00:10:00", "inputs": [], "env": {}, "exclude": [],
            "scratch_root": cfg["scratch_root"], "min_free_gb": 1,
            "compression_level": cfg.get("compression_level", 1), **raw}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", spec["name"]):
        fail("name must be 1-40 letters, digits, underscores or hyphens")
    if ("command" in spec) == ("tasks" in spec):
        fail("provide exactly one of command or tasks")
    commands = spec.get("tasks", [spec.get("command")])
    if not isinstance(commands, list) or not commands or any(
            not isinstance(c, list) or not c or any(not isinstance(x, str) or "\0" in x for x in c) for c in commands):
        fail("command must be an argv array; tasks must be a nonempty list of argv arrays")
    if type(spec["cpus"]) is not int or spec["cpus"] < 1:
        fail("cpus must be a positive integer")
    spec.setdefault("workers", min(spec["cpus"], len(commands)))
    if type(spec["workers"]) is not int or not 1 <= spec["workers"] <= min(spec["cpus"], len(commands)):
        fail("workers must not exceed cpus or the number of tasks")
    spec["threads_per_task"] = spec["cpus"] // spec["workers"]
    if type(spec["compression_level"]) is not int or not 0 <= spec["compression_level"] <= 9:
        fail("compression_level must be between 0 and 9")
    if not isinstance(spec["memory"], str) or not re.fullmatch(r"[1-9][0-9]*[KMGTP]?", spec["memory"]):
        fail("memory must be a Slurm amount such as 8G")
    if not re.fullmatch(r"(?:[0-9]+-)?[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]", spec["time"]):
        fail("time must use [days-]hours:minutes:seconds")
    for key in ("partition", "account"):
        if key in spec and not re.fullmatch(r"[A-Za-z0-9_.-]+", spec[key]):
            fail(f"invalid {key}")
    if "array" in spec:
        match = re.fullmatch(r"([0-9]+)-([0-9]+)%([1-9][0-9]*)", spec["array"])
        if not match or int(match[1]) > int(match[2]):
            fail("array must use START-END%CONCURRENCY, e.g. 0-7%2")
    if not isinstance(spec["env"], dict) or any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or not isinstance(v, str) or "\0" in v
            for k, v in spec["env"].items()):
        fail("env must map environment variable names to strings")
    for name in THREAD_VARS:
        if name in spec["env"] and (not spec["env"][name].isdigit() or not 1 <= int(spec["env"][name]) <= spec["threads_per_task"]):
            fail(f"{name} exceeds the per-task CPU budget ({spec['threads_per_task']})")
    blas = max(int(spec["env"].get(name, "1")) for name in
               ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"))
    omp = int(spec["env"].get("OMP_NUM_THREADS", str(spec["threads_per_task"] // blas)))
    if omp * blas > spec["threads_per_task"]:
        fail("OpenMP × BLAS threads exceeds the per-task CPU budget")
    if not isinstance(spec["exclude"], list) or any(not isinstance(x, str) for x in spec["exclude"]):
        fail("exclude must be a list of path patterns")
    if not isinstance(spec["min_free_gb"], (int, float)) or spec["min_free_gb"] < 0:
        fail("min_free_gb must be nonnegative")
    if not isinstance(spec["scratch_root"], str) or not spec["scratch_root"].startswith("/"):
        fail("scratch_root must be an absolute node-local directory")
    if not isinstance(spec["inputs"], list):
        fail("inputs must be a list of source/target objects")
    targets = []
    for entry in spec["inputs"]:
        if set(entry) != {"source", "target"} or not isinstance(entry["source"], str) or not entry["source"].startswith("/"):
            fail("each input needs an absolute remote source and a relative target")
        target = relative_target(entry["target"])
        if any(target == t or target.startswith(t + "/") or t.startswith(target + "/") for t in targets):
            fail("input targets must not overlap")
        targets.append(target)
    spec["source"] = str(local_path(base / Path(spec["source"]).expanduser()))
    if not Path(spec["source"]).is_dir():
        fail("source must be a local directory")
    return spec


def pack_source(spec, cfg):
    cache = local_path(cfg["cache"])
    objects = cache / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    root = Path(spec["source"])
    if root == cache or cache in root.parents:
        fail("source must be outside the client cache")
    patterns = EXCLUDE | set(spec["exclude"])
    total, count = 0, 0
    limit = cfg["max_source_mb"] * 1024 * 1024
    fd, filename = tempfile.mkstemp(prefix="pack-", suffix=".tmp", dir=objects)
    try:
        with os.fdopen(fd, "wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="", compresslevel=spec.get("compression_level", 1)) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as archive:
                for parent, dirs, names in os.walk(root, followlinks=False):
                    def included(name):
                        path = Path(parent) / name
                        rel = path.relative_to(root).as_posix()
                        return path != cache and not any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel, p) for p in patterns)
                    dirs[:] = sorted(d for d in dirs if included(d))
                    for name in dirs + sorted(n for n in names if included(n)):
                        path = Path(parent) / name
                        if path.is_symlink():
                            fail(f"source symlink {path}: exclude it or use an explicit input")
                        if path.is_dir():
                            continue
                        if not path.is_file():
                            fail(f"not a regular source file: {path}")
                        total += path.stat().st_size
                        count += 1
                        if total > limit:
                            fail(f"source exceeds {cfg['max_source_mb']} MiB; exclude data and reference it through inputs")
                        info = archive.gettarinfo(str(path), arcname=path.relative_to(root).as_posix())
                        info.uid = info.gid = info.mtime = 0
                        info.uname = info.gname = ""
                        with path.open("rb") as contents:
                            archive.addfile(info, contents)
        digest = sha256(filename)
        target = objects / (digest + ".tar.gz")
        os.replace(filename, target)
        return target, {"sha256": digest, "files": count, "uncompressed_bytes": total}
    finally:
        if os.path.exists(filename):
            os.unlink(filename)


def batch_script(spec, remote):
    lines = ["#!/bin/bash", f"#SBATCH --job-name={spec['run_id']}", "#SBATCH --nodes=1",
             "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={spec['cpus']}",
             f"#SBATCH --mem={spec['memory']}", f"#SBATCH --time={spec['time']}",
             f"#SBATCH --partition={spec['partition']}", f"#SBATCH --chdir={remote}",
             f"#SBATCH --output={remote}/slurm-%A_%a.log", "#SBATCH --signal=B:TERM@60"]
    for key in ("account", "array"):
        if key in spec:
            lines.append(f"#SBATCH --{key}={spec[key]}")
    lines += ["set -euo pipefail", "umask 077", "export TERM=dumb",
              f"exec python3 {shlex.quote(remote + '/worker.py')} {shlex.quote(remote + '/manifest.json')}", ""]
    return "\n".join(lines)


def plan(spec_path, cfg):
    path = Path(spec_path).resolve()
    spec = validate_spec(load_json(path), path.parent, cfg)
    bundle, identity = pack_source(spec, cfg)
    run_id = spec["name"] + "-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    remote = cfg["remote_root"].rstrip("/") + "/runs/" + run_id
    spec.update(run_id=run_id, source_bundle=cfg["remote_root"].rstrip("/") + "/objects/" + bundle.name,
                source_identity=identity, remote_run=remote)
    directory = Path(cfg["cache"]) / "runs" / run_id
    directory.mkdir(parents=True)
    write_json(directory / "manifest.json", spec)
    shutil.copyfile(HERE / "worker.py", directory / "worker.py")
    (directory / "batch.sh").write_text(batch_script(spec, remote))
    write_json(directory / "client.json", {"run_id": run_id, "host": cfg["host"],
               "remote_run": remote, "bundle": str(bundle), "state": "planned"})
    print(json.dumps({"run_id": run_id, "state": "planned", "directory": str(directory),
                      "source": identity, "batch": str(directory / "batch.sh")}, indent=2), flush=True)
    return run_id


def record(run_id, cfg):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        fail("invalid run ID")
    directory = local_path(cfg["cache"]) / "runs" / run_id
    meta = load_json(directory / "client.json")
    if meta["host"] != cfg["host"]:
        fail("this run belongs to a different SSH host")
    return directory, meta


def submit(run_id, cfg):
    directory, meta = record(run_id, cfg)
    with (directory / "client.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = load_json(directory / "client.json")
        if meta.get("job_id"):
            print(json.dumps(meta, indent=2))
            return
        remote = meta["remote_run"]
        q = shlex.quote
        # Uploads are resumable; content-addressed source objects are reused.
        ssh(cfg, "umask 077; mkdir -p " + q(remote) + " " + q(str(PurePosixPath(remote).parents[1] / "objects")))
        # Never replace a submitted worker or manifest, even when a previous SSH reply was lost.
        cache = Path(cfg["cache"])
        paths = [str(cache) + "/./" + str(Path(meta["bundle"]).relative_to(cache))]
        paths += [str(cache) + "/./" + str((directory / name).relative_to(cache))
                  for name in ("manifest.json", "worker.py", "batch.sh")]
        rsync(cfg, paths, cfg["host"] + ":" + str(PurePosixPath(remote).parents[1]) + "/",
              ignore_existing=True, relative=True)
        command = (f"set -eu; cd {q(remote)}; "
                   "if test -s job.id; then cat job.id; "
                   "elif mkdir submit.lock 2>/dev/null; then "
                   "if sbatch --parsable batch.sh > job.id.tmp; then "
                   "mv job.id.tmp job.id; cat job.id; "
                   "else echo 'Submission failed or uncertain; inspect job.id.tmp and squeue before retrying.' >&2; exit 1; fi; "
                   "else echo 'Submission uncertain: inspect this run and squeue; not resubmitting.' >&2; exit 2; fi")
        meta["state"] = "submitting"
        write_json(directory / "client.json", meta)
        reply = ssh(cfg, command, capture_output=True).stdout
        matches = re.findall(r"(?m)^([0-9]+)(?:;[A-Za-z0-9_.-]+)?$", reply.strip())
        if len(matches) != 1:
            fail("submission reply was ambiguous; retry submit with the same run ID to recover its remote receipt")
        meta.update(state="submitted", job_id=matches[0])
        write_json(directory / "client.json", meta)
        print(json.dumps(meta, indent=2))


def safe_unpack(archive_path, target):
    # Also used for fetched results: no links, devices, absolute paths or traversal.
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            p = PurePosixPath(member.name)
            if p.is_absolute() or ".." in p.parts or not (member.isfile() or member.isdir()):
                fail(f"unsafe archive member: {member.name}")
        for member in members:
            destination = target / member.name
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                destination.chmod(member.mode & 0o777)


def fetch(args, cfg):
    directory, _ = record(args.run_id, cfg)
    suffix = "" if args.task is None else "-" + str(args.task)
    with (directory / ("fetch" + suffix + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return fetch_locked(args, cfg)


def fetch_locked(args, cfg):
    directory, meta = record(args.run_id, cfg)
    spec = load_json(directory / "manifest.json")
    remote = meta["remote_run"]
    if "array" in spec:
        if args.task is None:
            fail("array run: select a task with --task INDEX")
        low, high = map(int, spec["array"].split("%")[0].split("-"))
        if not low <= args.task <= high:
            fail("task index is outside this array")
        remote += "/tasks/" + str(args.task)
        directory = directory / "tasks" / str(args.task)
    elif args.task is not None:
        fail("--task is only valid for an array run")
    directory.mkdir(parents=True, exist_ok=True)
    # Completion receipt is published only after the archive is safely copied.
    rsync(cfg, cfg["host"] + ":" + remote + "/status.json", str(directory) + "/")
    status = load_json(directory / "status.json")
    archive = directory / "results.tar.gz"
    streams = getattr(args, "streams", None) or cfg.get("download_streams", 4)
    if not 1 <= streams <= 8:
        fail("streams must be between 1 and 8")
    begin = time.monotonic()
    if streams > 1 and status["archive_bytes"] >= cfg.get("parallel_min_mb", 64) * 2**20:
        transfer = parallel_download(cfg, remote + "/results.tar.gz", archive,
                                     status["archive_bytes"], status["archive_sha256"], streams)
    else:
        rsync(cfg, cfg["host"] + ":" + remote + "/results.tar.gz", str(directory) + "/")
        if sha256(archive) != status["archive_sha256"]:
            fail("result archive checksum mismatch; retry fetch")
        transfer = {"streams": 1, "bytes": status["archive_bytes"], "seconds": time.monotonic() - begin}
    write_json(directory / "transfer.json", transfer)
    target = local_path(args.to) if args.to else directory / "results"
    receipt = target / ".biohpc-receipt.json"
    if target.exists():
        if receipt.exists() and load_json(receipt).get("archive_sha256") == status["archive_sha256"]:
            print(json.dumps({"results": str(target), **status}, indent=2))
            return
        fail(f"destination already exists: {target}; choose a new --to directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".fetch-", dir=target.parent))
    try:
        safe_unpack(archive, stage)
        write_json(stage / ".biohpc-receipt.json", status)
        os.rename(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps({"results": str(target), **status}, indent=2))


def status(args, cfg):
    if not args.run_id:
        ssh(cfg, 'squeue -u "$USER" -o "%.20i %.35j %.10T %.12P %.8C %.10M %R"')
        return
    _, meta = record(args.run_id, cfg)
    job = meta.get("job_id")
    if not job:
        print(json.dumps(meta, indent=2))
        return
    ssh(cfg, "squeue -j " + job + " -o '%.20i %.35j %.10T %.12P %.10M %R'; "
        "sacct -j " + job + " --format=JobID,State,ExitCode,Elapsed,MaxRSS -P")


def doctor(cfg):
    cache = local_path(cfg["cache"])
    existing = cache
    while not existing.exists():
        existing = existing.parent
    print(json.dumps({"config": str(CONFIG), **cfg, "local_free_gb": round(shutil.disk_usage(existing).free / 2**30, 1),
                      "local_tools": {x: shutil.which(x) for x in ("ssh", "rsync", "findmnt", "python3")}}, indent=2), flush=True)
    ssh(cfg, 'hostname; python3 --version; command -v rsync; command -v sbatch; '
        'sinfo -h -o "%P|%a|%l|%D|%c|%m"; '
        'squeue -u "$USER" -h -o "%i|%j|%T|%P"')


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="check local cache, SSH, scheduler and current jobs")
    for action in ("plan", "run"):
        p = sub.add_parser(action, help="prepare a run" if action == "plan" else "prepare and submit a new run")
        p.add_argument("spec", help="JSON job specification")
    p = sub.add_parser("submit", help="submit a prepared run, or recover its existing job ID")
    p.add_argument("run_id")
    p = sub.add_parser("status", help="show live scheduler state")
    p.add_argument("run_id", nargs="?")
    p = sub.add_parser("fetch", help="retrieve and verify one completed result archive")
    p.add_argument("run_id")
    p.add_argument("--task", type=int)
    p.add_argument("--to")
    p.add_argument("--streams", type=int, choices=range(1, 9), help="independent SSH streams for large result archives (default: 4)")
    for action in ("push", "pull"):
        p = sub.add_parser(action, help="incremental transfer over SSH; never deletes destination files")
        p.add_argument("source")
        p.add_argument("target")
        p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg = config()
    if args.action == "doctor":
        doctor(cfg)
    elif args.action in ("plan", "run"):
        run_id = plan(args.spec, cfg)
        if args.action == "run":
            submit(run_id, cfg)
    elif args.action == "submit":
        submit(args.run_id, cfg)
    elif args.action == "status":
        status(args, cfg)
    elif args.action == "fetch":
        fetch(args, cfg)
    else:
        remote = args.target if args.action == "push" else args.source
        if not remote.startswith("/") or "\0" in remote or "\n" in remote:
            fail("remote path must be absolute")
        if args.action == "push":
            source = str(local_path(args.source)) + ("/" if args.source.endswith("/") else "")
            rsync(cfg, source, cfg["host"] + ":" + remote, dry_run=args.dry_run)
        else:
            target = str(local_path(args.target)) + ("/" if args.target.endswith("/") else "")
            rsync(cfg, cfg["host"] + ":" + remote, target, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"biohpc: {exc}", file=sys.stderr)
        sys.exit(1)
