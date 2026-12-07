# BioHPC client for Incubyte

Incubyte keeps development, source packaging, run receipts and fetched results on its local NVMe. UTSW BioHPC runs scheduled computations on node-local scratch. SSH/rsync carries bounded transfers between them; SMB-mounted trees are not a working directory for this client. No daemon or additional Python package is required.

## Where a run executes

The run ID connects the local source snapshot, the Slurm submission and the returned archive. The two entry points are the [client](biohpc.py) and the [worker](worker.py).

```mermaid
flowchart TD
    subgraph Local["Incubyte · local NVMe"]
        Plan["plan · snapshot code and write batch script"]
        Fetch["fetch · verify checksum and unpack results"]
    end
    subgraph HPC["BioHPC · shared storage and scheduler"]
        Stage["Source archive and run files"]
        Queue["Slurm job"]
        Inputs["Selected dataset paths"]
        Result["Result archive and completion receipt"]
    end
    subgraph Node["Compute node · local scratch"]
        Work["Stage code and inputs, then execute"]
    end
    Plan -->|submit · rsync over SSH| Stage
    Stage -->|sbatch| Queue
    Queue -->|Start worker| Work
    Stage -->|Extract snapshot| Work
    Inputs -->|Copy selected inputs| Work
    Work -->|Publish outputs and logs| Result
    Result -->|Download archive| Fetch
```

## Recovering a lost submission reply

```mermaid
flowchart TD
    Retry["Retry submit with the original run ID"] --> LocalID{"Job ID recorded locally?"}
    LocalID -->|Yes| Return["Return the existing job ID"]
    LocalID -->|No| RemoteID{"Remote job.id present?"}
    RemoteID -->|Yes| Save["Record the remote job ID locally"]
    RemoteID -->|No| Lock{"Can the client acquire submit.lock?"}
    Lock -->|Yes| Submit["Call sbatch and persist its job ID"]
    Submit -->|Receipt returned| Save
    Lock -->|No| Inspect["Inspect job.id.tmp and the Slurm queue"]
```

## Use

```bash
biohpc doctor
biohpc status

# Prepare a source snapshot and inspect the resulting batch.sh without submitting.
biohpc plan /path/to/job.json
biohpc submit RUN_ID
biohpc status RUN_ID
biohpc fetch RUN_ID
biohpc fetch RUN_ID --streams 1   # Single-stream fallback for large archives.

# Or explicitly prepare and submit a new run in one step.
biohpc run /path/to/job.json

# Selected direct transfers; directory contents use the usual trailing slash.
biohpc pull /work/SCCC/s441857/path/to/selected-input/ /local/working-copy/ --dry-run
biohpc push /local/selected-files/ /work/SCCC/s441857/path/to/destination/ --dry-run
```

The transfer commands do not create the remote destination's parent directories and never use `--delete`. Remove `--dry-run` to perform a transfer. Use the CLI's `plan`/`run` workflow for prepared compute jobs.

`plan` prints a run ID and the local batch script. `submit` accepts that exact ID and reuses an existing remote job receipt after a disconnect. **Do not use `run` again to recover a lost response:** it intentionally creates a different run. If submission is uncertain and there is no remote receipt, the remote `submit.lock` prevents another submission; inspect `job.id.tmp` and `squeue` manually before resolving that lock. There is no automatic retry that can launch duplicate work.

## Job specification

Paths in `source` are relative to the JSON file. Input sources are absolute paths on BioHPC, copied into the job's local source directory before execution. Existing datasets stay on BioHPC; only explicitly selected inputs are staged to node-local scratch.

```json
{
  "name": "example",
  "source": "./code",
  "partition": "256GBv2",
  "cpus": 8,
  "memory": "16G",
  "time": "00:30:00",
  "command": ["/remote/environment/bin/python", "analyze.py", "data/input.tsv"],
  "inputs": [
    {"source": "/work/SCCC/s441857/dataset/input.tsv", "target": "data/input.tsv"}
  ],
  "env": {"OPENBLAS_NUM_THREADS": "1"},
  "exclude": ["notebooks", "*.ipynb"],
  "scratch_root": "/tmp",
  "min_free_gb": 2
}
```

Programs should write retained outputs to `os.environ["BIOHPC_OUTPUT_DIR"]`. `BIOHPC_SOURCE_DIR`, `BIOHPC_RUN_ID` and job-local `TMPDIR` are also set. `XDG_CACHE_HOME` points to local scratch; configure any program-specific caches separately. Commands are argument arrays; shell expansion requires an explicit `bash -c` command. Use an existing remote environment or an explicit command that loads one; this client does not copy local virtual environments or ensure remote dependency availability. Node-local input staging uses rsync when installed, with a Python copy fallback on nodes without rsync; direct SSH transfers still require rsync on the transfer hosts.

For independent tasks, add `"array": "0-7%2"`. The program can use `SLURM_ARRAY_TASK_ID`. Each element has separate local scratch and output; fetch with `biohpc fetch RUN_ID --task 0`. Each array element stages its selected inputs independently.

For tasks that share inputs, replace `command` with a `tasks` list and set `workers`:

```json
{
  "name": "shared-input-batch",
  "source": "./code",
  "cpus": 8,
  "memory": "16G",
  "workers": 4,
  "tasks": [
    ["python3", "analyze.py", "--seed", "1"],
    ["python3", "analyze.py", "--seed", "2"],
    ["python3", "analyze.py", "--seed", "3"],
    ["python3", "analyze.py", "--seed", "4"]
  ],
  "inputs": [{"source": "/remote/versioned/input.tsv", "target": "data/input.tsv"}]
}
```

One allocation loads its inputs once. Each task receives a writable private working directory linked to one read-only copy of code and inputs, plus separate output, logs, temporary space and application cache. `BIOHPC_TASK_ID` is the zero-based task index. Write retained output to `BIOHPC_OUTPUT_DIR`; arbitrary working-directory files are temporary. For this example, up to four tasks run together with a budget of two CPU threads each. `workers` defaults to the smaller of CPU count and task count. OpenMP defaults to that budget, BLAS/MKL defaults to one thread, and nested OpenMP is disabled by default. Explicit thread settings and the OpenMP × BLAS product must fit the per-task budget; an explicit BLAS setting reduces the default OpenMP setting. Inherited login settings are replaced. One task failing does not discard other tasks' results. TERM is forwarded to all active process groups, and queued tasks are not launched after interruption. Application code that needs to modify its input tree must instead use an explicit private copy or a single-command job.

Other optional fields: `account`. Defaults are 4 CPUs, 8G, ten minutes, one node, the configured partition, `/tmp`, and 1 GiB free scratch before staging. No Cornell `bioslurm` cluster or scratch GRES assumptions are used. GPU requests are not generated; use site-specific scripts for GPU work until that path has been validated.

## Storage and integrity

- Maintained code: `/srv/lab-next/tools/biohpc/`; launcher: `~/.local/bin/biohpc`.
- Configuration: `~/.config/biohpc/config.json` (or `$BIOHPC_CONFIG`). The existing SSH alias `biohpc` supplies authentication.
- NVMe source objects and run records: `/srv/lab-next/work/biohpc/{objects,runs}/`.
- Remote source objects and run records: `/work/SCCC/s441857/incubyte/{objects,runs}/`.
- Worker scratch: an exclusively created directory under the configured node-local root. Network filesystems are rejected. The free-space check is not a disk reservation or quota request.

Source archives are content addressed with SHA-256, limited to 128 MiB of uncompressed regular files by default, and reused across runs. Source and result archives use gzip level 1 to reduce serial compression time; `compression_level` in a job or the client configuration accepts 0–9. The existing gzip archive format remains readable. Common data/output/environment/cache directories and `.env` files are excluded. Additional exclusions are job-specific. Symlinks and special files in source snapshots are rejected; explicit input directories are copied with symlinks dereferenced, so select only the intended tree. Empty source directories are not included.

The local source archive's checksum is verified before execution. Input provenance records remote path, size and modification time; directory contents are not cryptographically identified. Use immutable or versioned dataset paths when exact data identity matters. The source snapshot, command, resource request, environment overrides, worker script, Slurm script, job ID and result receipt remain in the run record.

Only files written to `BIOHPC_OUTPUT_DIR`, stdout/stderr and the run record are retained. A worker builds one result archive locally, copies it to the shared filesystem, then publishes a completion receipt. Fetch verifies its checksum and extracts to a new local directory; it refuses to overwrite an unrelated destination. A repeat fetch with the same receipt reuses the existing extraction. `--to NEW_DIRECTORY` selects another destination.

SSH control connections are reused for up to 120 seconds through private sockets in `~/.cache/biohpc/ssh`; only this CLI's SSH options change. Submission transfers its source object and run files in one rsync session. Archive transfers do not enable redundant SSH/rsync compression.

In this installation, published result archives of at least 256 MiB use four independent SSH transports by default, based on the measured 256 MiB result transfer. Each reads a disjoint immutable file range; fully received chunks survive an interrupted download, and final assembly must match the published SHA-256 before replacing the local archive. This needs up to twice the archive size in temporary NVMe space. `fetch --streams 1` uses rsync instead. Configuration keys `download_streams` (1–8), `parallel_min_mb`, `ssh_control_dir` and `ssh_control_persist` tune this behavior. Parallel ranges require GNU `dd` on BioHPC. They apply to completed result archives; ordinary `push`/`pull` retain rsync's incremental directory semantics. Multiple multiplexed SSH channels would still share one TCP connection, so bulk range transfers explicitly bypass that control connection.

Worker receipts contain `timings_seconds` for source extraction, input loading, commands, archiving and result publication. `transfer.json` records download time, bytes and stream count. Use those measurements to choose task and transfer concurrency. Synthetic link/compression measurements and a real scheduled task-pool/large-result test are recorded at `/srv/lab-next/work/biohpc/PERFORMANCE.json`; they do not establish a speedup for a research application.

Application failure still publishes available outputs and logs. Slurm is asked to send TERM one minute before the time limit; the worker forwards it to the command process group and attempts final publication. SIGKILL, node failure, a command that ignores TERM, failed archive creation, or failed stage-out can prevent that publication. Large results may need more than the final minute. Scratch is removed only after successful publication; failed publication leaves its path in the Slurm log/traceback or run state where available. This is completion-time aggregation, not periodic checkpointing.

The client does not accelerate BioHPC's shared filesystem itself. It reduces repeated file operations by packaging source, moving active I/O to local storage and returning aggregate results. It does not relocate or alter existing running jobs. Large datasets are not automatically mirrored to Incubyte.

## Verification

```bash
python3 -m unittest discover -s /srv/lab-next/tools/biohpc/tests -v
biohpc plan /srv/lab-next/tools/biohpc/examples/smoke.json
```

The integration tests use real rsync and worker subprocesses with simulated SSH/Slurm. They cover source deduplication/exclusions, failed-command results, array isolation, corruption detection, traversal rejection, refusal of network working copies and recovery after a lost submission response. Task-pool tests verify actual bounded concurrency, one shared input inode, private work/output/tmp directories, thread budgets, failure preservation and signal cleanup. Range tests verify full-file integrity, cache reuse and preservation of a previous destination on corruption. The installed `VERIFICATION.json` records the separate live Slurm validation.
