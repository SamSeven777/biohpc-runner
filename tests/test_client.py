import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import shutil
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import biohpc


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="biohpc-tests-")
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "job.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "p=Path(os.environ['BIOHPC_OUTPUT_DIR'])\n"
            "assert Path('data/input.txt').read_text() == 'input data'\n"
            "(p/'answer.txt').write_text('42')\nprint('worked')\n"
        )
        self.input = self.root / "input.txt"
        self.input.write_text("input data")
        self.cfg = {**biohpc.DEFAULTS, "host": "biohpc-test", "cache": str(self.root / "cache"),
                    "remote_root": str(self.root / "remote"), "ssh_control_dir": str(self.root / "ssh")}
        self.raw = {"name": "test", "source": str(self.source), "cpus": 1, "min_free_gb": 0,
                    "command": ["python3", "job.py"],
                    "inputs": [{"source": str(self.input), "target": "data/input.txt"}]}
        self.spec = self.root / "spec.json"
        self.spec.write_text(json.dumps(self.raw))
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # Real rsync and a real worker process, with only the SSH/Slurm boundary replaced.
        self.tool("ssh", """import subprocess, sys
args=sys.argv[1:]
while args and args[0].startswith('-'):
    option=args.pop(0)
    if option in ('-o','-p','-l','-i'): args.pop(0)
assert args.pop(0)=='biohpc-test', args
sys.exit(subprocess.call(args[0], shell=True) if len(args)==1 else subprocess.call(args))
""")
        self.tool("sbatch", """import json, os, subprocess, sys
from pathlib import Path
with Path('submissions').open('a') as f: f.write('12345\\n')
spec=json.loads(Path('manifest.json').read_text())
tasks=[None]
if 'array' in spec:
    low,high=map(int,spec['array'].split('%')[0].split('-'))
    tasks=list(range(low,high+1))
with Path('fake-slurm.log').open('w') as log:
    for task in tasks:
        env={**os.environ,'SLURM_JOB_ID':'12345'}
        if task is not None: env['SLURM_ARRAY_TASK_ID']=str(task)
        subprocess.run(['bash', sys.argv[-1]], env=env, stdout=log, stderr=log)
print('12345')
""")
        self.env = patch.dict(os.environ, {"PATH": str(self.bin) + ":" + os.environ["PATH"]})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def tool(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env python3\n" + body)
        path.chmod(0o755)

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run_id = biohpc.plan(self.spec, self.cfg)
        return run_id, Path(self.cfg["cache"]) / "runs" / run_id

    def test_end_to_end_submission_disconnect_recovery_and_verified_fetch(self):
        run_id, directory = self.prepare()
        biohpc.submit(run_id, self.cfg)
        meta = biohpc.load_json(directory / "client.json")
        remote = Path(meta["remote_run"])
        self.assertEqual(meta["job_id"], "12345")
        status = biohpc.load_json(remote / "status.json")
        self.assertEqual(status["exit_code"], 0)
        self.assertFalse(Path(status["scratch"]).exists())
        # Simulate losing the successful SSH response, while the remote job receipt survives.
        meta.pop("job_id")
        meta["state"] = "submitting"
        biohpc.write_json(directory / "client.json", meta)
        biohpc.submit(run_id, self.cfg)
        self.assertEqual((remote / "submissions").read_text().splitlines(), ["12345"])
        args = argparse.Namespace(run_id=run_id, task=None, to=None)
        biohpc.fetch(args, self.cfg)
        self.assertEqual((directory / "results/outputs/answer.txt").read_text(), "42")
        self.assertIn("worked", (directory / "results/stdout.log").read_text())
        biohpc.fetch(args, self.cfg)  # Idempotent retrieval.

    def test_failed_command_preserves_logs_and_partial_results(self):
        self.raw["command"] = ["bash", "-c", 'echo partial > "$BIOHPC_OUTPUT_DIR/partial"; echo problem >&2; exit 7']
        self.spec.write_text(json.dumps(self.raw))
        run_id, directory = self.prepare()
        biohpc.submit(run_id, self.cfg)
        biohpc.fetch(argparse.Namespace(run_id=run_id, task=None, to=None), self.cfg)
        self.assertEqual(biohpc.load_json(directory / "status.json")["exit_code"], 7)
        self.assertEqual((directory / "results/outputs/partial").read_text().strip(), "partial")
        self.assertIn("problem", (directory / "results/stderr.log").read_text())

    def test_uncertain_submission_refuses_duplicate(self):
        run_id, directory = self.prepare()
        remote = Path(biohpc.load_json(directory / "client.json")["remote_run"])
        (remote / "submit.lock").mkdir(parents=True)
        with self.assertRaises(subprocess.CalledProcessError):
            biohpc.submit(run_id, self.cfg)
        self.assertFalse((remote / "submissions").exists())

    def test_array_results_are_isolated_and_selectable(self):
        self.raw["array"] = "0-1%1"
        self.raw["command"] = ["bash", "-c", 'echo "$SLURM_ARRAY_TASK_ID" > "$BIOHPC_OUTPUT_DIR/task"']
        self.spec.write_text(json.dumps(self.raw))
        run_id, directory = self.prepare()
        biohpc.submit(run_id, self.cfg)
        for index in (0, 1):
            biohpc.fetch(argparse.Namespace(run_id=run_id, task=index, to=None), self.cfg)
            self.assertEqual((directory / f"tasks/{index}/results/outputs/task").read_text().strip(), str(index))
        with self.assertRaises(ValueError):
            biohpc.fetch(argparse.Namespace(run_id=run_id, task=None, to=None), self.cfg)

    def test_result_corruption_is_detected_before_extraction(self):
        run_id, directory = self.prepare()
        biohpc.submit(run_id, self.cfg)
        remote = Path(biohpc.load_json(directory / "client.json")["remote_run"])
        with (remote / "results.tar.gz").open("ab") as stream:
            stream.write(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            biohpc.fetch(argparse.Namespace(run_id=run_id, task=None, to=None), self.cfg)
        self.assertFalse((directory / "results").exists())

    def test_login_thread_settings_do_not_oversubscribe_the_allocation(self):
        self.raw["command"] = ["python3", "-c", "import os; assert os.environ['OMP_NUM_THREADS']=='1'; assert os.environ['OPENBLAS_NUM_THREADS']=='1'"]
        self.spec.write_text(json.dumps(self.raw))
        run_id, directory = self.prepare()
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "64", "OPENBLAS_NUM_THREADS": "64"}):
            biohpc.submit(run_id, self.cfg)
        remote = Path(biohpc.load_json(directory / "client.json")["remote_run"])
        self.assertEqual(biohpc.load_json(remote / "status.json")["exit_code"], 0)

    def test_source_deduplicates_and_excludes_data_and_credentials(self):
        for name in ("data", ".git", ".venv"):
            (self.source / name).mkdir()
            (self.source / name / "big").write_text("excluded")
        (self.source / ".env.production").write_text("excluded")
        spec = biohpc.validate_spec(self.raw, self.root, self.cfg)
        bundle, identity = biohpc.pack_source(spec, self.cfg)
        again, identity2 = biohpc.pack_source(spec, self.cfg)
        self.assertEqual(identity, identity2)
        self.assertEqual(bundle, again)
        with tarfile.open(bundle) as tar:
            self.assertEqual(tar.getnames(), ["job.py"])

    def test_pool_shares_one_input_copy_with_bounded_concurrency_and_private_workdirs(self):
        (self.source / "pool.py").write_text('''import fcntl, json, os, time
from pathlib import Path
tmp=Path(os.environ['TMPDIR'])
state=tmp.parents[2]/'activity.json'
lock=tmp.parents[2]/'activity.lock'
def update(delta):
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        data=json.loads(state.read_text()) if state.exists() else {'active':0,'peak':0}
        data['active']+=delta
        data['peak']=max(data['peak'],data['active'])
        state.write_text(json.dumps(data))
        return data
update(1)
time.sleep(.2)
data=update(-1)
Path('relative-output').write_text(os.environ['BIOHPC_TASK_ID'])
output=Path(os.environ['BIOHPC_OUTPUT_DIR'])
data.update(tmp=str(tmp),cwd=os.getcwd(),input_inode=Path('data/input.txt').stat().st_ino,
            text=Path('data/input.txt').read_text(),relative=Path('relative-output').read_text(),
            threads={key:os.environ[key] for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
(output/'report.json').write_text(json.dumps(data))
''')
        self.raw.pop("command")
        self.raw.update(tasks=[["python3", "pool.py"]] * 4, workers=2, cpus=4)
        self.spec.write_text(json.dumps(self.raw))
        run_id, directory = self.prepare()
        biohpc.submit(run_id, self.cfg)
        biohpc.fetch(argparse.Namespace(run_id=run_id, task=None, to=None), self.cfg)
        status = biohpc.load_json(directory / "status.json")
        self.assertEqual(status["exit_code"], 0)
        reports = [biohpc.load_json(directory / f"results/outputs/tasks/{i}/report.json") for i in range(4)]
        self.assertEqual(max(x["peak"] for x in reports), 2)
        self.assertEqual(len({x["cwd"] for x in reports}), 4)
        self.assertEqual(len({x["tmp"] for x in reports}), 4)
        self.assertEqual(len({x["input_inode"] for x in reports}), 1)
        self.assertEqual([x["relative"] for x in reports], ["0", "1", "2", "3"])
        self.assertTrue(all(x["text"] == "input data" and x["threads"] ==
                            {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"} for x in reports))
        self.assertTrue({"source", "inputs", "commands", "archive", "publish"} <= status["timings_seconds"].keys())

    def test_pool_failure_preserves_other_tasks_results(self):
        self.raw.pop("command")
        self.raw.update(tasks=[["bash", "-c", 'echo ok > "$BIOHPC_OUTPUT_DIR/ok"'],
                               ["bash", "-c", "exit 7"],
                               ["bash", "-c", 'echo ok > "$BIOHPC_OUTPUT_DIR/ok"']], workers=2, cpus=2)
        self.spec.write_text(json.dumps(self.raw))
        run_id, directory = self.prepare()
        biohpc.submit(run_id, self.cfg)
        biohpc.fetch(argparse.Namespace(run_id=run_id, task=None, to=None), self.cfg)
        self.assertEqual(biohpc.load_json(directory / "status.json")["exit_code"], 7)
        for index in (0, 2):
            self.assertEqual((directory / f"results/outputs/tasks/{index}/ok").read_text().strip(), "ok")

    def test_signal_stops_all_active_task_groups_and_pending_tasks(self):
        self.raw.pop("command")
        command = ["python3", "-c", "import os,time; from pathlib import Path; Path(os.environ['BIOHPC_OUTPUT_DIR'],'started').write_text(str(os.getpid())); time.sleep(60)"]
        scratch = self.root / "scratch"
        scratch.mkdir()
        self.raw.update(tasks=[command] * 3, workers=2, cpus=2, scratch_root=str(scratch))
        self.spec.write_text(json.dumps(self.raw))
        run_id, directory = self.prepare()
        meta = biohpc.load_json(directory / "client.json")
        spec = biohpc.load_json(directory / "manifest.json")
        Path(spec["source_bundle"]).parent.mkdir(parents=True)
        shutil.copyfile(meta["bundle"], spec["source_bundle"])
        process = subprocess.Popen([sys.executable, str(directory / "worker.py"), str(directory / "manifest.json")],
                                   env={**os.environ, "SLURM_JOB_ID": "12345"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        markers = []
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                markers = list(scratch.glob("*/results/outputs/tasks/*/started"))
                if len(markers) == 2:
                    break
                time.sleep(.02)
            self.assertEqual(len(markers), 2)
            pids = [int(path.read_text()) for path in markers]
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=8)
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            status = biohpc.load_json(Path(meta["remote_run"]) / "status.json")
            self.assertEqual(status["exit_code"], 143)
            self.assertEqual(status["tasks"][2]["state"], "not_started")
            for pid in pids:
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                process.communicate(timeout=8)

    def test_parallel_ranges_and_cached_download_verify_the_complete_archive(self):
        remote = self.root / "big-file"
        remote.write_bytes(os.urandom(512 * 1024 + 7))
        target = self.root / "download"
        checksum = biohpc.sha256(remote)
        transfer = biohpc.parallel_download(self.cfg, str(remote), target, remote.stat().st_size, checksum, 4)
        self.assertEqual(transfer["streams"], 4)
        self.assertEqual(target.read_bytes(), remote.read_bytes())
        cached = biohpc.parallel_download(self.cfg, str(remote), target, remote.stat().st_size, checksum, 4)
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["streams"], 0)

    def test_corrupted_parallel_ranges_never_replace_the_destination(self):
        remote = self.root / "wrong-file"
        remote.write_bytes(b"wrong" * 1000)
        target = self.root / "download"
        target.write_bytes(b"preserve previous file")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            biohpc.parallel_download(self.cfg, str(remote), target, remote.stat().st_size, "0" * 64, 2)
        self.assertEqual(target.read_bytes(), b"preserve previous file")

    def test_rejects_oversubscribed_pool_and_explicit_thread_override(self):
        raw = {k: v for k, v in self.raw.items() if k != "command"}
        raw.update(tasks=[["true"]] * 4, cpus=4, workers=2)
        for change in ({"workers": 5}, {"env": {"OMP_NUM_THREADS": "3"}}, {"env": {"MKL_NUM_THREADS": "8"}},
                       {"env": {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                biohpc.validate_spec({**raw, **change}, self.root, self.cfg)

    def test_rejects_traversal_and_links_before_extracting(self):
        for name, kind in (("../escape", tarfile.REGTYPE), ("link", tarfile.SYMTYPE)):
            archive = self.root / "bad.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                member = tarfile.TarInfo(name)
                member.type = kind
                member.linkname = "/etc/passwd"
                tar.addfile(member, io.BytesIO())
            with self.assertRaises(ValueError):
                biohpc.safe_unpack(archive, self.root / "extract")
            self.assertFalse((self.root / "escape").exists())

    def test_rejects_network_working_copy_without_traversal(self):
        with patch.object(biohpc.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "cifs\n")):
            with self.assertRaisesRegex(ValueError, "local working copy"):
                biohpc.local_path(self.source)

    def test_rejects_directive_injection_and_overlapping_inputs(self):
        cases = [{"partition": "256GBv2\n#SBATCH --nodes=100"}, {"array": "0-7"},
                 {"inputs": [{"source": "/x", "target": "../escape"}]},
                 {"inputs": [{"source": "/x", "target": "data"}, {"source": "/y", "target": "data/x"}]}]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                biohpc.validate_spec({**self.raw, **change}, self.root, self.cfg)


if __name__ == "__main__":
    unittest.main()
