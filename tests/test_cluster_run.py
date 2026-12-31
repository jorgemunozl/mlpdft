"""scripts/cluster_run.sh and the SLURM job file, on stand-ins for the cluster's commands."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUBS = {
    "sbatch": 'n=$(( $(cat "$T/next" 2>/dev/null || echo 1000) + 1 )); echo $n > "$T/next"\n'
              '[ -f "$T/refuse" ] && { echo "refused" >&2; exit 1; }\n'
              'echo "$n $*" >> "$T/sbatch.log"; echo "$n PENDING" >> "$T/queue"; echo "$n"\n',
    "squeue": '[ -f "$T/squeue_down" ] && exit 1\n[ -f "$T/queue" ] || exit 0\n'
              'case "$*" in *%T*) cat "$T/queue" ;; *) cut -d" " -f1 "$T/queue" ;; esac\n',
    "sinfo": 'echo "gpu:a40:4(S:0-1)"\n',
    "uv": "true\n",
    "curl": '[ ! -f "$T/no_internet" ]\n',
    "nvidia-smi": "echo stub\n",
}


@unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "needs bash and git")
class ClusterRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.t = Path(tmp.name)
        self.repo = self.t / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.t / "home").mkdir()
        (self.t / "bin").mkdir()
        for name in ("cluster_run.sh", "slurm_shift_ladder.sbatch"):
            shutil.copy(ROOT / "scripts" / name, self.repo / "scripts" / name)
        self.script("stage_offline.sh", 'echo staged >> "$T/stage.log"; [ ! -f "$T/stage_fails" ]\n')
        self.script("upload_results.sh", 'echo "$1" >> "$T/upload.log"\n')
        self.script("run_shift_ladder.sh", 'exit "$(cat "$T/run_status")"\n')
        for name, body in STUBS.items():
            path = self.t / "bin" / name
            path.write_text("#!/bin/bash\n" + body)
            path.chmod(0o755)
        self.env = {**os.environ, "T": str(self.t), "HOME": str(self.t / "home"),
                    "PATH": f"{self.t / 'bin'}:{os.environ['PATH']}", "ACCOUNT": "a", "PARTITION": "p",
                    "HF_READ_TOKEN": "hf_read", "HF_UPLOAD_TOKEN": "hf_upload"}
        for key in ("GPU", "OFFLINE", "SETUP_ONLY"):
            self.env.pop(key, None)
        subprocess.run("git init -q && git -c user.email=t@t -c user.name=t commit -q --allow-empty -m x",
                       shell=True, cwd=self.repo, check=True, env=self.env)

    def script(self, name, body):
        (self.repo / "scripts" / name).write_text(body)

    def run_it(self, *args):
        return subprocess.run(["bash", "scripts/cluster_run.sh", *args], cwd=self.repo, env=self.env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)

    def lines(self, name):
        path = self.t / name
        return path.read_text().splitlines() if path.exists() else []

    def leave_queue(self, *jobs):
        keep = [x for x in self.lines("queue") if jobs and int(x.split()[0]) not in jobs]
        (self.t / "queue").write_text("".join(f"{x}\n" for x in keep))

    def log(self, run_id, failed="none", not_run="none"):
        folder = self.repo / "run_outputs" / run_id / "train"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder.parent / "run.log", "a") as handle:
            handle.write(f"failed: {failed}\nnot run: {not_run}\n")

    def row(self, out, run_id):
        return next(x for x in out.stdout.splitlines() if x.startswith(run_id + " "))

    def test_first_run_chains_the_nodes_after_the_smoke_check(self):
        out = self.run_it()
        self.assertEqual(out.returncode, 0, out.stderr)
        jobs = self.lines("sbatch.log")
        self.assertEqual(len(jobs), 12)
        self.assertNotIn("afterok", jobs[0])
        self.assertTrue(all("--dependency=afterok:1001 --kill-on-invalid-dep=yes" in j for j in jobs[1:]))
        self.assertTrue(all("--gres=gpu:a40:1" in j for j in jobs))
        self.run_it()
        self.assertEqual(len(self.lines("sbatch.log")), 12)

    def test_failed_staging_submits_nothing_and_is_retried(self):
        (self.t / "stage_fails").touch()
        out = self.run_it()
        self.assertEqual(out.returncode, 1)
        self.assertIn("no job was submitted", out.stderr)
        self.assertEqual(self.lines("sbatch.log"), [])
        (self.t / "stage_fails").unlink()
        self.assertEqual(self.run_it().returncode, 0)
        self.assertEqual(len(self.lines("sbatch.log")), 12)

    def test_failed_smoke_check_blocks_the_nodes_until_restart(self):
        self.run_it()
        self.assertEqual(self.run_it("--restart").returncode, 1)  # still queued
        self.leave_queue()
        self.log("smoke-cluster", failed="snapshots (exit 1)")
        out = self.run_it()
        self.assertIn("The smoke check did not pass", out.stdout)
        self.assertIn("cancelled: smoke check did not pass", self.row(out, "L250-s1"))
        self.assertEqual(len(self.lines("sbatch.log")), 12)
        out = self.run_it("--restart")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(len(self.lines("sbatch.log")), 24)
        self.assertEqual(len(self.lines("stage.log")), 2)
        self.assertIn("pending", self.row(out, "smoke-cluster"))

    def test_ended_nodes_are_uploaded_resubmitted_or_reported(self):
        self.run_it()
        self.log("smoke-cluster")
        self.log("L250-s1")
        self.log("L500-s1", not_run="committee (stopped at the deadline)")
        self.log("L1536-s1", failed="mhc (exit 1)")
        self.leave_queue(1001, 1002, 1003, 1004)
        out = self.run_it()
        self.assertRegex(self.row(out, "L250-s1"), r"done +yes$")
        self.assertIn("stopped early, resubmitted", self.row(out, "L500-s1"))
        self.assertRegex(self.row(out, "L1536-s1"), r"failed: mhc \(exit 1\) +yes$")
        self.assertEqual(len(self.lines("sbatch.log")), 13)
        for job in (1013, 1014):  # killed without final lines: tries 2 and 3
            self.leave_queue(job)
            out = self.run_it()
        self.assertIn("stopped, not resubmitted", self.row(out, "L500-s1"))
        self.assertEqual(len(self.lines("sbatch.log")), 14)

    def test_slurm_errors_are_not_mistaken_for_ended_jobs(self):
        self.run_it()
        self.log("smoke-cluster")
        (self.t / "squeue_down").touch()
        self.assertEqual(self.run_it().returncode, 1)
        (self.t / "squeue_down").unlink()
        self.leave_queue(1001, 1002)
        (self.t / "refuse").touch()
        self.assertIn("SLURM refused a new job", self.row(self.run_it(), "L250-s1"))
        (self.t / "refuse").unlink()
        self.assertIn("resubmitted", self.row(self.run_it(), "L250-s1"))

    def job(self, status):
        (self.t / "run_status").write_text(str(status))
        env = {**self.env, "NODE_ENV": "x.env", "RUN_ID": "L250-s1", "SLURM_JOB_ID": "7",
               "SLURM_SUBMIT_DIR": str(self.repo), "DEADLINE_MINUTES": "60"}
        return subprocess.run(["bash", "scripts/slurm_shift_ladder.sbatch"], cwd=self.repo, env=env,
                              capture_output=True, text=True, timeout=60)

    def test_job_uploads_through_the_proxy_and_keeps_its_exit_status(self):
        for status in (0, 1):
            self.assertEqual(self.job(status).returncode, status)
        self.assertEqual(self.lines("upload.log"), ["L250-s1", "L250-s1"])
        (self.t / "no_internet").touch()
        out = self.job(0)
        self.assertEqual(out.returncode, 0)
        self.assertIn("no upload from the compute node", out.stdout)
        self.assertEqual(len(self.lines("upload.log")), 2)


if __name__ == "__main__":
    unittest.main()
