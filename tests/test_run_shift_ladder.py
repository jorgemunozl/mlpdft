"""scripts/run_shift_ladder.sh: what it reports and returns when a training or its check fails.

The real script with a node's real settings, on a stand-in for Python that
writes the files of each step and returns the status the test asks for.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = r"""#!/bin/bash
# $T/status-<step>-<arm>: exit status of that step (default 0)
if [ "$1" != -m ]; then cat > /dev/null < /dev/stdin; exit 0; fi
module=$2; shift 2
args=("$@")
value() { for ((i = 0; i < ${#args[@]}; i++)); do [ "${args[i]}" = "$1" ] && echo "${args[i + 1]}"; done; }
case "$module" in
  mlpdft.uq_compare) step=train arm=$(value --arms); dir=$(value --output-dir)/$(value --run-id) ;;
  mlpdft.uq_evaluate) step=evaluate; dir=$(value --run-dir); arm=$(basename "$dir") ;;
  mlpdft.convergence_check) step=check; dir=$(value --run-dir); arm=$(basename "$dir") ;;
  *) echo "unexpected module $module" >&2; exit 99 ;;
esac
echo "$step $arm $*" >> "$T/calls"
status=$(cat "$T/status-$step-$arm" 2> /dev/null || echo 0)
mkdir -p "$dir"
if [ "$status" = 0 ]; then
  [ "$step" = train ] && echo '{}' > "$dir/arms_manifest.json"
  [ "$step" = evaluate ] && mkdir -p "$dir/evaluation" && echo '{}' > "$dir/evaluation/metrics.json"
fi
exit "$status"
"""


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class RunShiftLadderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.t = Path(tmp.name)
        self.repo = self.t / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "run_shift_ladder.sh", self.repo / "scripts")
        shutil.copytree(ROOT / "configs" / "shift_ladder", self.repo / "configs" / "shift_ladder")
        staged = self.t / "staged"
        staged.mkdir()
        (staged / "manifest.json").write_text("{}")
        for path, body in ((self.repo / ".venv" / "bin" / "python", PYTHON), (self.t / "bin" / "uv", "#!/bin/bash\n")):
            path.parent.mkdir(parents=True)
            path.write_text(body)
            path.chmod(0o755)
        keep = {k: v for k, v in os.environ.items() if k in ("HOME", "LANG", "TMPDIR")}
        self.env = {**keep, "T": str(self.t), "PATH": f"{self.t / 'bin'}:{os.environ['PATH']}", "OFFLINE": "1",
                    "NODE_ENV": "configs/shift_ladder/nodes/L1000-s1.env", "RUN_ID": "L1000-s1-wd0",
                    "STAGED_DATA_DIR": str(staged)}

    def status(self, step, arm, value):
        (self.t / f"status-{step}-{arm}").write_text(str(value))

    def run_it(self):
        (self.t / "calls").unlink(missing_ok=True)
        out = subprocess.run(["bash", "scripts/run_shift_ladder.sh"], cwd=self.repo, env=self.env,
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        last = {key: next((x[len(key) + 2:] for x in reversed(out.stdout.splitlines()) if x.startswith(f"{key}: ")), None)
                for key in ("completed", "failed", "not run")}
        calls = [x.split(" ", 2) for x in (self.t / "calls").read_text().splitlines()]
        return out.returncode, last, calls

    def test_both_arms_train_without_the_weight_penalty_and_are_checked(self):
        code, last, calls = self.run_it()
        self.assertEqual((code, last), (0, {"completed": "snapshots committee", "failed": "none", "not run": "none"}))
        self.assertEqual([c[:2] for c in calls], [[s, a] for a in ("snapshots", "committee")
                                                  for s in ("train", "evaluate", "check")])
        for step, _, args in calls:
            if step == "train":
                self.assertIn("--weight-decay 0 --train-rmse-limit 1.02", args)
            if step == "check":
                self.assertIn("--enforce", args)

    def test_a_training_that_fails_its_check_is_evaluated_and_reported_as_failed(self):
        self.status("check", "snapshots", 3)
        code, last, calls = self.run_it()
        self.assertEqual((code, last), (1, {"completed": "committee", "failed": "snapshots (training check)",
                                            "not run": "none"}))
        self.assertIn(["evaluate", "snapshots"], [c[:2] for c in calls])
        code, last, calls = self.run_it()  # a second attempt keeps the results, and the verdict
        self.assertEqual((code, last["failed"]), (1, "snapshots (training check)"))
        self.assertEqual([c[:2] for c in calls], [["check", "snapshots"], ["check", "committee"]])

    def test_a_check_that_cannot_run_does_not_fail_the_group(self):
        self.status("check", "committee", 1)
        code, last, _ = self.run_it()
        self.assertEqual((code, last["completed"], last["failed"]), (0, "snapshots committee", "none"))

    def test_a_training_that_stops_is_not_evaluated_and_the_next_arm_still_runs(self):
        self.status("train", "snapshots", 1)
        self.status("check", "snapshots", 1)
        code, last, calls = self.run_it()
        self.assertEqual((code, last), (1, {"completed": "committee", "failed": "snapshots (exit 1)",
                                            "not run": "none"}))
        self.assertNotIn(["evaluate", "snapshots"], [c[:2] for c in calls])
        (self.t / "status-train-snapshots").unlink()
        (self.t / "status-check-snapshots").unlink()
        code, last, calls = self.run_it()  # trained again from scratch, over the unfinished folder
        self.assertEqual((code, last["completed"]), (0, "snapshots committee"))
        self.assertIn("--overwrite", next(c[2] for c in calls if c[:2] == ["train", "snapshots"]))


if __name__ == "__main__":
    unittest.main()
