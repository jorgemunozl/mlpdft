"""Eval-only shift-ladder runs: staging of an extra set, download of trained groups, no training."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from mlpdft import eval_only

REPO = Path(__file__).resolve().parent.parent
LIB = REPO / "scripts" / "lib" / "eval_only.sh"
RUN_SCRIPT = REPO / "scripts" / "run_shift_ladder.sh"
NODE_ENV = REPO / "configs" / "shift_ladder" / "node.env"
RUN = "a1184679-522d-4dd4-9164-e549b30254b2"


def frames(n: int = 4, runs: tuple = ("REP_A", "REP_B")) -> list:
    out = []
    rng = np.random.default_rng(0)
    for i in range(n):
        atoms = Atoms("LiF", positions=[[0, 0, 0], [2, 0, 0]], cell=[4, 4, 4], pbc=True)
        atoms.info.update({"REF_energy": -100.0 - i, "config_type": "bulk_LiF_300K",
                           "run": runs[i % len(runs)], "scf_step": 1000 + 10 * i, "split": "x"})
        atoms.arrays["REF_forces"] = rng.normal(size=(2, 3))
        out.append(atoms)
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(tmp: Path) -> Path:
    data = tmp / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"sets": {"test_timeblock": {"role": "test_timeblock"}}}))
    return data


def staged(tmp: Path) -> Path:
    path = tmp / "staged" / "extra.extxyz"
    path.parent.mkdir()
    write(path, frames(), format="extxyz")
    return path


def trained_group(root: Path, group: str, members: int = 2, evaluated: bool = True) -> Path:
    folder = root / group
    arms = {group: {"kind": "ensemble", "members": [
        {"name": f"m{i}", "model_path": f"m{i}/models/m{i}.model", "head": None} for i in range(members)]}}
    for i in range(members):
        (folder / f"m{i}" / "models").mkdir(parents=True)
        (folder / f"m{i}" / "models" / f"m{i}.model").write_bytes(f"model {group} {i}".encode())
    (folder / "arms_manifest.json").write_text(json.dumps({
        "format_version": 1, "foundation_model": "/root/old/pod/mace_omat_medium.model", "arms": arms}))
    if evaluated:
        (folder / "evaluation").mkdir()
        (folder / "evaluation" / "metrics.json").write_text("{}")
    return folder


class StageExtraSetTests(unittest.TestCase):
    def test_copies_verifies_and_adds_a_shift_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, source = dataset(tmp), staged(tmp)
            entry = eval_only.stage_extra_set(data, source, "shift_temperature_300K", "shift_state", digest(source))
            manifest = json.loads((data / "manifest.json").read_text())
            self.assertEqual(manifest["sets"]["shift_temperature_300K"], entry)
            self.assertEqual(entry["role"], "shift_state")
            self.assertEqual((entry["frames"], entry["atoms_per_frame"], entry["scf_steps"]), (4, 2, [1000, 1030]))
            self.assertEqual(entry["source_runs"], ["REP_A", "REP_B"])
            self.assertEqual(digest(data / "shift_temperature_300K.extxyz"), digest(source))
            self.assertEqual(manifest["sets"]["test_timeblock"], {"role": "test_timeblock"})
            # a second call on the same folder (a requeue) keeps it
            again = eval_only.stage_extra_set(data, source, "shift_temperature_300K", "shift_state", digest(source))
            self.assertEqual(again, entry)

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, source = dataset(tmp), staged(tmp)
            good = digest(source)
            cases = {
                "wrong hash": (source, "shift_x", "shift_state", "0" * 64),
                "missing file": (tmp / "nope.extxyz", "shift_x", "shift_state", good),
                "reserved role": (source, "shift_x", "test", good),
                "calibration role": (source, "shift_x", "calibration", good),
                "not a shift role": (source, "shift_x", "extra", good),
                "bad name": (source, "../x", "shift_state", good),
                "existing set": (source, "test_timeblock", "shift_state", good),
                "short hash": (source, "shift_x", "shift_state", good[:12]),
            }
            before = (data / "manifest.json").read_text()
            for label, (path, name, role, sha) in cases.items():
                with self.subTest(label), self.assertRaises(SystemExit) as caught:
                    eval_only.stage_extra_set(data, path, name, role, sha)
                self.assertEqual(caught.exception.code, 3)
            self.assertEqual((data / "manifest.json").read_text(), before)
            self.assertEqual(sorted(p.name for p in data.iterdir()), ["manifest.json"])


class FetchRunTests(unittest.TestCase):
    def _source(self, tmp: Path) -> Path:
        source = tmp / "repo" / RUN
        trained_group(source, "snapshots", members=4)
        trained_group(source, "committee", members=5)
        return source

    def test_groups_arrive_without_evaluation_and_with_the_local_foundation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source, train = self._source(tmp), tmp / "train"
            foundation = tmp / "registry" / "mace_omat_medium.model"

            def download(local: Path) -> None:
                shutil.copytree(source, local / RUN)

            eval_only.fetch_run("repo", RUN, ["zero-shot", "snapshots", "committee"], train, "rev1",
                                foundation, download=download)
            for group, members in (("snapshots", 4), ("committee", 5)):
                folder = train / group
                self.assertFalse((folder / "evaluation").exists())
                manifest = json.loads((folder / "arms_manifest.json").read_text())
                self.assertEqual(manifest["foundation_model"], str(foundation))
                self.assertEqual(manifest["foundation_model_recorded"], "/root/old/pod/mace_omat_medium.model")
                record = json.loads((folder / "eval_from_run.json").read_text())
                self.assertEqual((record["source_run"], record["revision"], len(record["models"])),
                                 (RUN, "rev1", members))
            self.assertFalse((train / "zero-shot").exists())  # written by zero_shot_group, not downloaded
            self.assertEqual([p.name for p in train.iterdir() if p.name.startswith(".fetch")], [])

            # a requeue downloads nothing and keeps a group evaluated by this run
            (train / "committee" / "evaluation").mkdir()
            (train / "committee" / "evaluation" / "metrics.json").write_text("{}")

            def no_download(local: Path) -> None:
                raise AssertionError("downloaded again")

            eval_only.fetch_run("repo", RUN, ["snapshots", "committee"], train, "rev1", foundation,
                                download=no_download)
            self.assertTrue((train / "committee" / "evaluation" / "metrics.json").is_file())

    def test_missing_group_or_model_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = self._source(tmp)
            (source / "committee" / "m3" / "models" / "m3.model").unlink()

            def download(local: Path) -> None:
                shutil.copytree(source, local / RUN)

            for groups in (["committee"], ["mhc"]):
                with self.subTest(groups=groups), self.assertRaises(SystemExit) as caught:
                    eval_only.fetch_run("repo", RUN, groups, tmp / f"train-{groups[0]}", "rev1",
                                        tmp / "f.model", download=download)
                self.assertEqual(caught.exception.code, 3)

    def test_check_group_refuses_an_untrained_or_foreign_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(SystemExit):
                eval_only.check_group(tmp / "nothing")
            folder = trained_group(tmp, "committee")
            manifest = json.loads((folder / "arms_manifest.json").read_text())
            manifest["arms"]["committee"]["members"][0]["model_path"] = "/root/old/m0.model"
            (folder / "arms_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(SystemExit):
                eval_only.check_group(folder)

    def test_zero_shot_group_loads_the_registry_model_only(self):
        from mlpdft import uq_evaluate

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            foundation = tmp / "registry" / "mace_omat_medium.model"
            eval_only.zero_shot_group(tmp, foundation)
            self.assertEqual(eval_only.check_group(tmp / "zero-shot", allow_empty=True), [])
            arms = uq_evaluate.load_arms(tmp / "zero-shot", zero_shot=True)
            self.assertEqual(list(arms), ["zero-shot"])
            self.assertEqual(arms["zero-shot"]["members"][0]["model_path"], str(foundation))


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class ShellTests(unittest.TestCase):
    def _bash(self, script: str, env: dict) -> subprocess.CompletedProcess:
        full = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]), **env}
        return subprocess.run(["bash", "-c", f"set -euo pipefail; source {shlex.quote(str(LIB))}; {script}"],
                              env=full, capture_output=True, text=True)

    def test_stage_extra_set_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, source = dataset(tmp), staged(tmp)
            call = f"stage_extra_set {shlex.quote(sys.executable)} {shlex.quote(str(data))}"
            base = {"EXTRA_SET_FILE": str(source), "EXTRA_SET_NAME": "shift_t", "EXTRA_SET_ROLE": "shift_state"}
            wrong = self._bash(call, {**base, "EXTRA_SET_SHA256": "f" * 64})
            self.assertEqual(wrong.returncode, 3, wrong.stderr)
            self.assertIn("differs from EXTRA_SET_SHA256", wrong.stderr)
            fake = self._bash(call, {**base, "EXTRA_SET_FILE": str(tmp / "fake.extxyz"),
                                     "EXTRA_SET_SHA256": digest(source)})
            self.assertEqual(fake.returncode, 3, fake.stderr)
            self.assertIn("does not exist", fake.stderr)
            partial = self._bash(call, {"EXTRA_SET_FILE": str(source), "EXTRA_SET_NAME": "shift_t"})
            self.assertEqual(partial.returncode, 3)
            orphan = self._bash(call, {"EXTRA_SET_SHA256": digest(source)})
            self.assertEqual(orphan.returncode, 3)
            self.assertNotIn("shift_t", (data / "manifest.json").read_text())
            off = self._bash(call, {})  # ordinary nodes: nothing to do
            self.assertEqual(off.returncode, 0, off.stderr)
            good = self._bash(call, {**base, "EXTRA_SET_SHA256": digest(source)})
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertIn("shift_t", json.loads((data / "manifest.json").read_text())["sets"])

    def test_eval_only_is_off_without_eval_from_run(self):
        self.assertEqual(self._bash("eval_only_enabled", {}).returncode, 1)
        self.assertEqual(self._bash("eval_only_enabled", {"EVAL_FROM_RUN": RUN}).returncode, 0)

    def test_prepare_offline_refuses_groups_that_are_not_there(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = self._bash(f"prepare_eval_only {shlex.quote(sys.executable)} {shlex.quote(str(tmp))} 1 committee",
                             {"EVAL_FROM_RUN": RUN, "RESULTS_REPO": "x/y",
                              "FOUNDATION_MODEL_SHA256": ""})
            self.assertNotEqual(out.returncode, 0)

    def test_run_script_never_trains_in_eval_only_mode(self):
        text = RUN_SCRIPT.read_text()
        loop = text[text.index('for group in "${groups[@]}"'):]
        guard, train = loop.index("if eval_only_enabled; then"), loop.index("mlpdft.uq_compare")
        self.assertLess(guard, train)
        self.assertIn("refusing to train", loop[guard:train])
        self.assertIn('prepare_eval_only "$py" "$root/train" "$offline" "${groups[@]}"', text)
        self.assertIn('stage_extra_set "$py" "$data"', text)

    def test_node_env_is_the_eval_only_node(self):
        keys = ("LABELS", "SEEDS", "ARM_GROUPS", "EVAL_FROM_RUN", "EXTRA_SET_FILE", "EXTRA_SET_NAME",
                "EXTRA_SET_ROLE", "EXTRA_SET_SHA256", "EVAL_ARGS", "DATA_REPO", "DATA_REVISION",
                "RESULTS_REPO", "DEADLINE_MINUTES")
        script = 'set -a; source "$1"; ' + "; ".join(f'printf "%s\\0" "${{{k}:-}}"' for k in keys)
        out = subprocess.run(["bash", "-c", script, "_", str(NODE_ENV)], env={"PATH": "/usr/bin:/bin"},
                             check=True, capture_output=True, text=True).stdout
        env = dict(zip(keys, out.split("\0")))
        self.assertEqual((env["LABELS"], env["SEEDS"]), ("1000", "123,124,125,126,127"))
        self.assertEqual(env["ARM_GROUPS"].split(), ["zero-shot", "snapshots", "committee"])
        self.assertEqual(env["EVAL_FROM_RUN"], RUN)
        self.assertEqual((env["EXTRA_SET_NAME"], env["EXTRA_SET_ROLE"]), ("shift_temperature_300K", "shift_state"))
        self.assertRegex(env["EXTRA_SET_SHA256"], r"^[0-9a-f]{64}$")
        self.assertFalse(env["EXTRA_SET_FILE"].startswith(str(REPO)))
        self.assertNotIn("--llpr-full-finetune", env["EVAL_ARGS"])
        self.assertNotIn("--no-subsets", env["EVAL_ARGS"])
        self.assertLessEqual(int(env["DEADLINE_MINUTES"]), 180)


if __name__ == "__main__":
    unittest.main()
