"""The rule-3 control of a committee arm: its first member alone (``uq_compare --first-member-only``).

The seed check, the member's bootstrap draw and recipe against the full
committee, the manifests, the one-member evaluation on the synthetic fixture,
the rule-3 verdict and the control's node file. CPU, mocks and synthetic data
only: no model is trained or run.
"""

import argparse
import contextlib
import io
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

warnings.filterwarnings("ignore")

from toy_mace import lif_frames  # first: sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD for e3nn

import numpy as np
import torch
from ase.io import write

import mlpdft.uq_compare as uc
import uq_fixture
from mlpdft import convergence_check as cc
from mlpdft import uq_evaluate
from test_committee_scratch import toy_foundation
from test_uq_subsets import assert_close_tree

REPO = Path(__file__).resolve().parents[1]
CONTROL_ENV = REPO / "configs" / "shift_ladder" / "scratch_control.env"
ORIGINAL_REVISION = "0372b788541a90a27a4570448ae3cabea98060f4"  # run 1948e906's dataset (its run.log)


class ReferenceEnergyShiftTests(unittest.TestCase):
    def test_every_species_moves_by_the_shift(self):
        frames = lif_frames(2)
        plain = uc._isolated_atom_energies(frames)
        shifted = uc._isolated_atom_energies(frames, -3.08096)
        self.assertEqual(set(plain), {3, 9})
        for number in plain:
            self.assertAlmostEqual(shifted[number] - plain[number], -3.08096, places=9)


class SeedCheckTests(unittest.TestCase):
    def test_one_seed_is_enough_for_every_committee_arm_with_the_flag(self):
        for arm in uc.COMMITTEE_ARMS:
            uc.check_seed_count((arm,), [123], first_member_only=True)
            with self.assertRaisesRegex(SystemExit, "at least 3"):  # without the flag, still three
                uc.check_seed_count((arm,), [123])
        uc.check_seed_count(tuple(uc.COMMITTEE_ARMS), [223], first_member_only=True)

    def test_extra_seeds_are_refused_not_ignored(self):
        for seeds in ([123, 124], [123, 124, 125], list(range(8))):
            with self.assertRaisesRegex(SystemExit, "exactly one --seeds value"):
                uc.check_seed_count(("committee-scratch",), seeds, first_member_only=True)

    def test_the_flag_is_for_committee_arms_only(self):
        for arms in (("committee-scratch", "mhc"), ("snapshots",), ("zero-shot",), ()):
            with self.assertRaisesRegex(SystemExit, "first member of a committee arm"):
                uc.check_seed_count(arms, [123], first_member_only=True)

    def test_the_flag_parses_and_defaults_off(self):
        with patch.object(sys, "argv", ["uq_compare", "--arms", "committee-scratch"]):
            self.assertFalse(uc.parse_args().first_member_only)
        with patch.object(sys, "argv", ["uq_compare", "--first-member-only", "--seeds", "123"]):
            self.assertTrue(uc.parse_args().first_member_only)


class WeightDecayOptionTests(unittest.TestCase):
    def test_the_option_reaches_the_optimiser_and_is_off_by_default(self):
        for given, expected in (([], 0.0), (["--weight-decay", "5e-7"], 5e-7)):
            with patch.object(sys, "argv", ["uq_compare", *given]):
                options = uc.parse_args()
            hp = uc._make_hyperparams(options, Path("a"), Path("b"))
            self.assertEqual(hp.weight_decay, expected)
            args = argparse.Namespace()
            config = argparse.Namespace(hyperparams=hp, model=argparse.Namespace(path="m"), dtype="float32", device="cpu")
            uc._configure_run(args, config, "run", Path("run"), Path("a"), Path("b"), Path("c"), 1, 51)
            self.assertEqual(args.weight_decay, expected)


class FirstMemberTrainingTests(unittest.TestCase):
    """The control's member is the full committee's first: same draw, name, seed and recipe."""

    def _committee(self, arm, seeds, first_member_only):
        calls = []

        def fake_run_training(options, name, run_dir, train_file, valid_file, test_file, seed, scheduler_t0,
                              **kwargs):
            calls.append({"name": name, "data": Path(train_file).read_bytes(),
                          "train_file": Path(train_file).name, "seed": seed, "t0": scheduler_t0, **kwargs})
            run_dir.mkdir(parents=True)
            if kwargs.get("scratch_architecture") is not None:
                (run_dir / "initial_weights.json").write_text(json.dumps({
                    "initial_weights_sha256": f"w{seed}", "atomic_numbers": [3, 9],
                    "avg_num_neighbors": 12.0, "scale": [0.4], "shift": [0.0], "n_parameters": 100}))
            if kwargs.get("reinit_readout"):
                (run_dir / "initial_readout.json").write_text(json.dumps({"readout_sha256": f"r{seed}"}))
            return run_dir / f"{name}.model"

        options = argparse.Namespace(seeds=seeds, bootstrap_committee=True, bootstrap_block_size=3,
                                     epochs=51, scratch_epochs=300, scratch_lr=0.01,
                                     first_member_only=first_member_only)
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "_run_training", fake_run_training):
            foundation_path = Path(tmp) / "foundation.model"
            torch.save(toy_foundation(), foundation_path)
            frames = lif_frames(14, seed=3)
            paths = []
            for name in ("train", "valid", "test"):
                write(Path(tmp) / f"{name}.extxyz", frames, format="extxyz")
                paths.append(Path(tmp) / f"{name}.extxyz")
            with patch.object(uc, "_ensure_foundation_model", lambda *args: foundation_path):
                members, records = uc._train_committee(options, Path(tmp) / "run", arm, frames, *paths)
        return members, records, calls

    def test_the_first_members_bootstrap_and_recipe_are_those_of_the_full_committee(self):
        for arm in ("committee-scratch", "committee", "committee-reinit"):
            with self.subTest(arm=arm):
                full_members, full_records, full = self._committee(arm, [123, 124, 125], False)
                members, records, control = self._committee(arm, [123], True)
                self.assertEqual(len(control), 1)
                self.assertEqual([m[0] for m in members], [full_members[0][0]])
                self.assertEqual(control[0]["data"], full[0]["data"])  # the same bootstrap draw, byte for byte
                self.assertNotEqual(control[0]["data"], full[1]["data"])
                self.assertEqual(control[0]["train_file"], "committee_seed_123_bootstrap.extxyz")
                drop = ("data", "scratch_reference")  # the foundation file sits in each call's own tmp dir
                self.assertEqual({k: v for k, v in control[0].items() if k not in drop},
                                 {k: v for k, v in full[0].items() if k not in drop})
                record = records[0]
                self.assertEqual(record["control"]["member"], full_members[0][0])
                self.assertEqual((record["control"]["rule"], record["control"]["seed"]), (3, 123))
                self.assertTrue(record["control"]["first_member_only"])
                self.assertNotIn("control", full_records[0])
                drop = ("control", "seconds", "model", "train_file", "architecture_source")
                self.assertEqual({k: v for k, v in record.items() if k not in drop},
                                 {k: v for k, v in full_records[0].items() if k not in drop})

    def test_the_control_record_carries_the_doubled_budget(self):
        options = argparse.Namespace(epochs=102, scratch_epochs=600, scratch_lr=0.01)
        self.assertEqual(uc._control_record(options, "committee-scratch", "scratch_seed_123", 123)["epochs"], 600)
        self.assertEqual(uc._control_record(options, "committee", "independent_seed_123", 123)["epochs"], 102)

    def test_more_than_one_seed_is_refused_here_too(self):
        with self.assertRaisesRegex(ValueError, "exactly one seed"):
            self._committee("committee-scratch", [123, 124], True)

    def test_the_arms_manifest_marks_the_control(self):
        control = {"rule": 3, "member": "scratch_seed_123", "seed": 123, "epochs": 600}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            model = run / "scratch_seed_123" / "scratch_seed_123.model"
            model.parent.mkdir()
            model.write_bytes(b"")
            uc._write_arms_manifest(run, {"scratch_committee": [("scratch_seed_123", model, None)]}, None,
                                    controls={"committee-scratch": control})
            arms = uq_evaluate.load_arms(run, zero_shot=False)
            plain = run / "plain"
            plain.mkdir()
            uc._write_arms_manifest(plain, {"scratch_committee": [("scratch_seed_123", model, None)]}, None)
            unmarked = json.loads((plain / "arms_manifest.json").read_text())["arms"]["committee-scratch"]
        arm = arms["committee-scratch"]
        self.assertTrue(arm["first_member_only"])
        self.assertEqual(arm["control"], control)
        self.assertTrue(uq_evaluate.is_first_member_control(arm))
        self.assertNotIn("first_member_only", unmarked)


class OneMemberEvaluationTests(unittest.TestCase):
    CONTROL = {"rule": 3, "member": "scratch_seed_123", "seed": 123, "epochs": 600}

    def _arms(self):
        arms = {name: {"kind": "ensemble", "members": [
            {"name": f"{name}_{i}", "model_path": "x", "head": None} for i in range(n)]}
            for name, (n, _, _) in uq_fixture.ARMS.items()}
        arms["committee-scratch"] = {"kind": "ensemble", "method": "scratch_committee", "from_scratch": True,
                                     "first_member_only": True, "control": self.CONTROL,
                                     "members": [{"name": "scratch_seed_123", "model_path": "x", "head": None}]}
        return arms

    def _evaluate(self, tmp: Path, **kwargs):
        run, data = uq_fixture.build(tmp, self._arms())
        options = {"device": "cpu", "dtype": "float64", "block_steps": 100, "n_boot": 20, "target": 0.9,
                   "predictor": uq_fixture.predictor, "zero_shot": False, "workers": 1}
        options.update(kwargs)
        return uq_evaluate.evaluate(run, data, **options), run

    def test_accuracy_and_the_member_rmse_where_a_committee_has_them(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            report, run = self._evaluate(Path(tmp), report_orx=True, orx_rows_only=True)
            uq_evaluate.print_summary(report)
            saved = np.load(run / "evaluation" / "committee-scratch" / "test_timeblock.npz")
            committee = report["arms"]["committee"]["sets"]["test_timeblock"]
            arm = report["arms"]["committee-scratch"]
            golden = json.loads(uq_fixture.GOLDEN.read_text())["arms"]
        self.assertEqual((arm["alpha"], arm["conformal_q"]), (None, None))
        self.assertTrue(arm["first_member_only"])
        self.assertEqual(arm["control"], self.CONTROL)
        self.assertEqual(sorted(arm["sets"]), sorted(report["arms"]["committee"]["sets"]))
        for name, row in arm["sets"].items():
            with self.subTest(set=name):
                self.assertEqual(row["diversity"], {"members": 1, "member_rmse": [row["force_rmse"]]})
                self.assertIn("rule-3 control", row["note"])
                for absent in ("point", "ci95", "risk_coverage", "shift_auroc_vs_id", "shift_growth"):
                    self.assertNotIn(absent, row)
                self.assertNotIn("energy_spearman", row["energy"])  # no energy uncertainty either
        self.assertIn("member_rmse", committee["diversity"])  # the same place in a full committee
        self.assertEqual(saved["member_err"].shape, (1, 30 * 4, 3))
        np.testing.assert_allclose(saved["member_err"][0], saved["err"], atol=1e-6)
        self.assertTrue(np.isnan(saved["sigma"]).all())  # no fake zero-spread sigma
        self.assertFalse(any(name.startswith("committee-scratch@") for name in report["arms"]))
        # the unmarked one-member arm and the full arms are what they were
        assert_close_tree(self, json.loads(json.dumps(report["arms"]["single"])), golden["single"], "single")
        self.assertNotIn("diversity", report["arms"]["single"]["sets"]["test_timeblock"])
        self.assertRegex(out.getvalue(), r"committee-scratch\s+test_timeblock\s+force RMSE .*rule-3 control")
        self.assertIn('"arm": "committee-scratch"', out.getvalue())

    def test_subsets_on_or_off_do_not_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            on, _ = self._evaluate(Path(tmp) / "on")
            off, _ = self._evaluate(Path(tmp) / "off", subsets=False)
        self.assertEqual(json.dumps(on["arms"]["committee-scratch"], sort_keys=True),
                         json.dumps(off["arms"]["committee-scratch"], sort_keys=True))

    def test_a_predictor_that_returns_one_member_does_not_crash(self):
        def one_member(arm, run_dir, fr, device, dtype):
            mean, _, _, energy = uq_fixture.predictor(arm, run_dir, fr, device, dtype)
            return mean, None, mean[None], energy

        with tempfile.TemporaryDirectory() as tmp:
            report, _ = self._evaluate(Path(tmp), predictor=one_member)
        row = report["arms"]["committee-scratch"]["sets"]["test_timeblock"]
        self.assertEqual(row["diversity"]["member_rmse"], [row["force_rmse"]])
        self.assertNotIn("diversity", report["arms"]["single"]["sets"]["test_timeblock"])


def metrics(member_rmse, reference="test_timeblock", arm="committee-scratch", control=None):
    out = {"id_reference_set": reference, "arms": {arm: {"sets": {
        reference: {"diversity": {"members": len(member_rmse), "member_rmse": list(member_rmse)}}}}}}
    if control:
        out["arms"][arm]["control"] = control
    return out


class Rule3VerdictTests(unittest.TestCase):
    ORIGINAL = metrics([0.0049, 0.0085, 0.0073])

    def test_pass_at_minus_four_and_fail_at_minus_six_percent(self):
        passed = cc.control_verdict(metrics([0.0049 * 0.96], control={"epochs": 600}), self.ORIGINAL,
                                    "committee-scratch")
        self.assertAlmostEqual(passed["relative_change"], -0.04)
        self.assertTrue(passed["passed"])
        self.assertEqual(passed["verdict"], "control passed")
        self.assertEqual((passed["set"], passed["control_epochs"], passed["original_rmse"]),
                         ("test_timeblock", 600, 0.0049))
        failed = cc.control_verdict(metrics([0.0049 * 0.94]), self.ORIGINAL, "committee-scratch")
        self.assertAlmostEqual(failed["relative_change"], -0.06)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["verdict"], "control failed: the doubled budget replaces the original")
        worse = cc.control_verdict(metrics([0.0060]), self.ORIGINAL, "committee-scratch")
        self.assertTrue(worse["passed"])  # a control that got worse is no gain from the budget

    def test_mismatched_runs_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "different reference sets"):
            cc.control_verdict(metrics([0.0049], reference="test_replicas"), self.ORIGINAL, "committee-scratch")
        with self.assertRaisesRegex(SystemExit, "different members"):
            cc.control_verdict(metrics([0.0049]), self.ORIGINAL, "committee-scratch",
                               control_member="scratch_seed_124", original_member="scratch_seed_123")
        with self.assertRaisesRegex(SystemExit, "not in metrics.json"):
            cc.control_verdict(metrics([0.0049]), self.ORIGINAL, "committee")
        with self.assertRaisesRegex(SystemExit, "no diversity.member_rmse"):
            cc.control_verdict({"id_reference_set": "test_timeblock", "arms": {"committee-scratch": {
                "sets": {"test_timeblock": {"force_rmse": 0.004}}}}}, self.ORIGINAL, "committee-scratch")

    def _runs(self, tmp: Path, control_rmse: float) -> tuple[Path, Path]:
        dirs = {}
        for which, rmse, names in (("control", [control_rmse], ["scratch_seed_123"]),
                                   ("original", [0.0049, 0.0085, 0.0073],
                                    ["scratch_seed_123", "scratch_seed_124", "scratch_seed_125"])):
            run = tmp / which / "committee-scratch"
            (run / "evaluation").mkdir(parents=True)
            control = {"epochs": 600} if which == "control" else None
            (run / "evaluation" / "metrics.json").write_text(json.dumps(metrics(rmse, control=control)))
            (run / "arms_manifest.json").write_text(json.dumps({"arms": {"committee-scratch": {
                "members": [{"name": n} for n in names]}}}))
            dirs[which] = run
        return dirs["control"], dirs["original"]

    def test_command_line_and_json(self):
        for change, verdict in ((-0.04, "control passed"),
                                (-0.06, "control failed: the doubled budget replaces the original")):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                control, original = self._runs(Path(tmp), 0.0049 * (1 + change))
                out_json = Path(tmp) / "rule3.json"
                argv = ["convergence_check", "--control", str(control),
                        "--original", str(original / "evaluation" / "metrics.json"),
                        "--arm", "committee-scratch", "--json", str(out_json)]
                out = io.StringIO()
                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                    cc.main()
                result = json.loads(out_json.read_text())
                self.assertEqual(result["verdict"], verdict)
                self.assertTrue(result["member_checked"])
                self.assertEqual(result["member"], "scratch_seed_123")
                text = out.getvalue()
                self.assertIn("original force RMSE 4.900 meV/A", text)
                self.assertIn(f"{100 * change:+.1f} %", text)
                self.assertTrue(text.rstrip().endswith(verdict))

    def test_the_screen_of_a_control_run_does_not_ask_for_another_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiment_manifest.json").write_text(json.dumps({
                "first_member_only": True, "runs": [{"name": "scratch_seed_123", "arm": "committee-scratch"}]}))
            log = root / "scratch_seed_123" / "results" / "scratch_seed_123_run-123_train.txt"
            log.parent.mkdir(parents=True)
            log.write_text("\n".join(json.dumps({"loss": 1.0 / (e + 1), "mode": "opt", "epoch": e})
                                     for e in range(20)) + "\n")
            out = io.StringIO()
            with patch.object(sys, "argv", ["convergence_check", "--run-dir", str(root)]), \
                    contextlib.redirect_stdout(out):
                cc.main()
            result = cc.check_run(root)
        self.assertTrue(result["rule3_control"])
        self.assertFalse(result["models"]["scratch_seed_123"]["screen_passed"])
        self.assertIn("this run is the rule-3 control", out.getvalue())

    def test_the_command_line_needs_all_three_rule3_options(self):
        for argv in (["--control", "a", "--arm", "committee-scratch"], ["--control", "a", "--original", "b"],
                     ["--run-dir", "r", "--control", "a", "--original", "b", "--arm", "x"], []):
            with self.subTest(argv=argv), patch.object(sys, "argv", ["convergence_check", *argv]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cc.main()


@unittest.skipUnless(shutil.which("bash"), "needs bash to source the node file")
class ControlNodeFileTests(unittest.TestCase):
    def _sourced(self, preset: str | None = None, setup_only: bool = False) -> subprocess.CompletedProcess:
        env = {"PATH": "/usr/bin:/bin"}
        if preset is not None:
            env["DEADLINE_MINUTES"] = preset
        if setup_only:
            env["SETUP_ONLY"] = "1"
        script = ('set -euo pipefail; set -a; source "$1"; set +a; '
                  f'{shlex.quote(sys.executable)} -c "import json, os; print(json.dumps(dict(os.environ)))"')
        return subprocess.run(["bash", "-c", script, "bash", str(CONTROL_ENV)], env=env,
                              capture_output=True, text=True)

    def test_the_runner_trains_the_first_scratch_member_for_600_epochs(self):
        done = self._sourced()
        self.assertEqual(done.returncode, 0, done.stderr)
        env = json.loads(done.stdout)
        self.assertEqual((env["LABELS"], env["SEEDS"], env["ARM_GROUPS"]), ("1000", "123", "committee-scratch"))
        self.assertEqual((env["DATA_REPO"], env["DATA_REVISION"]),
                         ("jorgemunozl/li-f-uq-shift-ladder-40ry", ORIGINAL_REVISION))
        self.assertEqual(env["DEADLINE_MINUTES"], "960")
        # the training command of scripts/run_shift_ladder.sh, for each arm group
        for group in env["ARM_GROUPS"].split():
            argv = ["uq_compare", "--train-file", "train_rung.extxyz", "--arms", group, "--seeds", env["SEEDS"],
                    "--output-dir", "train", "--run-id", group.replace(",", "+"), "--device", "cuda",
                    *shlex.split(env["EXTRA_ARGS"])]
            with patch.object(sys, "argv", argv):
                options = uc.parse_args()
            uc.resolve_seeds(options)
            arms = uc.parse_arms(options.arms)
            uc.check_seed_count(arms, options.seeds, options.skip_multihead, options.first_member_only)
        # the original run's settings (experiment_manifest.json of run 1948e906), the budget doubled
        self.assertTrue(options.first_member_only)
        self.assertEqual(options.seeds, [123])
        self.assertEqual((options.scratch_epochs, options.scratch_lr), (2 * 300, 0.01))
        self.assertEqual((options.dtype, options.validation, options.batch_size, options.valid_batch_size),
                         ("float32", "end", 16, 16))
        self.assertEqual((options.bootstrap_block_size, options.bootstrap_committee, options.skip_evaluation),
                         (5, True, True))
        self.assertEqual(options.model_key, "mace_omat_medium")

    def test_a_deadline_that_would_stop_the_training_is_refused(self):
        self.assertEqual(json.loads(self._sourced("1410").stdout)["DEADLINE_MINUTES"], "960")
        self.assertEqual(json.loads(self._sourced("690").stdout)["DEADLINE_MINUTES"], "690")
        self.assertEqual(json.loads(self._sourced("0").stdout)["DEADLINE_MINUTES"], "0")  # no deadline
        short = self._sourced("600")
        self.assertEqual(short.returncode, 2)
        self.assertIn("below the 660 min", short.stderr)
        self.assertEqual(self._sourced("600", setup_only=True).returncode, 0)  # setup needs no time


if __name__ == "__main__":
    unittest.main()
