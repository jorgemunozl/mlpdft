import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mlpdft import convergence_check as cc


def write_mace_log(path: Path, epoch_losses, steps_per_epoch=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for epoch, loss in enumerate(epoch_losses):
        for _ in range(steps_per_epoch):
            lines.append(json.dumps({"loss": loss, "mode": "opt", "epoch": epoch}))
        lines.append(json.dumps({"loss": 9.9, "mode": "eval", "epoch": epoch}))  # ignored
    path.write_text("\n".join(lines) + "\n")


class ConvergenceCheckTests(unittest.TestCase):
    def test_quarter_fall(self):
        flat = cc.quarter_fall(np.r_[np.linspace(2.0, 1.0, 10), np.full(10, 1.0)])
        self.assertEqual(flat["quarter"], 5)
        self.assertAlmostEqual(flat["fall"], 0.0)
        falling = cc.quarter_fall(np.linspace(2.0, 1.0, 8))  # q = 2: mean(1.43, 1.29) vs mean(1.14, 1.0)
        self.assertAlmostEqual(falling["fall"], (1.357142857 - 1.071428571) / 1.071428571, places=6)
        self.assertAlmostEqual(cc.quarter_fall(np.array([0.5, 0.3, 0.2, 0.1]), relative=False)["fall"], 0.1)

    def test_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = [{"name": "independent_seed_123", "arm": "committee"},
                    {"name": "warm_snapshots", "arm": "snapshots", "cycle_epochs": 4}]
            (root / "experiment_manifest.json").write_text(json.dumps({"runs": runs}))
            # converged committee member; a member still falling steeply
            write_mace_log(root / "independent_seed_123" / "results" / "a_train.txt",
                           np.r_[np.linspace(1.0, 0.2, 12), np.full(8, 0.2)])
            write_mace_log(root / "independent_seed_124" / "results" / "b_train.txt", np.linspace(1.0, 0.1, 20))
            # snapshot run: four cosine cycles; only the last one is screened
            cycle = [1.0, 0.6, 0.5, 0.5]
            write_mace_log(root / "warm_snapshots" / "results" / "c_train.txt", cycle * 4)
            shallow = [{"epoch": e, "phase": "mse" if e < 4 else "nll", "train_loss": loss}
                       for e, loss in enumerate([5.0, 4.0, 3.9, 3.85,
                                                 -1.0, -1.2, -1.3, -1.31, -1.31, -1.32, -1.32, -1.33])]
            (root / "shallow_nll").mkdir()
            (root / "shallow_nll" / "shallow_nll_train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in shallow) + "\n")
            metrics = {"id_reference_set": "test_timeblock",
                       "arms": {"snapshots": {"sets": {"test_timeblock": {
                           "diversity": {"member_rmse": [0.0262, 0.0250, 0.0262, 0.0250]}}}}}}
            (root / "evaluation").mkdir()
            (root / "evaluation" / "metrics.json").write_text(json.dumps(metrics))

            [result] = cc.check(root)
            models = result["models"]
            self.assertTrue(models["independent_seed_123"]["screen_passed"])
            self.assertFalse(models["independent_seed_124"]["screen_passed"])
            self.assertEqual(models["warm_snapshots"]["epochs"], 4)
            self.assertTrue(models["warm_snapshots"]["screen_passed"])
            self.assertEqual(models["shallow_nll"]["epochs"], 8)  # NLL phase only
            self.assertTrue(models["shallow_nll"]["screen_passed"])
            self.assertEqual(models["shallow_nll"]["warmup"]["epochs"], 4)
            self.assertTrue(models["shallow_nll"]["warmup"]["screen_passed"])
            self.assertFalse(result["screen_passed"])
            trend = result["snapshot_members"]
            self.assertAlmostEqual(trend["last_pair_fall"], 0.048)
            self.assertAlmostEqual(trend["fall_per_cycle"], 0.00024 / 0.0256)
            self.assertTrue(trend["passed"])

    def test_shallow_fails_when_its_warm_up_is_still_falling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiment_manifest.json").write_text(json.dumps({"runs": []}))
            # the follow-up node's warm-up: per-head MSE still falling ~19 % over its last 10 epochs
            mse = list(np.geomspace(0.0009, 0.000417, 30))
            nll = list(np.r_[np.linspace(-1.2, -3.67, 15), np.full(15, -3.69)])
            rows = [{"epoch": e, "phase": "mse" if e < 30 else "nll", "train_loss": float(v)}
                    for e, v in enumerate(mse + nll)]
            (root / "shallow_nll").mkdir()
            (root / "shallow_nll" / "shallow_nll_train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n")
            [result] = cc.check(root)
            model = result["models"]["shallow_nll"]
            self.assertLessEqual(model["fall"], cc.NLL_FALL_MAX)  # the NLL phase alone passes
            self.assertGreater(model["warmup"]["fall"], cc.LOSS_FALL_MAX)
            self.assertFalse(model["screen_passed"])

    def test_rule_4_on_the_loss_curves_of_2026_and_2027(self):
        # (lowest epoch mean, last epoch mean) of member 123: with the weight penalty, then without
        for lowest, last, rmse, passed in ((1.07e-6, 1.69e-6, 1.84e-3, False), (3.98e-7, 3.98e-7, 8.92e-4, True)):
            check = cc.training_check(np.array([2e-4, lowest, last]), rmse_limit=1.02e-3)
            self.assertAlmostEqual(check["train_force_rmse"], rmse, places=5)
            self.assertEqual(check["passed"], passed)
        self.assertFalse(cc.training_check(np.array([2e-4, 1.58e-6]), rmse_limit=1.02e-3)["passed"])  # member 126
        self.assertTrue(cc.training_check(np.array([2e-4, 1.58e-6]))["passed"])  # no limit, no rise
        self.assertFalse(cc.training_check(np.array([2e-4, 4.0e-7, 4.5e-7]))["passed"])  # 12 % above the lowest
        self.assertFalse(cc.training_check(np.array([2e-4, float("nan")]))["passed"])
        self.assertAlmostEqual(cc.training_check(np.array([5e-5]), forces_weight=100.0)["train_force_rmse"], 1e-3)

    def _run(self, root, losses, freeze=None, limit=1.02e-3, cycle=None):
        entry = {"name": "m", "arm": "snapshots", "cycle_epochs": cycle} if cycle else {"name": "m", "arm": "committee"}
        (root / "experiment_manifest.json").write_text(json.dumps(
            {"runs": [entry], "train_rmse_limit_eV_per_A": limit}))
        write_mace_log(root / "m" / "results" / "m_train.txt", losses)
        (root / "m" / "run_config.json").write_text(json.dumps({"freeze": freeze, "forces_weight": 1.0}))
        [result] = cc.check(root)
        return result

    def test_rule_4_is_for_full_fine_tunes_and_sees_every_cycle(self):
        good, bad = [1e-4, 1e-6, 4.0e-7, 4.0e-7], [1e-4, 1e-6, 1.6e-6, 1.6e-6]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(self._run(Path(tmp), good)["training_passed"])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(self._run(Path(tmp), bad)["training_passed"])
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(Path(tmp), bad, freeze=6)
            self.assertNotIn("training", result["models"]["m"])
            self.assertTrue(result["training_passed"])
        with tempfile.TemporaryDirectory() as tmp:  # the last cycle alone does not rise, the run does
            result = self._run(Path(tmp), [1e-4, 4e-7, 1e-5, 8e-7], limit=None, cycle=2)
            self.assertAlmostEqual(result["models"]["m"]["training"]["loss_rise"], 1.0)
            self.assertFalse(result["training_passed"])

    def test_enforce_gives_its_own_exit_status(self):
        for losses, status in (([1e-4, 4.0e-7], None), ([1e-4, 1.6e-6], cc.TRAINING_FAILED)):
            with tempfile.TemporaryDirectory() as tmp:
                self._run(Path(tmp), losses)
                out = io.StringIO()
                with patch.object(sys, "argv", ["convergence_check", "--enforce", "--run-dir", tmp]), \
                        contextlib.redirect_stdout(out):
                    if status is None:
                        cc.main()
                    else:
                        with self.assertRaises(SystemExit) as caught:
                            cc.main()
                        self.assertEqual(caught.exception.code, status)
                self.assertIn("pass" if status is None else "FAIL", out.getvalue())

    @staticmethod
    def _members(rmse):
        return {"id_reference_set": "t", "arms": {"snapshots": {"sets": {"t": {
            "diversity": {"member_rmse": rmse}}}}}}

    def test_snapshot_trend_fails_when_the_last_member_is_much_better(self):
        self.assertFalse(cc.snapshot_member_trend(self._members([0.03, 0.02]))["passed"])
        self.assertIsNone(cc.snapshot_member_trend({"id_reference_set": "t", "arms": {}}))

    def test_snapshot_trend_fails_on_a_steady_fall(self):
        trend = cc.snapshot_member_trend(self._members([0.030, 0.028, 0.026, 0.024]))
        self.assertAlmostEqual(trend["fall_per_cycle"], 0.002 / 0.027)
        self.assertFalse(trend["passed"])

    def test_snapshot_trend_ignores_a_noisy_last_pair(self):
        # L1000-s1 (ADR-0009 note 2026-12-19): both runs fell more than 5 % over
        # the last pair, with no trend across the four members.
        for rmse, fitted in (([0.0021660, 0.0023973, 0.0022571, 0.0021408], 0.0096),
                             ([0.0022627, 0.0021800, 0.0022411, 0.0021294], 0.0154)):
            trend = cc.snapshot_member_trend(self._members(rmse))
            self.assertGreater(trend["last_pair_fall"], 0.05)
            self.assertAlmostEqual(trend["fall_per_cycle"], fitted, places=4)
            self.assertTrue(trend["passed"])


if __name__ == "__main__":
    unittest.main()
