import json
import tempfile
import unittest
from pathlib import Path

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
            shallow = [{"epoch": e, "phase": "mse" if e < 2 else "nll", "train_loss": loss}
                       for e, loss in enumerate([5.0, 4.0, -1.0, -1.2, -1.3, -1.31, -1.31, -1.32, -1.32, -1.33])]
            (root / "shallow_nll").mkdir()
            (root / "shallow_nll" / "shallow_nll_train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in shallow) + "\n")
            metrics = {"id_reference_set": "test_timeblock",
                       "arms": {"snapshots": {"sets": {"test_timeblock": {
                           "diversity": {"member_rmse": [0.030, 0.0262, 0.0250]}}}}}}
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
            self.assertFalse(result["screen_passed"])
            trend = result["snapshot_members"]
            self.assertAlmostEqual(trend["fall"], 0.048)
            self.assertTrue(trend["passed"])

    def test_snapshot_trend_fails_when_the_last_member_is_much_better(self):
        metrics = {"id_reference_set": "t", "arms": {"snapshots": {"sets": {"t": {
            "diversity": {"member_rmse": [0.03, 0.02]}}}}}}
        self.assertFalse(cc.snapshot_member_trend(metrics)["passed"])
        self.assertIsNone(cc.snapshot_member_trend({"id_reference_set": "t", "arms": {}}))


if __name__ == "__main__":
    unittest.main()
