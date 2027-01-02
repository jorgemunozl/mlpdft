"""The stops of 2027-01-01 (ADR-0009): the weight penalty and the training check.

The penalty check runs inside MACE's own training loop on a toy model of a few
channels (CPU, seconds); everything else uses synthetic logs.
"""

import argparse
import json
import shlex
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

warnings.filterwarnings("ignore")

from toy_mace import lif_frames, toy_model  # first: sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD for e3nn

import torch
from ase.io import write
from mace import data as mace_data
from mace.modules.loss import WeightedEnergyForcesLoss
from mace.tools import MetricsLogger, torch_geometric, utils
from mace.tools.scripts_utils import get_params_options

import mlpdft.uq_compare as uc

REPO = Path(__file__).resolve().parents[1]
NODES = REPO / "configs" / "shift_ladder" / "nodes"


class WeightPenaltyTests(unittest.TestCase):
    def test_penalty_counts_trained_weights_of_the_decayed_groups_only(self):
        decayed, frozen, free = (torch.nn.Parameter(torch.full((4,), v)) for v in (2.0, 3.0, 5.0))
        optimizer = torch.optim.Adam([{"params": [decayed, frozen], "weight_decay": 1e-3},
                                      {"params": [free], "weight_decay": 0.0}])
        frozen.requires_grad_(False)
        self.assertAlmostEqual(uc._weight_penalty(optimizer), 0.5 * 1e-3 * 4 * 4.0)

    def _check(self, penalty, losses, epoch):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "train.txt"
            rows = [{"mode": "eval", "epoch": None, "loss": 9.9}]
            rows += [{"mode": "opt", "epoch": e, "loss": v} for e, values in enumerate(losses) for v in values]
            log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            uc._check_weight_penalty(penalty, log, epoch)

    def test_the_settings_of_2026_are_refused_and_a_small_penalty_is_not(self):
        # a1184679: penalty 6.8e-3; the first step's loss is the foundation model's, the next ones jump
        with self.assertRaisesRegex(RuntimeError, r"weight penalty \(6.80e-03\) is 262 times the training loss"):
            self._check(6.8e-3, [[2.6e-5, 4.0e-2, 1.0e-2]], 0)
        self._check(2.5e-7, [[2.6e-5, 4.0e-2]], 0)
        self._check(3.9e-9, [[2.6e-5], [4.0e-7, 4.2e-7]], 1)
        with self.assertRaisesRegex(RuntimeError, "in epoch 1"):
            self._check(5.0e-9, [[2.6e-5], [4.0e-7, 4.2e-7]], 1)
        with self.assertRaises(RuntimeError):  # a diverged training is not a pass
            self._check(5.0e-9, [[2.6e-5], [float("nan")]], 1)

    def _train(self, weight_decay):
        """Two epochs of MACE's own loop on the toy model: the optimiser steps taken and the error, if any."""
        model = toy_model(heads=("Default",))
        keys = mace_data.KeySpecification(info_keys={"energy": "REF_energy"}, arrays_keys={"forces": "REF_forces"})
        z_table = utils.AtomicNumberTable([3, 9])
        data = [mace_data.AtomicData.from_config(mace_data.config_from_atoms(a, key_specification=keys),
                                                 z_table=z_table, cutoff=3.5, heads=["Default"])
                for a in lif_frames(4)]
        loader = torch_geometric.dataloader.DataLoader(data, batch_size=2)
        args = argparse.Namespace(lr=1e-3, weight_decay=weight_decay, amsgrad=True, beta=0.9, freeze=None,
                                  lr_params_factors="{}")
        error = None
        with tempfile.TemporaryDirectory() as tmp:
            logger = MetricsLogger(tmp, "toy_train")
            try:
                uc._mace_train.train(
                    model=model, loss_fn=WeightedEnergyForcesLoss(), train_loader=loader,
                    valid_loaders={"Default": loader}, optimizer=torch.optim.Adam(**get_params_options(args, model)),
                    lr_scheduler=SimpleNamespace(step=lambda metrics: None), start_epoch=0, max_num_epochs=2,
                    patience=9, checkpoint_handler=SimpleNamespace(save=lambda **kwargs: None), logger=logger,
                    eval_interval=1, output_args={"forces": True, "virials": False, "stress": False},
                    device=torch.device("cpu"), log_errors="PerAtomRMSE")
            except RuntimeError as exc:
                error = str(exc)
            steps = Path(logger.path).read_text().count('"opt"')
        return steps, error

    def test_maces_loop_stops_after_one_epoch_when_the_penalty_dominates(self):
        self.assertEqual(self._train(0.0), (4, None))
        self.assertEqual(self._train(1e-9), (4, None))
        steps, error = self._train(10.0)
        self.assertEqual(steps, 2)
        self.assertIn("in epoch 0", error)


class FirstMemberStopTests(unittest.TestCase):
    """A committee whose first member fails the training check is not trained further."""

    def _committee(self, failing):
        trained = []

        def fake_run_training(options, name, run_dir, *paths_and_schedule, **kwargs):
            seed = int(name.rsplit("_", 1)[1])
            trained.append(seed)
            run_dir.mkdir(parents=True)
            (run_dir / "training_check.json").write_text(json.dumps({"passed": seed not in failing}))
            return run_dir / f"{name}.model"

        options = argparse.Namespace(seeds=[123, 124, 125], bootstrap_committee=True, bootstrap_block_size=3,
                                     epochs=51, first_member_only=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "_run_training", fake_run_training):
            frames = lif_frames(14, seed=3)
            paths = []
            for name in ("train", "valid", "test"):
                paths.append(Path(tmp) / f"{name}.extxyz")
                write(paths[-1], frames, format="extxyz")
            try:
                uc._train_committee(options, Path(tmp) / "run", "committee", frames, *paths)
            except RuntimeError as exc:
                return trained, str(exc)
        return trained, None

    def test_only_the_first_member_stops_the_arm(self):
        self.assertEqual(self._committee(failing=()), ([123, 124, 125], None))
        trained, message = self._committee(failing=(123,))
        self.assertEqual(trained, [123])
        self.assertIn("the other 2 members are not trained", message)
        self.assertEqual(self._committee(failing=(124,)), ([123, 124, 125], None))


if __name__ == "__main__":
    unittest.main()
