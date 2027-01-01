"""A full fine-tune from the solved probe (CPU toy model, the trainer replaced)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from ase.io import write

sys.path.insert(0, str(Path(__file__).parent))
from toy_mace import lif_frames, toy_model

from mlpdft import llpr, uq_evaluate
from mlpdft import probe_finetune as pf
from mlpdft import solved_readouts as sr
from mlpdft.mace_batches import reference_energies

quiet = lambda *_: None


class ProbeFinetuneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = toy_model(heads=("Default",), seed=1)
        for parameter in cls.model.parameters():
            parameter.requires_grad_(False)
        cls.pool = lif_frames(14, seed=3)
        for i, atoms in enumerate(cls.pool):
            atoms.info.update(config_type="bulk_LiF", scf_step=10 * i, run="toy")
        cls.features = sr.set_features(cls.model, llpr.last_layer(cls.model), cls.pool, "cpu", 5, log=quiet)
        cls.features["fingerprint"] = np.array(sr.fingerprint(cls.pool))
        cls.frames = [cls.pool[i] for i in (4, 5, 6, 0, 1, 2, 4, 5, 6, 9, 10, 11)]

    def test_the_start_is_the_probe_rule_without_a_mean_energy_error(self):
        model, record = pf.solved_start(self.model, self.features, self.pool, self.frames)
        plain = sr.set_features(self.model, llpr.last_layer(self.model), sorted(
            self.frames, key=lambda a: a.info["scf_step"]), "cpu", 4, log=quiet)
        columns = [np.arange(24 * i, 24 * i + 24) for i in range(12)]
        fit = sr.fit_ridge(plain["J"], plain["reference"] - plain["F_rest"], columns, llpr.last_layer(self.model).weights)
        np.testing.assert_allclose(np.array(record["weights"]) @ plain["J"], fit["weights"] @ plain["J"], atol=1e-8)
        np.testing.assert_allclose(llpr.last_layer(model).weights, record["weights"], rtol=1e-10)
        for name, parameter in model.named_parameters():  # only the last layer differs from the foundation
            same = torch.equal(parameter, dict(self.model.named_parameters())[name])
            self.assertEqual(same, name not in ("readouts.0.linear.weight", "readouts.1.linear_2.weight"))
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(model, Path(tmp) / "m.model")
            _, energies = uq_evaluate.ensemble_predictions(
                [{"model_path": "m.model", "head": None}], Path(tmp), self.frames, "cpu", "float64")
        error = (reference_energies(self.frames) - energies[0]) / 8
        self.assertAlmostEqual(float(error.mean()), record["energy_shift_eV_per_atom"], places=9)
        self.assertAlmostEqual(float(error.std()), record["energy_spread_eV_per_atom"], places=9)
        with self.assertRaises(RuntimeError):
            pf.solved_start(self.model, self.features, self.pool[::-1], self.frames)

    def test_the_lowest_finite_training_error_wins(self):
        self.assertEqual(pf.choose({1e-3: float("nan"), 1e-4: 2.0, 1e-5: 1.0, 1e-6: float("inf")}), 1e-5)
        with self.assertRaises(RuntimeError):
            pf.choose({1e-3: float("inf")})

    def test_rate_labels(self):
        self.assertEqual([pf.rate_label(r) for r in (2e-5, 1e-4, 5e-4, 4e-6, 2.5e-5)],
                         ["2e-5", "1e-4", "5e-4", "4e-6", "2.5e-5"])

    def test_every_step_with_a_stand_in_trainer(self):
        calls = []

        def trainer(start, shift, rate, epochs, folder):
            calls.append((rate, epochs))
            if rate == 1.0:
                raise subprocess.CalledProcessError(1, "trainer")
            folder.mkdir(parents=True)
            model = torch.load(start, weights_only=False)
            with torch.no_grad():
                model.products[0].linear.weight.mul_(1 + rate)
            torch.save(model, folder / "m.model")
            write(folder / "frames.extxyz", self.frames, format="extxyz")
            return folder / "m.model", folder / "frames.extxyz"

        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "probe-finetune"
            data.mkdir()
            test = lif_frames(4, seed=5)
            for i, atoms in enumerate(test):
                atoms.info.update(scf_step=10 * i, run="toy")
            write(data / "test_timeblock.extxyz", test, format="extxyz")
            (data / "manifest.json").write_text(json.dumps({"sets": {"test_timeblock": {"role": "test_timeblock"}}}))
            record = pf.run(self.model, self.features, self.pool, self.frames, out, (1.0, 0.3, 0.001), 7, trainer,
                            "cpu", "float64", 4, log=quiet)
            self.assertEqual(calls, [(1.0, 2), (0.3, 2), (0.001, 2), (record["learning_rate"], 7)])
            errors = {float(rate): entry["training_rmse"] for rate, entry in record["screen"].items()}
            self.assertEqual(errors[1.0], float("inf"))
            self.assertEqual(record["learning_rate"], min(errors, key=errors.get))
            self.assertAlmostEqual(record["start"]["training_rmse"], record["start"]["train_rmse"], places=9)
            self.assertLessEqual(record["solved"]["train_rmse"], record["finetuned_training_rmse"])
            report = uq_evaluate.evaluate(out, data, device="cpu", dtype="float64", block_steps=1000, n_boot=10,
                                          target=0.9, zero_shot=False)["arms"]
            self.assertEqual(set(report), {"probe-start", "probe-finetuned", "probe-finetuned-solved"})
            json.loads((out / "probe_finetune_record.json").read_text())

            calls.clear()
            record = pf.run(self.model, self.features, self.pool, self.frames, Path(tmp) / "every", (1.0, 0.3, 1e-4), 7,
                            trainer, "cpu", "float64", 4, every_rate=True, log=quiet)
            self.assertEqual(calls, [(1.0, 7), (0.3, 7), (1e-4, 7)])  # every rate for all epochs, no trial
            self.assertIsNone(record["full_runs"]["1.0"]["training_rmse"])
            report = uq_evaluate.evaluate(Path(tmp) / "every", data, device="cpu", dtype="float64", block_steps=1000,
                                          n_boot=10, target=0.9, zero_shot=False)["arms"]
            self.assertEqual(set(report), {"probe-start", "probe-finetuned-3e-1", "probe-finetuned-1e-4"})
            with self.assertRaises(RuntimeError):  # no rate left
                pf.run(self.model, self.features, self.pool, self.frames, Path(tmp) / "none", (1.0,), 7, trainer,
                       "cpu", "float64", 4, every_rate=True, log=quiet)

            def other(*arguments):
                path, used = trainer(*arguments)
                write(used, self.frames[::-1], format="extxyz")
                return path, used
            with self.assertRaises(RuntimeError):  # frames the member was not trained on
                pf.run(self.model, self.features, self.pool, self.frames, Path(tmp) / "b", (0.001,), 1, other,
                       "cpu", "float64", 4, log=quiet)


if __name__ == "__main__":
    unittest.main()
