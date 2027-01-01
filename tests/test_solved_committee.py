"""The committee with its last layers solved (CPU toy model)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).parent))
from toy_mace import lif_frames, toy_model

from mlpdft import llpr, uq_evaluate
from mlpdft import solved_committee as sc
from mlpdft import solved_readouts as sr

quiet = lambda *_: None


def member(seed):
    model = toy_model(heads=("Default",), seed=seed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def labelled(n, seed):
    frames = lif_frames(n, seed=seed)
    for i, atoms in enumerate(frames):
        atoms.info.update(config_type="bulk_LiF", scf_step=10 * i, run="toy")
    return frames


class SolveTest(unittest.TestCase):
    def test_distinct_frames_are_in_trajectory_order_with_their_counts(self):
        pool = labelled(6, 1)
        unique, counts = sc.distinct([pool[i] for i in (4, 5, 4, 1, 0, 4)])
        self.assertEqual([a.info["scf_step"] for a in unique], [0, 10, 40, 50])
        self.assertEqual(counts.tolist(), [1, 1, 3, 1])
        pool[0].info["run"] = "another"
        with self.assertRaises(ValueError):
            sc.distinct(pool)

    def test_a_frame_drawn_twice_counts_twice(self):
        model, pool = member(0), labelled(12, 2)
        drawn = [pool[i] for i in (7, 8, 9, 7, 8, 9, 0, 1, 2, 4, 5, 11)]
        fit, data, _ = sc.solve(model, drawn, batch_size=4, log=quiet)
        # The same problem by hand: every drawn frame as its own columns, in trajectory order.
        ordered = sorted(drawn, key=lambda a: a.info["scf_step"])
        spec = llpr.last_layer(model)
        plain = sr.set_features(model, spec, ordered, "cpu", 4, log=quiet)
        columns = [np.arange(24 * i, 24 * i + 24) for i in range(12)]
        expected = sr.fit_ridge(plain["J"], plain["reference"] - plain["F_rest"], columns, spec.weights)
        self.assertEqual(fit["record"]["penalty_index"], expected["record"]["penalty_index"])
        np.testing.assert_allclose(fit["weights"] @ data["J"], expected["weights"] @ data["J"], atol=1e-8)
        self.assertAlmostEqual(fit["record"]["trained_rmse"], sr._rms(plain["forces"] - plain["reference"]), places=10)
        self.assertEqual(fit["record"]["distinct_frames"], 9)

    def test_forces_of_several_last_layers(self):
        model, frames = member(3), lif_frames(3, seed=8)
        spec = llpr.last_layer(model)
        vectors = np.stack([spec.weights, spec.weights + np.random.default_rng(0).normal(size=spec.dim)])
        features = sr.set_features(model, spec, frames, "cpu", 2, log=quiet)
        got = sc.forces_of(model, spec, vectors, frames, batch_size=2)
        np.testing.assert_allclose(got, vectors @ features["J"] + features["F_rest"], atol=1e-10)


class CommitteeTest(unittest.TestCase):
    def test_solving_scoring_and_the_penalty_path(self):
        pool = labelled(16, 0)
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "solved-committee"
            data.mkdir()
            sets = {"train_pool": ("train", pool), "test_timeblock": ("test_timeblock", labelled(4, 5)),
                    "shift_x": ("shift_state", labelled(3, 6)), "far_b": ("shift_far", labelled(2, 9))}
            for atoms in sets["far_b"][1]:
                atoms.numbers[0] = 5
            for name, (_, frames) in sets.items():
                write(data / f"{name}.extxyz", frames, format="extxyz")
            (data / "manifest.json").write_text(json.dumps({"sets": {n: {"role": r} for n, (r, _) in sets.items()}}))
            models, frames = {}, {}
            for k in range(3):
                name = f"independent_seed_{k}"
                models[name] = Path(tmp) / f"{name}.model"
                torch.save(member(k), models[name])
                blocks = np.random.default_rng(k).integers(0, 4, size=4)
                frames[name] = [pool[4 * b + i] for b in blocks for i in range(4)]
            record = sc.train(models, frames, out, dtype="float64", batch_size=5, log=quiet)["members"]
            report = uq_evaluate.evaluate(out, data, device="cpu", dtype="float64", block_steps=1000, n_boot=20,
                                          target=0.9, zero_shot=False)["arms"]
            self.assertEqual({a for a in report if "@" not in a}, {"committee", "committee-solved"})
            self.assertIn("skipped", report["committee-solved"]["sets"]["far_b"])
            path = sc.penalty_path(out, data, dtype="float64", batch_size=3, log=quiet)
            self.assertEqual(set(path["sets"]), {"test_timeblock", "shift_x"})
            stored = np.load(out / "weights.npz")
            for k, name in enumerate(models):
                self.assertLessEqual(record[name]["train_rmse"], record[name]["trained_rmse"])
                self.assertLess(record[name]["model_minus_linear_rms"], 1e-10)
                before, after = (dict(torch.load(p, weights_only=False).named_parameters()) for p in (
                    out / "trained" / f"{name}.model", out / "models" / f"{name}_solved.model"))
                changed = {n for n in before if not torch.equal(before[n], after[n])}
                self.assertEqual(changed, {"readouts.0.linear.weight", "readouts.1.linear_2.weight"})
                np.testing.assert_allclose(llpr.last_layer(torch.load(
                    out / "models" / f"{name}_solved.model", weights_only=False)).weights, stored[f"{name}/weights"])
            for name, entry in path["sets"].items():  # the path holds both arms of the evaluator
                for index, arm in enumerate(("committee", "committee-solved")):
                    row = report[arm]["sets"][name]
                    self.assertAlmostEqual(entry["mean_of_members"][index], row.get("point", row)["force_rmse"], places=9)
                    np.testing.assert_allclose([v[index] for v in entry["members"].values()],
                                               row["diversity"]["member_rmse"], rtol=1e-6)
            self.assertEqual(len(read(data / "train_pool.extxyz", index=":")), 16)


if __name__ == "__main__":
    unittest.main()
