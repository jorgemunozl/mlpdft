"""Frozen-body arms with a solved last layer (CPU toy model)."""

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

from mlpdft import llpr, uq_compare, uq_evaluate
from mlpdft import solved_readouts as sr
from mlpdft.last_layer_ensemble import fit_members
from mlpdft.mace_batches import frames_to_data

quiet = lambda *_: None


def single_head_model(seed=0):
    model = toy_model(heads=("Default",), seed=seed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class FeatureTest(unittest.TestCase):
    def test_set_features_match_the_single_frame_function(self):
        model, frames = single_head_model(), lif_frames(6)
        spec = llpr.last_layer(model)
        heads = [sr.random_head(model, 7, k) for k in range(2)]
        quarters = [np.array([0, 3, 4]), np.array([1, 2, 5])]
        got = sr.set_features(model, spec, frames, "cpu", 2, heads, quarters, log=quiet)
        data = frames_to_data(model, frames)
        for name, m, spec_m in (("own", model, spec), *((k, h, llpr.last_layer(h)) for k, h in enumerate(heads))):
            for i in range(6):
                if name != "own" and i not in quarters[name]:
                    continue
                one, cols = llpr.frame_features(m, spec_m, data[i]), slice(24 * i, 24 * i + 24)
                if name == "own":
                    rows, sums = got["J"][:, cols], got["f"][i]
                else:
                    rows = np.concatenate([got["J"][:6, cols], got["J_head"][:, cols]])
                    sums = np.concatenate([got["f"][i, :6], got["f_head"][i]])
                np.testing.assert_allclose(rows, one["J"], atol=1e-12)
                np.testing.assert_allclose(sums, one["f"], atol=1e-11)
                np.testing.assert_allclose(spec_m.weights @ rows + got["F_rest"][cols], one["forces"].ravel(), atol=1e-10)
                self.assertAlmostEqual(float(spec_m.weights @ sums + got["E_rest"][i]), one["energy"], places=9)

    def test_the_store_computes_a_set_once(self):
        model, frames = single_head_model(), lif_frames(2)
        with tempfile.TemporaryDirectory() as tmp:
            first = sr.FeatureStore(Path(tmp), model, "cpu", log=quiet).get(frames, "a")
            store = sr.FeatureStore(Path(tmp), model, "cpu", log=quiet)
            store.model = None  # a second computation would fail
            again = store.get(frames, "a")
            np.testing.assert_array_equal(first["J"], again["J"])
            self.assertNotEqual(sr.fingerprint(frames), sr.fingerprint(frames[::-1]))

    def test_the_quarters_are_the_mhc_arms(self):
        frames = lif_frames(22)
        for atoms in frames:
            atoms.info["config_type"] = "bulk_LiF"
        with tempfile.TemporaryDirectory() as tmp:
            _, record = uq_compare._make_disjoint_head_files(frames, Path(tmp), 4, 123)
        old = [h["frame_indices"] for h in record["heads"].values()]
        self.assertEqual([q.tolist() for q in sr.split_heads(22, 4, 123)], old)


class RidgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.jac = rng.normal(size=(8, 3000)) * np.logspace(0, -5, 8)[:, None]
        cls.truth, cls.anchor = rng.normal(size=8), rng.normal(size=8)
        cls.target = cls.truth @ cls.jac + 1e-3 * rng.normal(size=3000)
        cls.columns = [np.arange(30 * i, 30 * i + 30) for i in range(100)]

    def test_ridge_solves_the_penalised_problem(self):
        cov, cross = self.jac @ self.jac.T, self.jac @ self.target
        got = sr.ridge(cov, cross, self.anchor, np.array([0.1, 1e9]))
        exact = np.linalg.solve(cov + 0.1 * np.eye(8), cross + 0.1 * self.anchor)
        np.testing.assert_allclose(got[0], exact, rtol=1e-8)
        np.testing.assert_allclose(got[1], self.anchor, atol=1e-4)

    def test_penalty_is_the_largest_within_one_standard_error(self):
        fit = sr.fit_ridge(self.jac, self.target, self.columns, self.anchor)
        record, path = fit["record"], np.array(fit["record"]["cv_rmse_path"]) ** 2
        chosen, best = record["penalty_index"], int(np.argmin(path))
        self.assertGreaterEqual(chosen, best)
        # The folds by hand, with a plain solver, at the chosen penalty and the next one.
        def errors(penalty):
            out = []
            for part in np.array_split(np.arange(100), 5):
                held = np.concatenate([self.columns[i] for i in part])
                rest = np.setdiff1d(np.arange(3000), held)
                a, t = self.jac[:, rest], self.target[rest]
                w = np.linalg.solve(a @ a.T + penalty * np.eye(8), a @ t + penalty * self.anchor)
                out.append(np.mean((w @ self.jac[:, held] - self.target[held]) ** 2))
            return np.array(out)
        limit = errors(fit["penalties"][best])
        limit = limit.mean() + limit.std(ddof=1) / np.sqrt(5)
        self.assertLessEqual(errors(fit["penalties"][chosen]).mean(), limit * (1 + 1e-9))
        self.assertGreater(errors(fit["penalties"][chosen + 1]).mean(), limit)
        self.assertLess(record["train_rmse"], 1.2e-3)
        self.assertAlmostEqual(record["train_rmse"], float(np.sqrt(np.mean((fit["weights"] @ self.jac - self.target) ** 2))), places=10)

    def test_the_ensemble_penalty_pulls_towards_the_anchor(self):
        free = fit_members(self.jac, self.target, self.truth, 3, 1, eps=1e-8, log=quiet)
        tied = fit_members(self.jac, self.target, self.truth, 3, 1, eps=1e-8, anchor=self.anchor, penalty=1e6, log=quiet)
        distance = lambda fit: np.linalg.norm(fit["weights"] - self.anchor, axis=1).max()
        self.assertLess(distance(tied), 0.05 * distance(free))


class ArmsTest(unittest.TestCase):
    def test_training_and_evaluation_of_the_four_arms(self):
        model, frames = single_head_model(), lif_frames(16)
        for i, atoms in enumerate(frames):
            atoms.info.update(config_type="bulk_LiF", scf_step=10 * i, run="toy")
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "solved"
            data.mkdir()
            boron = lif_frames(2, seed=9)
            for atoms in boron:
                atoms.numbers[0] = 5
                atoms.info.update(scf_step=0, run="toy")
            sets = {"train_pool": ("train", frames), "test_timeblock": ("test_timeblock", lif_frames(4, seed=5)),
                    "shift_x": ("shift_state", lif_frames(3, seed=6)), "far_b": ("shift_far", boron)}
            for name, (_, fr) in sets.items():
                for i, atoms in enumerate(fr):
                    atoms.info.update(scf_step=10 * i, run="toy")
                write(data / f"{name}.extxyz", fr, format="extxyz")
            (data / "manifest.json").write_text(json.dumps({"sets": {n: {"role": r} for n, (r, _) in sets.items()}}))
            record = sr.train(model, frames, lif_frames(3, seed=4), out, 123, dtype="float64", batch_size=3,
                              max_iterations=100, log=quiet)
            self.assertEqual([len(q) for q in record["quarters"]], [4] * 4)
            untrained = record["untrained_rmse_on_training_frames"]
            self.assertLess(record["probe-solved"]["train_rmse"], untrained)
            report = sr.evaluate(out, data, model, "cpu", "float64", 3, n_boot=20, workers=1, log=quiet)
            arms = report["arms"]
            self.assertTrue({"probe-solved", "llpr-solved", "mhc-solved", "shallow-solved", "mhc-solved@k3"} <= set(arms))
            self.assertIn("skipped", arms["probe-solved"]["sets"]["far_b"])
            probe, rigid = (arms[a]["sets"]["test_timeblock"] for a in ("probe-solved", "llpr-solved"))
            self.assertAlmostEqual(probe["force_rmse"], rigid["point"]["force_rmse"], places=9)
            self.assertTrue(np.isfinite(rigid["point"]["nll_raw"]))
            path = json.loads((out / "penalty_path.json").read_text())
            self.assertAlmostEqual(path["force_rmse"]["test_timeblock"][record["probe-solved"]["penalty_index"]],
                                   probe["force_rmse"], places=9)
            self.assertLess(max(path["model_minus_linear_rms"].values()), 1e-9)
            self.assertEqual(set(path["model_minus_linear_rms"]), {"probe_solved", "shallow_solved"})
            # LLPR from the stored features equals the published path through the model.
            plain = llpr.predict(out / "models" / "probe_solved_0.model", None, out / "llpr_covariance.npz",
                                 uq_evaluate.read(data / "test_timeblock.extxyz", index=":"))
            stored = np.load(out / "evaluation" / "llpr-solved" / "test_timeblock.npz")
            np.testing.assert_allclose(stored["sigma"], np.concatenate([p["force_sigma"] for p in plain]), rtol=1e-6)
            # Heads differ in their hidden layer, the shallow members only in the last one.
            load = lambda n: dict(torch.load(out / "models" / f"{n}.model", weights_only=False).named_parameters())
            hidden = "readouts.1.linear_1.weight"
            self.assertFalse(torch.equal(load("mhc_solved_0")[hidden], load("mhc_solved_1")[hidden]))
            self.assertTrue(torch.equal(load("shallow_solved_0")[hidden], load("shallow_solved_1")[hidden]))

    def test_a_ladder_on_shared_derivatives_equals_single_runs(self):
        model, pool = single_head_model(), lif_frames(24)
        for i, atoms in enumerate(pool):
            atoms.info.update(config_type="bulk_LiF", scf_step=10 * i, run="toy")
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "ladder"
            data.mkdir()
            write(data / "train_pool.extxyz", pool, format="extxyz")
            write(data / "uqc_calibration.extxyz", lif_frames(3, seed=4), format="extxyz")
            test = lif_frames(4, seed=5)
            for i, atoms in enumerate(test):
                atoms.info.update(scf_step=10 * i, run="toy")
            write(data / "test_timeblock.extxyz", test, format="extxyz")
            (data / "manifest.json").write_text(json.dumps({"sets": {
                "train_pool": {"role": "train"}, "test_timeblock": {"role": "test_timeblock"}}}))
            torch.save(model, Path(tmp) / "toy.model")
            script = Path(tmp) / "evaluate_toy.py"
            script.write_text("""
import argparse, torch
from pathlib import Path
from mlpdft import solved_readouts as sr
ap = argparse.ArgumentParser()
for name in ("--data", "--model", "--run-dir", "--features"):
    ap.add_argument(name, type=Path)
a = ap.parse_args()
sr.evaluate(a.run_dir, a.data, torch.load(a.model, weights_only=False), "cpu", "float64", 3, n_boot=20, workers=1,
            features=a.features)
""")
            command = [sys.executable, str(script), "--data", str(data), "--model", str(Path(tmp) / "toy.model")]
            nodes = ["L12-s1:12:123", "L24-s2:24:223"]
            table = sr.ladder(model, nodes, data, out, command, 2, "cpu", "float64", 3, 100, log=quiet)
            self.assertEqual({r["node"] for r in table}, {"L12-s1", "L24-s2"})
            chosen = sr.rung(24, 12)
            stored = uq_evaluate.read(data / "train_pool.extxyz", index=":")
            monitor = uq_evaluate.read(data / "uqc_calibration.extxyz", index=":")
            alone = sr.train(model, [stored[i] for i in chosen], monitor, Path(tmp) / "alone", 123, dtype="float64",
                             batch_size=3, max_iterations=100, log=quiet)
            shared = json.loads((out / "L12-s1" / "solved_record.json").read_text())
            self.assertEqual(alone["quarters"], shared["quarters"])
            self.assertAlmostEqual(alone["llpr-solved"]["nll"], shared["llpr-solved"]["nll"], places=6)
            one, two = (np.load(p / "weights.npz") for p in (Path(tmp) / "alone", out / "L12-s1"))
            jac = np.load(next((Path(tmp) / "alone" / "features").glob("*.npz")))["J"]
            for arm in ("probe_solved", "shallow_solved"):  # equal forces; weights along null directions may differ
                np.testing.assert_allclose(one[arm] @ jac, two[arm] @ jac, atol=1e-6)
            # A finished ladder is left as it is.
            before = (out / "L12-s1" / "weights.npz").stat().st_mtime_ns
            sr.ladder(model, nodes, data, out, ["false"], 2, "cpu", "float64", 3, 100, log=quiet)
            self.assertEqual(before, (out / "L12-s1" / "weights.npz").stat().st_mtime_ns)

    def test_a_failed_evaluation_is_reported(self):
        model, pool = single_head_model(), lif_frames(8)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write(data / "train_pool.extxyz", pool, format="extxyz")
            write(data / "uqc_calibration.extxyz", lif_frames(2, seed=4), format="extxyz")
            (data / "manifest.json").write_text(json.dumps({"sets": {"train_pool": {"role": "train"}}}))
            lines = []
            with self.assertRaises(SystemExit):
                sr.ladder(model, ["a:8:1"], data, data / "out", ["false"], 1, "cpu", "float64", 4, 20, log=lines.append)
            self.assertEqual(sum("evaluation failed" in line for line in lines), 2)  # tried again once

    def test_evaluations_take_turns_on_the_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock, script = Path(tmp) / "gpu.lock", """
import sys, time
from pathlib import Path
from mlpdft.solved_readouts import gpu_turn
with gpu_turn(Path(sys.argv[1])):
    start = time.time(); time.sleep(0.5); print(start, time.time())
"""
            runs = [subprocess.Popen([sys.executable, "-c", script, str(lock)], stdout=subprocess.PIPE, text=True)
                    for _ in range(2)]
            first, second = sorted([float(x) for x in run.communicate()[0].splitlines()[-1].split()] for run in runs)
            self.assertLessEqual(first[1], second[0])

    def test_the_base_takes_the_foundation_readouts(self):
        small, foundation = single_head_model(0), single_head_model(0)
        with torch.no_grad():
            for name, parameter in small.named_parameters():
                if name.startswith("readouts"):
                    parameter.mul_(3.0)
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(small, Path(tmp) / "small.model")
            torch.save(foundation, Path(tmp) / "foundation.model")
            model, reference = sr.base_model(Path(tmp) / "small.model", Path(tmp) / "foundation.model", "float64")
            self.assertLess(sr.check_base(model, reference, lif_frames(2), "cpu"), 1e-10)
            with torch.no_grad():
                next(model.interactions[0].parameters()).mul_(1.5)  # another body
            with self.assertRaises(RuntimeError):
                sr.check_base(model, reference, lif_frames(2), "cpu")


if __name__ == "__main__":
    unittest.main()
