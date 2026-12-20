import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from mlpdft import uq_evaluate


def frames(n, runs, rng, scale=1.0):
    out = []
    for i in range(n):
        a = Atoms("LiF" * 2, positions=rng.normal(size=(4, 3)), cell=[5, 5, 5], pbc=True)
        a.arrays["REF_forces"] = rng.normal(size=(4, 3))
        a.info.update({"run": runs[i % len(runs)], "scf_step": 10 * i, "shift_scale": scale,
                       "REF_energy": float(rng.normal(-100.0, 1.0))})
        out.append(a)
    return out


class EvaluateTests(unittest.TestCase):
    def test_end_to_end_with_mock_predictor(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, run = tmp / "data", tmp / "run"
            data.mkdir()
            run.mkdir()
            sets = {
                "train_pool": ("train", frames(5, ["t"], rng)),
                "cal_replicas": ("calibration", frames(60, ["r1", "r2", "r3"], rng)),
                "test_replicas": ("test", frames(60, ["r4", "r5", "r6"], rng)),
                "shift_far": ("shift_far", frames(60, ["s"], rng, scale=3.0)),
            }
            manifest = {"sets": {}}
            for name, (role, fr) in sets.items():
                write(data / f"{name}.extxyz", fr, format="extxyz")
                manifest["sets"][name] = {"role": role}
            (data / "manifest.json").write_text(json.dumps(manifest))
            arms = {"ens": {"kind": "ensemble", "members": [{"name": "m0", "model_path": "x", "head": None}] * 3},
                    "single": {"kind": "ensemble", "members": [{"name": "m0", "model_path": "x", "head": None}]}}
            (run / "arms_manifest.json").write_text(json.dumps(arms))

            def mock(arm, run_dir, fr, device, dtype):
                ref = np.concatenate([a.arrays["REF_forces"] for a in fr])
                scale = np.concatenate([np.full((len(a), 3), a.info["shift_scale"]) for a in fr])
                sigma = 0.1 * scale  # overconfident by 2x: errors drawn with 0.2 * scale
                mean = ref + rng.normal(0.0, 2 * sigma)
                ref_e = np.array([a.info["REF_energy"] for a in fr])
                energy = {"energy": ref_e + 4 * (0.3 + 0.01 * rng.normal(size=len(fr))),  # 4 atoms per frame
                          "sigma": None, "members": None}
                if len(arm["members"]) > 1:
                    energy["sigma"] = np.full(len(fr), 0.04)
                    return mean, sigma, None, energy
                return mean, None, None, energy

            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100,
                                          n_boot=50, target=0.9, predictor=mock)
            ens = report["arms"]["ens"]
            # Training-budget rules never read the test replicas (ADR-0009 note 2026-12-19).
            self.assertEqual(report["id_reference_set"], "cal_replicas")
            self.assertAlmostEqual(ens["alpha"], 2.0, delta=0.15)
            test_row = ens["sets"]["test_replicas"]
            self.assertEqual(test_row["blocks"], "replica")
            self.assertAlmostEqual(test_row["point"]["conformal_coverage_90"], 0.9, delta=0.05)
            self.assertGreater(ens["sets"]["shift_far"]["shift_auroc_vs_id"], 0.95)
            self.assertIn("accuracy only", report["arms"]["single"]["sets"]["test_replicas"]["note"])
            self.assertTrue((run / "evaluation" / "metrics.json").exists())
            self.assertTrue((run / "evaluation" / "ens" / "shift_far.npz").exists())
            # secondary metrics: energies, risk-coverage, and the time-block trend of a single trajectory
            energy = test_row["energy"]
            self.assertAlmostEqual(energy["energy_bias"], 0.3, delta=0.01)
            self.assertLess(energy["energy_rmse_centred"], 0.02)
            self.assertIn("energy_spearman", energy)
            single = report["arms"]["single"]["sets"]
            self.assertNotIn("energy_spearman", single["test_replicas"]["energy"])
            self.assertEqual(len(test_row["risk_coverage"]["rmse"]), 4)
            self.assertNotIn("risk_coverage", single["test_replicas"])
            self.assertNotIn("block_rmse", test_row)  # replicas, not time blocks
            self.assertEqual(len(single["shift_far"]["block_rmse"]["rmse"]), 6)  # 60 frames x 10 steps / 100
            saved = np.load(run / "evaluation" / "ens" / "test_replicas.npz")
            self.assertEqual(saved["energy_err"].shape, (60,))
            self.assertEqual(saved["energy_sigma"].shape, (60,))


class MemberDiversityTest(unittest.TestCase):
    def test_ensemble_members_are_saved_and_summarised(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, run = tmp / "data", tmp / "run"
            data.mkdir()
            run.mkdir()
            sets = {"cal_replicas": ("calibration", frames(30, ["r1", "r2"], rng)),
                    "test_replicas": ("test", frames(30, ["r3", "r4"], rng)),
                    "shift_far": ("shift_far", frames(30, ["s"], rng, scale=3.0))}
            manifest = {"sets": {}}
            for name, (role, fr) in sets.items():
                write(data / f"{name}.extxyz", fr, format="extxyz")
                manifest["sets"][name] = {"role": role}
            (data / "manifest.json").write_text(json.dumps(manifest))
            member = {"name": "m", "model_path": "x", "head": None}
            (run / "arms_manifest.json").write_text(json.dumps({"ens": {"kind": "ensemble", "members": [member] * 3}}))

            def mock(arm, run_dir, fr, device, dtype):
                ref = np.concatenate([a.arrays["REF_forces"] for a in fr])
                scale = np.concatenate([np.full((len(a), 3), a.info["shift_scale"]) for a in fr])
                # a shared error that grows with the shift, and a small own error per member
                shared = rng.normal(0.0, 0.2 * scale)
                members = np.stack([ref + shared + rng.normal(0.0, 0.05, size=ref.shape) for _ in range(3)])
                return members.mean(axis=0), members.std(axis=0, ddof=1), members

            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100,
                                          n_boot=20, target=0.9, predictor=mock, zero_shot=False)
            rows = report["arms"]["ens"]["sets"]
            diversity = rows["test_replicas"]["diversity"]
            self.assertEqual(diversity["members"], 3)
            self.assertGreater(diversity["error_correlation"], 0.8)
            self.assertNotIn("shift_growth", rows["test_replicas"])
            self.assertLess(rows["shift_far"]["shift_growth"]["common_mode_index"], 0.5)
            saved = np.load(run / "evaluation" / "ens" / "test_replicas.npz")
            self.assertEqual(saved["member_err"].shape, (3, 30 * 4, 3))
            np.testing.assert_allclose(saved["member_err"].mean(axis=0), saved["err"], atol=1e-6)


class SigmaFloorEvaluateTest(unittest.TestCase):
    def test_floored_components_and_identical_members_are_reported(self):
        """Two members agree on a few components: subsets k=2 floor them; a copied member is flagged."""
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, run = tmp / "data", tmp / "run"
            data.mkdir()
            run.mkdir()
            sets = {"cal_replicas": ("calibration", frames(20, ["r1", "r2"], rng)),
                    "test_replicas": ("test", frames(20, ["r3", "r4"], rng)),
                    "shift_far": ("shift_far", frames(20, ["s"], rng, scale=3.0))}
            manifest = {"sets": {}}
            for name, (role, fr) in sets.items():
                write(data / f"{name}.extxyz", fr, format="extxyz")
                manifest["sets"][name] = {"role": role}
            (data / "manifest.json").write_text(json.dumps(manifest))
            member = {"name": "m", "model_path": "x", "head": None}
            arms = {"ens": {"kind": "ensemble", "members": [member] * 3},
                    "copy": {"kind": "ensemble", "members": [member] * 2}}
            (run / "arms_manifest.json").write_text(json.dumps(arms))

            def mock(arm, run_dir, fr, device, dtype):
                ref = np.concatenate([a.arrays["REF_forces"] for a in fr])
                n = len(arm["members"])
                members = np.stack([ref + rng.normal(0.0, 0.05, size=ref.shape) for _ in range(n)])
                members = members.astype(np.float32).astype(float)
                if n == 2:
                    members[1] = members[0]  # a copied model: sigma 0 everywhere
                else:
                    members[1, :4, 0] = members[0, :4, 0]  # members 0 and 1 agree on 4 components
                return members.mean(axis=0), members.std(axis=0, ddof=1), members

            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100,
                                          n_boot=10, target=0.9, predictor=mock, zero_shot=False)
            self.assertEqual(report["sigma_floor"], 1e-9)
            full = report["arms"]["ens"]["sets"]["test_replicas"]
            self.assertEqual(full["sigma_floor"]["n_floored"], 0)
            self.assertEqual(full["member_check"]["identical_pairs"], [])
            pair = report["arms"]["ens@k2"]["sets"]["test_replicas"]
            self.assertEqual(pair["sigma_floor"]["n_floored"], 4)
            self.assertEqual(pair["sigma_floor"]["n_floored_subsets"], [4, 0, 0])
            self.assertTrue(np.isfinite(pair["point"]["nll_cal"]))
            self.assertTrue(np.isfinite(report["arms"]["ens@k2"]["alpha"]))
            copy = report["arms"]["copy"]["sets"]["test_replicas"]
            self.assertEqual(copy["member_check"]["identical_pairs"], [[0, 1]])
            self.assertEqual(copy["sigma_floor"]["n_floored"], copy["sigma_floor"]["n_components"])

class EvaluatorPartsTest(unittest.TestCase):
    def test_batched_forces_match_the_calculator_for_every_head(self):
        import torch
        from mace.calculators.mace import MACECalculator

        from toy_mace import lif_frames, toy_model

        frames = lif_frames(5, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.model"
            torch.save(toy_model(heads=("h0", "h1")), path)
            members = [{"model_path": "toy.model", "head": "h0"}, {"model_path": "toy.model", "head": "h1"}]
            got = uq_evaluate.ensemble_forces(members, Path(tmp), frames, "cpu", "float64", batch_size=2)
            self.assertEqual(got.shape, (2, 5 * 8, 3))
            for index, head in enumerate(("h0", "h1")):
                calc = MACECalculator(model_paths=[str(path)], device="cpu", default_dtype="float64", head=head)
                expected = []
                for atoms in frames:
                    atoms = atoms.copy()
                    atoms.calc = calc
                    expected.append(atoms.get_forces())
                np.testing.assert_allclose(got[index], np.concatenate(expected), atol=1e-10)
            self.assertGreater(np.abs(got[0] - got[1]).max(), 1e-8)
            _, energies = uq_evaluate.ensemble_predictions(members, Path(tmp), frames, "cpu", "float64",
                                                           batch_size=2)
            self.assertEqual(energies.shape, (2, 5))
            for index, head in enumerate(("h0", "h1")):
                calc = MACECalculator(model_paths=[str(path)], device="cpu", default_dtype="float64", head=head)
                expected = []
                for atoms in frames:
                    atoms = atoms.copy()
                    atoms.calc = calc
                    expected.append(atoms.get_potential_energy())
                np.testing.assert_allclose(energies[index], expected, atol=1e-8)

    def test_parallel_bootstrap_matches_in_process(self):
        rng = np.random.default_rng(1)
        tasks = {}
        for name in ("a", "b", "c"):
            frame = np.repeat(np.arange(20), 4)
            sigma = np.abs(rng.normal(0.1, 0.02, size=(80, 3))) + 0.01
            err = rng.normal(size=(80, 3)) * sigma
            tasks[name] = (err, sigma, frame, np.arange(20) // 5, 1.2, 1.5, 0.9, 20)
        serial = uq_evaluate._summaries(tasks, workers=1)
        parallel = uq_evaluate._summaries(tasks, workers=2)
        self.assertEqual(json.dumps(serial, sort_keys=True), json.dumps(parallel, sort_keys=True))

    def test_sets_with_unknown_elements_raise_and_are_skipped(self):
        import torch

        from toy_mace import lif_frames, toy_model

        boron = lif_frames(2, seed=3)[0].copy()
        boron.numbers[0] = 5
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(toy_model(heads=("h0",)), Path(tmp) / "toy.model")
            member = {"model_path": "toy.model", "head": "h0"}
            with self.assertRaises(uq_evaluate.UnsupportedElements) as caught:
                uq_evaluate.ensemble_predictions([member], Path(tmp), [boron], "cpu", "float64")
            self.assertEqual(caught.exception.missing, [5])

        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, run = tmp / "data", tmp / "run"
            data.mkdir()
            run.mkdir()
            sets = {"test_replicas": ("test", frames(30, ["r1", "r2"], rng)),
                    "far_boron": ("shift_far", frames(30, ["s"], rng))}
            manifest = {"sets": {}}
            for name, (role, fr) in sets.items():
                write(data / f"{name}.extxyz", fr, format="extxyz")
                manifest["sets"][name] = {"role": role}
            (data / "manifest.json").write_text(json.dumps(manifest))
            member = {"name": "m", "model_path": "x", "head": None}
            (run / "arms_manifest.json").write_text(json.dumps({"ens": {"kind": "ensemble", "members": [member] * 3}}))

            def mock(arm, run_dir, fr, device, dtype):
                if fr[0].info["run"] == "s":
                    raise uq_evaluate.UnsupportedElements({5})
                ref = np.concatenate([a.arrays["REF_forces"] for a in fr])
                members = np.stack([ref + rng.normal(0.0, 0.1, size=ref.shape) for _ in range(3)])
                return members.mean(axis=0), members.std(axis=0, ddof=1), members

            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100,
                                          n_boot=10, target=0.9, predictor=mock, zero_shot=False)
            rows = report["arms"]["ens"]["sets"]
            self.assertIn("[5]", rows["far_boron"]["skipped"])
            self.assertIn("point", rows["test_replicas"])
            self.assertFalse((run / "evaluation" / "ens" / "far_boron.npz").exists())
            uq_evaluate.print_summary(report)

    def test_zero_shot_is_added_only_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            manifest = {"foundation_model": "/foundation.model",
                        "arms": {"mhc": {"kind": "ensemble", "members": []}}}
            (run / "arms_manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(sorted(uq_evaluate.load_arms(run)), ["mhc", "zero-shot"])
            self.assertEqual(sorted(uq_evaluate.load_arms(run, zero_shot=False)), ["mhc"])


if __name__ == "__main__":
    unittest.main()
