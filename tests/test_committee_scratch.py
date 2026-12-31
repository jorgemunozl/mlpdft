"""The committee-scratch arm: the foundation's architecture trained from random weights.

CPU, toy models and synthetic frames only. The "foundation" here is a small
three-element ScaleShiftMACE with the block types of MACE-OMAT-medium (density
interaction blocks, Agnesi transform, ZBL pair repulsion); the data hold only
Li and F, so the scratch model must drop boron.
"""

import argparse
import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

warnings.filterwarnings("ignore")

from toy_mace import lif_frames, toy_model  # first: sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD for e3nn

import numpy as np
import torch
from ase.io import write
from e3nn import o3

from mace import modules

import mlpdft.uq_compare as uc
from mlpdft import convergence_check, project_run_time, timing, uq_evaluate

REPO = Path(__file__).resolve().parents[1]
NODE_ENV = REPO / "configs" / "shift_ladder" / "scratch_committee.env"  # node.env changes with every node
SMOKE_ENV = REPO / "configs" / "shift_ladder" / "smoke_scratch.env"


def toy_foundation(atomic_numbers=(3, 5, 9), seed=0, correlation=2):
    """A 'trained' foundation: random weights, more elements than the data."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(seed)
        model = modules.ScaleShiftMACE(
            r_max=3.5,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes["RealAgnosticDensityResidualInteractionBlock"],
            interaction_cls_first=modules.interaction_classes["RealAgnosticDensityInteractionBlock"],
            num_interactions=2,
            num_elements=len(atomic_numbers),
            hidden_irreps=o3.Irreps("6x0e+6x1o"),
            MLP_irreps=o3.Irreps("4x0e"),
            atomic_energies=np.array([[-1.0 - k for k in range(len(atomic_numbers))]]),
            avg_num_neighbors=30.0,
            atomic_numbers=list(atomic_numbers),
            correlation=correlation,
            gate=torch.nn.functional.silu,
            pair_repulsion=True,
            distance_transform="Agnesi",
            radial_MLP=[8, 8],
            heads=["Default"],
            atomic_inter_scale=[0.7],
            atomic_inter_shift=[0.0],
        )
        with torch.no_grad():  # trained weights are not at their initial values
            for parameter in model.parameters():
                parameter.add_(0.3 * torch.randn_like(parameter))
        return model
    finally:
        torch.set_default_dtype(previous)


def scratch_like(foundation, seed, atomic_numbers=(3, 9)):
    """A fresh model with the toy foundation's architecture and the data's elements."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(seed)
        return modules.ScaleShiftMACE(
            r_max=3.5, num_bessel=4, num_polynomial_cutoff=5, max_ell=2,
            interaction_cls=modules.interaction_classes["RealAgnosticDensityResidualInteractionBlock"],
            interaction_cls_first=modules.interaction_classes["RealAgnosticDensityInteractionBlock"],
            num_interactions=2, num_elements=len(atomic_numbers), hidden_irreps=o3.Irreps("6x0e+6x1o"),
            MLP_irreps=o3.Irreps("4x0e"), atomic_energies=np.array([[-200.0, -800.0]]),
            avg_num_neighbors=12.0, atomic_numbers=list(atomic_numbers), correlation=2,
            gate=torch.nn.functional.silu, pair_repulsion=True, distance_transform="Agnesi",
            radial_MLP=[8, 8], heads=["Default"], atomic_inter_scale=[0.4], atomic_inter_shift=[0.0],
        )
    finally:
        torch.set_default_dtype(previous)


class ArchitectureTests(unittest.TestCase):
    def test_options_carry_every_architectural_choice_of_the_foundation(self):
        architecture = uc._foundation_architecture(toy_foundation())
        self.assertEqual(architecture["model"], "MACE")
        self.assertEqual((architecture["r_max"], architecture["num_radial_basis"], architecture["num_cutoff_basis"]),
                         (3.5, 4, 5))
        self.assertEqual((architecture["max_ell"], architecture["num_interactions"], architecture["correlation"]),
                         (2, 2, 2))
        self.assertEqual((architecture["num_channels"], architecture["max_L"], architecture["hidden_irreps"]),
                         (6, 1, "6x0e+6x1o"))
        self.assertEqual(architecture["interaction_first"], "RealAgnosticDensityInteractionBlock")
        self.assertEqual(architecture["interaction"], "RealAgnosticDensityResidualInteractionBlock")
        self.assertEqual((architecture["MLP_irreps"], architecture["radial_MLP"], architecture["gate"]),
                         ("4x0e", "[8, 8]", "silu"))
        self.assertEqual((architecture["distance_transform"], architecture["pair_repulsion"]), ("Agnesi", True))
        json.dumps(architecture)  # recorded in the run record

    def test_a_first_block_that_mace_cannot_build_from_scratch_is_refused(self):
        foundation = toy_model(heads=("Default",))  # residual first block
        with self.assertRaisesRegex(RuntimeError, "cannot be built from scratch"):
            uc._foundation_architecture(foundation)

    def test_check_accepts_a_fresh_model_and_refuses_copied_or_different_ones(self):
        foundation = toy_foundation()
        architecture = uc._foundation_architecture(foundation)
        with tempfile.TemporaryDirectory() as tmp:
            record = uc._check_scratch_model(scratch_like(foundation, 1), foundation, architecture, Path(tmp), 1)
            self.assertEqual(json.loads((Path(tmp) / "initial_weights.json").read_text()), record)
        self.assertEqual(record["atomic_numbers"], [3, 9])
        self.assertEqual(record["tensors_compared_with_foundation"],
                         len([p for p in scratch_like(foundation, 1).parameters() if p.numel()]))
        self.assertNotEqual(record["initial_weights_sha256"], record["foundation_weights_sha256"])
        self.assertNotEqual(uc._parameter_fingerprint(scratch_like(foundation, 1)),
                            uc._parameter_fingerprint(scratch_like(foundation, 2)))

        copied = scratch_like(foundation, 1)  # one readout tensor taken from the foundation
        with torch.no_grad():
            copied.readouts[1].linear_2.weight.copy_(foundation.readouts[1].linear_2.weight)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "equal to the foundation"):
            uc._check_scratch_model(copied, foundation, architecture, Path(tmp), 1)

        embedded = scratch_like(foundation, 1)  # Li and F rows of the embedding, rescaled as MACE copies them
        rows = foundation.node_embedding.linear.weight.detach().reshape(3, -1)[[0, 2]].flatten()
        with torch.no_grad():
            embedded.node_embedding.linear.weight.copy_(rows / 1.5 ** 0.5)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "node_embedding"):
            uc._check_scratch_model(embedded, foundation, architecture, Path(tmp), 1)

        other = toy_foundation(atomic_numbers=(3, 9), correlation=3)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "architecture differs"):
            uc._check_scratch_model(other, foundation, architecture, Path(tmp), 1)


class FakeConfig:
    path: Path = Path("/nonexistent")

    def __init__(self, model_key, device, dtype, hyperparams, metadata):
        self.model = SimpleNamespace(path=FakeConfig.path)
        self.device, self.dtype, self.hyperparams, self.metadata = device, dtype, hyperparams, metadata

    def write_config_train(self):
        pass


class ScratchTrainingTests(unittest.TestCase):
    """MACE's own trainer on a toy architecture and 6 synthetic frames (seconds)."""

    def setUp(self):
        self.dtype = torch.get_default_dtype()

    def tearDown(self):
        torch.set_default_dtype(self.dtype)

    def _train(self, tmp: Path, seed: int, foundation_path: Path, architecture: dict):
        options = argparse.Namespace(
            forces_weight=None, energy_weight=None, learning_rate=None, patience=None, epochs=51,
            validation="end", dtype="float32", device="cpu", model_key="mace_omat_medium", num_workers=0,
            batch_size=2, valid_batch_size=2, pt_train_file=None, scratch_lr=0.01, scratch_epochs=2)
        paths = []
        for name, count in (("train", 6), ("valid", 2), ("test", 2)):
            path = tmp / f"{name}.extxyz"
            if not path.exists():
                write(path, lif_frames(count, seed=len(name)), format="extxyz")
            paths.append(path)
        FakeConfig.path = foundation_path
        buffer = io.StringIO()
        name = f"scratch_seed_{seed}"
        with patch.object(uc, "Mace_TrainerConfig", FakeConfig), contextlib.redirect_stdout(buffer):
            model_path = uc._run_training(options, name, tmp / name, *paths, seed, options.scratch_epochs,
                                          epochs=options.scratch_epochs, scratch_architecture=architecture,
                                          scratch_reference=foundation_path)
        return model_path, buffer.getvalue()

    def test_members_train_from_distinct_random_weights_with_the_data_elements(self):
        foundation = toy_foundation()
        architecture = uc._foundation_architecture(foundation)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            foundation_path = tmp / "foundation.model"
            torch.save(foundation, foundation_path)
            model_path, out = self._train(tmp, 123, foundation_path, architecture)
            other_path, _ = self._train(tmp, 124, foundation_path, architecture)
            first = json.loads((tmp / "scratch_seed_123" / "initial_weights.json").read_text())
            second = json.loads((tmp / "scratch_seed_124" / "initial_weights.json").read_text())
            run_config = json.loads((tmp / "scratch_seed_123" / "run_config.json").read_text())
            trained = torch.load(model_path, map_location="cpu", weights_only=False)
            self.assertTrue(other_path.is_file())
        self.assertEqual(first["atomic_numbers"], [3, 9])
        self.assertEqual([int(z) for z in trained.atomic_numbers], [3, 9])
        self.assertEqual(first["architecture_signature"], uc._architecture_signature(foundation))
        self.assertEqual(first["architecture_signature"], uc._architecture_signature(trained))
        self.assertEqual(first["tensors_equal_to_foundation"], 0)
        self.assertNotEqual(first["initial_weights_sha256"], second["initial_weights_sha256"])
        self.assertEqual(first["shift"], [0.0])  # MACE's from-scratch model: shift 0, scale from the data
        self.assertNotEqual(first["scale"], [0.7])
        self.assertNotEqual(first["avg_num_neighbors"], 30.0)  # computed from the member's frames
        uc_offset = uc._isolated_atom_energies(lif_frames(2))
        self.assertTrue(np.allclose(first["atomic_energies"], [uc_offset[3], uc_offset[9]]))  # committee's E0s
        self.assertEqual((run_config["from_scratch"], run_config["foundation_model"]), (True, None))
        self.assertEqual((run_config["lr"], run_config["max_num_epochs"]), (0.01, 2))
        self.assertEqual(run_config["architecture"], architecture)
        epochs = [r for r in timing.parse(out.splitlines()) if r["kind"] == "mace_epoch"]
        self.assertEqual([(r["run"], r["epoch"], r["samples"]) for r in epochs],
                         [("scratch_seed_123", 0, 6), ("scratch_seed_123", 1, 6)])
        self.assertIn("committee-scratch: random init from seed 123", out)


class CommitteeScratchArmTests(unittest.TestCase):
    def _committee(self, arm, fingerprints=("a", "b", "c")):
        calls = []

        def fake_run_training(options, name, run_dir, train_file, valid_file, test_file, seed, scheduler_t0,
                              **kwargs):
            calls.append({"name": name, "data": Path(train_file).read_text(), "seed": seed, "t0": scheduler_t0,
                          **kwargs})
            run_dir.mkdir(parents=True)
            if kwargs.get("scratch_architecture") is not None:
                (run_dir / "initial_weights.json").write_text(json.dumps({
                    "initial_weights_sha256": fingerprints[len(calls) - 1], "atomic_numbers": [3, 9],
                    "avg_num_neighbors": 12.0, "scale": [0.4], "shift": [0.0], "n_parameters": 100}))
            return run_dir / f"{name}.model"

        options = argparse.Namespace(seeds=[123, 124, 125], bootstrap_committee=True, bootstrap_block_size=2,
                                     epochs=51, scratch_epochs=300, scratch_lr=0.01)
        with tempfile.TemporaryDirectory() as tmp, patch.object(uc, "_run_training", fake_run_training):
            foundation_path = Path(tmp) / "foundation.model"
            torch.save(toy_foundation(), foundation_path)
            frames = lif_frames(6)
            paths = []
            for name in ("train", "valid", "test"):
                write(Path(tmp) / f"{name}.extxyz", frames, format="extxyz")
                paths.append(Path(tmp) / f"{name}.extxyz")
            with patch.object(uc, "_ensure_foundation_model", lambda *args: foundation_path):
                members, records = uc._train_committee(options, Path(tmp) / "run", arm, frames, *paths)
        return members, records, calls

    def test_members_use_the_committee_bootstraps_and_the_scratch_budget(self):
        _, _, base = self._committee("committee")
        members, records, scratch = self._committee("committee-scratch")
        self.assertEqual([m[0] for m in members], ["scratch_seed_123", "scratch_seed_124", "scratch_seed_125"])
        self.assertEqual([c["data"] for c in scratch], [c["data"] for c in base])  # same bootstrap per seed
        self.assertEqual(len({c["data"] for c in scratch}), 3)
        self.assertEqual([c["seed"] for c in scratch], [123, 124, 125])
        for call in scratch:
            self.assertEqual((call["t0"], call["epochs"]), (300, 300))
            self.assertEqual(call["scratch_architecture"]["interaction"], "RealAgnosticDensityResidualInteractionBlock")
            self.assertNotIn("reinit_readout", call)
        for record in records:
            self.assertEqual((record["arm"], record["from_scratch"], record["foundation_model"]),
                             ("committee-scratch", True, None))
            self.assertEqual((record["lr"], record["epochs"]), (0.01, 300))
            self.assertEqual(record["architecture"]["num_channels"], 6)
        self.assertEqual([r["initial_weights_sha256"] for r in records], ["a", "b", "c"])

    def test_members_with_identical_initial_weights_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, "identical weights"):
            self._committee("committee-scratch", ("a", "b", "a"))

    def test_the_arm_is_known_and_has_its_own_method(self):
        self.assertEqual(uc.parse_arms("committee-scratch"), ("committee-scratch",))
        self.assertEqual(uc.ENSEMBLE_ARM_METHODS["committee-scratch"], "scratch_committee")
        self.assertIn("committee-scratch", uc.ALL_ARMS)
        self.assertIn("committee-scratch", uc.COMMITTEE_ARMS)  # at least three seeds, trained in main


class ScratchEvaluationTests(unittest.TestCase):
    def test_the_arm_is_evaluated_as_a_three_member_ensemble(self):
        rng = np.random.default_rng(0)

        def frames(n, run):
            out = lif_frames(n, seed=int(rng.integers(1000)))
            for i, atoms in enumerate(out):
                atoms.info.update({"run": f"{run}{i % 2}", "scf_step": 10 * i})
            return out

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, run = tmp / "data", tmp / "run"
            data.mkdir()
            run.mkdir()
            manifest = {"sets": {}}
            for name, role in (("cal_replicas", "calibration"), ("test_replicas", "test"), ("shift_far", "shift_far")):
                write(data / f"{name}.extxyz", frames(4, name), format="extxyz")
                manifest["sets"][name] = {"role": role}
            (data / "manifest.json").write_text(json.dumps(manifest))
            members = []
            for seed in (123, 124, 125):
                path = run / f"scratch_seed_{seed}" / f"scratch_seed_{seed}.model"
                path.parent.mkdir()
                torch.save(toy_model(heads=("Default",), seed=seed).float(), path)
                members.append((f"scratch_seed_{seed}", path, None))
            uc._write_arms_manifest(run, {"scratch_committee": members}, None)
            arms = uq_evaluate.load_arms(run, zero_shot=False)
            self.assertEqual(len(arms["committee-scratch"]["members"]), 3)
            self.assertTrue(arms["committee-scratch"]["from_scratch"])
            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float32", block_steps=100, n_boot=10,
                                          target=0.9, zero_shot=False)
            saved = np.load(run / "evaluation" / "committee-scratch" / "test_replicas.npz")
        row = report["arms"]["committee-scratch"]["sets"]["test_replicas"]
        self.assertEqual(row["diversity"]["members"], 3)
        self.assertIn("spearman_frame", row["point"])
        self.assertEqual(saved["member_err"].shape, (3, 32, 3))


class RunnerToolsTests(unittest.TestCase):
    def test_convergence_check_screens_the_scratch_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = [{"name": f"scratch_seed_{s}", "arm": "committee-scratch"} for s in (123, 124, 125)]
            (root / "experiment_manifest.json").write_text(json.dumps({"runs": runs}))
            for seed in (123, 124, 125):
                log = root / f"scratch_seed_{seed}" / "results" / f"scratch_seed_{seed}_run-{seed}_train.txt"
                log.parent.mkdir(parents=True)
                log.write_text("\n".join(json.dumps({"loss": 1.0 / (e + 1), "mode": "opt", "epoch": e})
                                         for e in range(20)) + "\n")
            result = convergence_check.check_run(root)
        self.assertEqual(sorted(result["models"]), [f"scratch_seed_{s}" for s in (123, 124, 125)])

    def test_projection_uses_the_scratch_rate_and_budget(self):
        log = [{"kind": "mace_epoch", "run": run, "epoch": epoch, "samples": 100, "seconds": seconds}
               for run, seconds in (("independent_seed_123", 10.0), ("scratch_seed_123", 4.0)) for epoch in (0, 1, 2)]
        measured = project_run_time.measure(log)
        self.assertAlmostEqual(measured["per_sample"]["scratch"], 0.04)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "node.env"
            path.write_text('LABELS=1000\nARM_GROUPS="committee-scratch"\n'
                            'EXTRA_ARGS="--epochs 51 --scratch-epochs 300 --scratch-lr 0.01"\n')
            target = project_run_time.settings(project_run_time.read_env(path))
        self.assertEqual(target.scratch_epochs, 300)
        data = project_run_time.Data(train_atoms=64, monitor_frames=10, monitor_atoms=64, eval_sets=[(10, 64)])
        rows = project_run_time.project(measured, target, target, data)
        self.assertAlmostEqual(rows["committee-scratch"]["train"], 3 * 300 * 1000 * 0.04)
        del measured["per_sample"]["scratch"]  # not measured: the full fine-tune's rate, with a warning
        rows = project_run_time.project(measured, target, target, data)
        self.assertAlmostEqual(rows["committee-scratch"]["train"], 3 * 300 * 1000 * 0.1)
        text = project_run_time.report(measured, target, target, data, path, deadline_minutes=960)
        self.assertIn("committee-scratch", text)
        self.assertIn("scratch", text.split("WARNING")[-1])


class NodeConfigTests(unittest.TestCase):
    def _sourced(self, env_file: Path, preset: str | None = None) -> dict:
        env = {k: v for k, v in os.environ.items() if k != "DEADLINE_MINUTES"}
        if preset is not None:
            env["DEADLINE_MINUTES"] = preset
        script = ('set -euo pipefail; set -a; source "$1"; set +a; '
                  f'{shlex.quote(sys.executable)} -c "import json, os; print(json.dumps(dict(os.environ)))"')
        out = subprocess.run(["bash", "-c", script, "bash", str(env_file)], env=env, check=True,
                             capture_output=True, text=True).stdout
        return json.loads(out)

    def test_node_env_parses_and_exports_the_deadline(self):
        exported = self._sourced(NODE_ENV)
        self.assertEqual(exported["DEADLINE_MINUTES"], "960")
        self.assertEqual((exported["LABELS"], exported["SEEDS"], exported["ARM_GROUPS"]),
                         ("1000", "123,124,125", "committee-scratch"))
        self.assertEqual(self._sourced(NODE_ENV, preset="600")["DEADLINE_MINUTES"], "600")  # a shorter job limit wins
        self.assertEqual(self._sourced(NODE_ENV, preset="1410")["DEADLINE_MINUTES"], "960")  # 960 bounds the cost
        argv = ["uq_compare", "--arms", exported["ARM_GROUPS"], "--seeds", exported["SEEDS"],
                *shlex.split(exported["EXTRA_ARGS"])]
        with patch.object(sys, "argv", argv):
            options = uc.parse_args()
        self.assertEqual((options.scratch_epochs, options.scratch_lr), (300, 0.01))
        self.assertEqual((options.dtype, options.validation, options.batch_size), ("float32", "end", 16))
        settings = project_run_time.settings(project_run_time.read_env(NODE_ENV))
        self.assertEqual((settings.labels, settings.groups, settings.scratch_epochs), (1000, ["committee-scratch"], 300))

    def test_smoke_config_is_tiny_and_projects_the_node(self):
        exported = self._sourced(SMOKE_ENV)
        argv = ["uq_compare", "--arms", "committee-scratch", *shlex.split(exported["EXTRA_ARGS"])]
        with patch.object(sys, "argv", argv):
            options = uc.parse_args()
        self.assertLessEqual(options.scratch_epochs, 6)
        self.assertLessEqual(int(exported["LABELS"]), 200)
        self.assertEqual(exported["ARM_GROUPS"], "committee-scratch")
        self.assertEqual(exported["PROJECT_TO"], "configs/shift_ladder/node.env")


if __name__ == "__main__":
    unittest.main()
