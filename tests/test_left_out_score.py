"""mlpdft.left_out_score: which frames decide the pilot, and the 10 % rule (ADR-0009, 2027-01-01)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms

from mlpdft.constants import ENERGY_KEY, FORCE_KEY
from mlpdft.left_out_score import compare, errors, left_out, member_files, rmse


def frame(step, atoms=2, run="A"):
    a = Atoms("LiF" * (atoms // 2), positions=np.zeros((atoms, 3)))
    a.info.update({"run": run, "scf_step": step, ENERGY_KEY: -1.0 * atoms})
    a.arrays[FORCE_KEY] = np.zeros((atoms, 3))
    return a


class LeftOutScoreTest(unittest.TestCase):
    def test_left_out_frames_are_those_the_bootstrap_never_drew(self):
        rung = [frame(s) for s in range(6)]
        kept = left_out(rung, [frame(1), frame(1), frame(4)])
        self.assertEqual([a.info["scf_step"] for a in kept], [0, 2, 3, 5])

    def test_the_same_step_of_another_run_is_another_frame(self):
        rung = [frame(1), frame(1, run="B")]
        self.assertEqual([a.info["run"] for a in left_out(rung, [frame(1)])], ["B"])

    def test_unknown_or_repeated_frames_are_refused(self):
        with self.assertRaises(ValueError):
            left_out([frame(1)], [frame(2)])
        with self.assertRaises(ValueError):
            left_out([frame(1), frame(1)], [frame(1)])

    def test_rmse_runs_over_components_and_weights_frames_by_their_atoms(self):
        frames = [frame(0, 2), frame(1, 4)]
        forces = np.concatenate([np.full((2, 3), 0.003), np.full((4, 3), 0.001)])
        e = errors(forces, np.array([-2.0 + 0.002, -4.0]), frames)
        self.assertAlmostEqual(rmse(e), 1000 * np.sqrt((forces ** 2).mean()), places=9)
        np.testing.assert_allclose(e["energy"], [0.001, 0.0], atol=1e-12)

    def test_a_recipe_is_replaced_only_by_a_fall_of_ten_percent(self):
        frames = [frame(s) for s in range(20)]
        reference = errors(np.full((40, 3), 0.001), np.full(20, -2.0), frames)
        for factor, replaced in ((0.89, True), (0.95, False), (1.2, False)):
            result = compare(errors(np.full((40, 3), 0.001 * factor), np.full(20, -2.0), frames), reference)
            self.assertEqual(result["replaces_recipe"], replaced)
            self.assertAlmostEqual(result["change"], factor - 1)
            self.assertEqual(len(result["block_change"]), 10)

    def test_member_files_wants_exactly_one_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            member = {"name": "independent_seed_123", "model_path": "m/x.model", "head": None}
            for count in (1, 2):
                Path(tmp, "arms_manifest.json").write_text(
                    json.dumps({"arms": {"committee": {"members": [member] * count}}}))
                if count == 1:
                    model, drawn = member_files(Path(tmp))
                    self.assertEqual(model.name, "x.model")
                    self.assertEqual(drawn.name, "committee_seed_123_bootstrap.extxyz")
                else:
                    with self.assertRaises(ValueError):
                        member_files(Path(tmp))


if __name__ == "__main__":
    unittest.main()
