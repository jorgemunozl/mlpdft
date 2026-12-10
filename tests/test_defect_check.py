"""Tier-0 defect check on the toy MACE model and an 8-atom LiF cell."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from toy_mace import toy_model

# src/mlpdft/utils.py shadows the utils/ script folder, so load the script by path.
_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "mlpdft" / "utils" / "defect_check.py"
_spec = importlib.util.spec_from_file_location("defect_check", _SCRIPT)
defect_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(defect_check)


class DefectCellsTest(unittest.TestCase):
    def test_cell_compositions(self):
        cells, meta = defect_check.build_cells(4.07, 2)
        counts = {k: (v.get_chemical_symbols().count("Li"), v.get_chemical_symbols().count("F"))
                  for k, v in cells.items()}
        self.assertEqual(counts["pristine"], (32, 32))
        self.assertEqual(counts["v_li"], (31, 32))
        self.assertEqual(counts["v_f"], (32, 31))
        self.assertEqual(counts["li_i"], (33, 32))
        self.assertEqual(counts["schottky_bound"], (31, 31))
        self.assertEqual(counts["frenkel_bound"], (32, 32))
        self.assertAlmostEqual(meta["frenkel_separation_angstrom"], np.sqrt(11) / 4 * 4.07, places=6)
        # Interstitial sits sqrt(3)/4 a from its four nearest Li and four nearest F.
        li_i = cells["li_i"]
        d = li_i.get_distances(len(li_i) - 1, range(len(li_i) - 1), mic=True)
        self.assertAlmostEqual(np.sort(d)[0], np.sqrt(3) / 4 * 4.07, places=6)
        self.assertAlmostEqual(np.sort(d)[7], np.sqrt(3) / 4 * 4.07, places=6)

    def test_pair_energies_are_mu_free(self):
        # A perfectly additive "model": E = n_Li e_Li + n_F e_F gives zero pair energies.
        e_li, e_f, n = -2.0, -3.0, 32
        e = {"pristine": n * (e_li + e_f), "v_li": (n - 1) * e_li + n * e_f,
             "v_f": n * e_li + (n - 1) * e_f, "li_i": (n + 1) * e_li + n * e_f,
             "schottky_bound": (n - 1) * (e_li + e_f), "frenkel_bound": n * (e_li + e_f)}
        for value in defect_check.pair_energies(e, n).values():
            self.assertAlmostEqual(value, 0.0, places=10)


class DefectCheckToyModelTest(unittest.TestCase):
    def test_runs_on_toy_committee(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for seed in (0, 1):
                path = Path(tmp) / f"toy{seed}.model"
                torch.save(toy_model(heads=("Default",), seed=seed), path)
                paths.append(str(path))
            out_json = Path(tmp) / "defects.json"
            out = defect_check.main(["--model", paths[0], "--model", f"{paths[1]}::Default",
                                     "--repeat", "1", "--steps", "3", "--mu-li", "-1.9",
                                     "--json", str(out_json)])
            self.assertEqual(len(out["per_model"]), 2)
            first = out["per_model"][0]
            self.assertEqual(first["cells"]["pristine"]["n_atoms"], 8)
            self.assertEqual(first["cells"]["schottky_bound"]["n_atoms"], 6)
            self.assertLessEqual(first["cells"]["v_li"]["steps"], 3)
            for key in ("E_schottky_bound", "E_schottky_isolated", "E_frenkel_isolated", "E_frenkel_bound"):
                self.assertTrue(np.isfinite(out["summary"][key]["mean"]))
            self.assertIn("Ef_v_li", first["single"])
            saved = json.loads(out_json.read_text())
            self.assertEqual(saved["summary"].keys(), out["summary"].keys())


if __name__ == "__main__":
    unittest.main()
