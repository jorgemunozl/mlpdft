import importlib.util
import unittest
from pathlib import Path

import numpy as np

from mlpdft import uq_inference

# src/mlpdft/utils.py shadows the utils/ script folder, so load the script by path.
_PATH = Path(__file__).resolve().parents[1] / "src" / "mlpdft" / "utils" / "simulate_interval_coverage.py"
_SPEC = importlib.util.spec_from_file_location("simulate_interval_coverage", _PATH)
sim = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sim)


class IntervalCoverageTests(unittest.TestCase):
    def test_three_units_give_the_table_of_adr_0009(self):
        result = sim.simulate(3)
        columns = (sim.CHOSEN, "t, 9 cells", "t, replica means", "boot, 3 replicas")
        table = {"replica-dominated": (0.948, 0.684, 0.949, 0.663), "seed-dominated": (0.947, 0.683, 0.620, 0.261),
                 "both": (0.969, 0.706, 0.910, 0.641), "cell noise": (0.988, 0.920, 0.942, 0.723),
                 "both, t3 tails": (0.976, 0.726, 0.901, 0.560)}
        for name, want in table.items():
            got = [result[name]["methods"][c]["coverage"] for c in columns]
            np.testing.assert_allclose(got, want, atol=5.1e-4, err_msg=name)

    def test_the_chosen_interval_is_the_one_of_uq_inference(self):
        d = np.random.default_rng(0).standard_normal((20, 6, 3))
        centre, half = sim.two_way(d, True)
        for i, cells in enumerate(d):
            iv = uq_inference.two_way_interval(cells)
            self.assertAlmostEqual(iv["mean"], centre[i])
            self.assertAlmostEqual(iv["high"] - iv["mean"], half[i])

    def test_detectable_difference_has_the_stated_power(self):
        centre, half = sim.two_way(np.random.default_rng(1).standard_normal((4000, 3, 3)), True)
        delta = sim.detectable(centre, half)
        self.assertAlmostEqual(np.mean(np.abs(centre + delta) > half), 0.8, places=3)
        self.assertLess(np.mean(np.abs(centre + 0.9 * delta) > half), 0.8)
        self.assertGreater(delta, np.median(half))


if __name__ == "__main__":
    unittest.main()
