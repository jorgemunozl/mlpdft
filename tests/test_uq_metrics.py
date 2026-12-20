import unittest

import numpy as np

from mlpdft import uq_metrics as m


def synthetic(n_frames=200, atoms=8, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.01, 0.1, size=(n_frames * atoms, 3))
    err = rng.normal(0.0, scale * sigma)
    frame = np.repeat(np.arange(n_frames), atoms)
    return err, sigma, frame


class MetricTests(unittest.TestCase):
    def test_calibrated_gaussian(self):
        err, sigma, _ = synthetic(n_frames=2000)
        self.assertAlmostEqual(m.coverage(err, sigma, 1.0), 0.6827, delta=0.01)
        self.assertAlmostEqual(m.coverage(err, sigma, 2.0), 0.9545, delta=0.005)
        self.assertAlmostEqual(m.nll_scale(err, sigma), 1.0, delta=0.02)
        self.assertLess(m.miscalibration_area(err, sigma), 0.01)
        self.assertAlmostEqual(m.conformal_multiplier(err, sigma, 0.9), 1.645, delta=0.03)

    def test_overconfidence_is_recovered_by_alpha(self):
        err, sigma, _ = synthetic(n_frames=2000, scale=2.0, seed=1)
        alpha = m.nll_scale(err, sigma)
        self.assertAlmostEqual(alpha, 2.0, delta=0.05)
        self.assertGreater(m.miscalibration_area(err, sigma), 0.1)
        self.assertAlmostEqual(m.coverage(err, alpha * sigma, 1.0), 0.6827, delta=0.01)

    def test_auroc(self):
        rng = np.random.default_rng(2)
        same = m.auroc(rng.normal(size=4000), rng.normal(size=4000))
        self.assertAlmostEqual(same, 0.5, delta=0.02)
        self.assertEqual(m.auroc(np.zeros(5), np.ones(5)), 1.0)
        self.assertEqual(m.auroc(np.ones(5), np.ones(7)), 0.5)

    def test_per_frame_and_per_atom(self):
        err = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        sigma = np.ones((3, 3))
        frame = np.array([0, 0, 1])
        atom_err, atom_sigma = m.per_atom(err, sigma)
        np.testing.assert_allclose(atom_err, [5.0, 0.0, np.sqrt(3)])
        np.testing.assert_allclose(atom_sigma, np.sqrt(3) * np.ones(3))
        rmse, srms = m.per_frame(err, sigma, frame)
        np.testing.assert_allclose(rmse, [np.sqrt(25 / 6), 1.0])
        np.testing.assert_allclose(srms, [1.0, 1.0])

    def test_ranking_detects_informative_sigma(self):
        rng = np.random.default_rng(3)
        frame = np.repeat(np.arange(300), 8)
        sigma = rng.uniform(0.2, 2.0, 300)[frame][:, None] * np.full((len(frame), 3), 0.05)
        err = rng.normal(0.0, sigma)
        _, s_frame = m.per_frame(err, sigma, frame)
        e_frame, _ = m.per_frame(err, sigma, frame)
        self.assertGreater(m.spearman(e_frame, s_frame), 0.5)
        shuffled = np.random.default_rng(4).permutation(s_frame)
        self.assertLess(abs(m.spearman(e_frame, shuffled)), 0.2)

    def test_summarize_with_calibration_and_blocks(self):
        err, sigma, frame = synthetic(n_frames=120, scale=1.5, seed=5)
        block = np.arange(120) // 20
        cal_err, cal_sigma, _ = synthetic(n_frames=200, scale=1.5, seed=6)
        out = m.summarize(err, sigma, frame, block, alpha=m.nll_scale(cal_err, cal_sigma),
                          conformal_q=m.conformal_multiplier(cal_err, cal_sigma, 0.9), n_boot=200)
        point = out["point"]
        self.assertAlmostEqual(point["coverage_1sigma_cal"], 0.6827, delta=0.03)
        self.assertAlmostEqual(point["conformal_coverage_90"], 0.9, delta=0.03)
        for key, (lo, hi) in out["ci95"].items():
            if np.isfinite(point[key]):
                self.assertLessEqual(lo, point[key] + 1e-9, key)
                self.assertGreaterEqual(hi, point[key] - 1e-9, key)

    def test_shift_auroc(self):
        _, sigma_in, frame_in = synthetic(n_frames=100, seed=7)
        _, sigma_out, frame_out = synthetic(n_frames=100, seed=8)
        self.assertAlmostEqual(m.shift_auroc(sigma_in, frame_in, 3 * sigma_out, frame_out), 1.0, delta=0.01)



class DiversityTests(unittest.TestCase):
    def test_ambiguity_decomposition(self):
        rng = np.random.default_rng(3)
        e = rng.normal(size=(4, 500, 3)) + rng.normal(size=(1, 500, 3))
        d = m.ensemble_diversity(e)
        member_mse = np.mean(e.reshape(4, -1) ** 2, axis=1).mean()
        ensemble_mse = np.mean(e.mean(axis=0) ** 2)
        self.assertAlmostEqual(d["spread_fraction"], 1 - ensemble_mse / member_mse, places=12)
        self.assertEqual(d["members"], 4)
        self.assertEqual(len(d["member_rmse"]), 4)

    def test_independent_members(self):
        rng = np.random.default_rng(4)
        d = m.ensemble_diversity(rng.normal(size=(4, 20000, 3)))
        self.assertAlmostEqual(d["error_correlation"], 0.0, delta=0.01)
        self.assertAlmostEqual(d["spread_fraction"], 0.75, delta=0.01)  # 1 - 1/K
        self.assertAlmostEqual(d["mean_gain"], 0.5, delta=0.02)  # 1/sqrt(K)
        self.assertAlmostEqual(d["error_to_spread"], 0.5, delta=0.02)  # sqrt(1/K) / 1

    def test_shared_error_is_invisible_to_the_spread(self):
        rng = np.random.default_rng(5)
        shared = 3.0 * rng.normal(size=(1, 20000, 3))
        own = rng.normal(size=(3, 20000, 3))
        d = m.ensemble_diversity(shared + own)
        self.assertAlmostEqual(d["error_correlation"], 0.9, delta=0.01)  # 9 / (9 + 1)
        self.assertGreater(d["error_to_spread"], 2.5)
        self.assertGreater(d["mean_gain"], 0.9)

    def test_identical_members(self):
        e = np.tile(np.random.default_rng(6).normal(size=(1, 50, 3)), (3, 1, 1))
        d = m.ensemble_diversity(e)
        self.assertAlmostEqual(d["spread_fraction"], 0.0)
        self.assertAlmostEqual(d["mean_gain"], 1.0)
        self.assertEqual(d["error_to_spread"], float("inf"))

    def test_needs_two_members(self):
        with self.assertRaises(ValueError):
            m.ensemble_diversity(np.zeros((1, 5, 3)))

    def test_shift_growth(self):
        rng = np.random.default_rng(7)
        err_id, sigma_id = rng.normal(size=(1000, 3)), np.ones((1000, 3))
        g = m.shift_growth(4 * err_id, 2 * sigma_id, err_id, sigma_id)
        self.assertAlmostEqual(g["sigma_growth"], 2.0)
        self.assertAlmostEqual(g["error_growth"], 4.0)
        self.assertAlmostEqual(g["common_mode_index"], 0.5)



class RiskEnergyTrendTests(unittest.TestCase):
    def test_risk_coverage_is_an_rmse_and_brackets_oracle_and_random(self):
        rng = np.random.default_rng(3)
        sizes = [2 + (i % 3) for i in range(40)]  # unequal frame sizes
        frame = np.repeat(np.arange(40), sizes)
        sigma = np.repeat(np.linspace(0.05, 0.5, 40), sizes)[:, None] * np.ones(3)
        err = rng.normal(size=sigma.shape) * sigma
        rc = m.risk_coverage(err, sigma, frame)
        self.assertEqual(rc["fractions"][-1], 1.0)
        self.assertAlmostEqual(rc["rmse"][-1], float(np.sqrt(np.mean(err ** 2))))  # root of the weighted mean square
        self.assertAlmostEqual(rc["random_rmse"], rc["rmse"][-1])
        # equal frame sizes (as in every design-C set): the oracle is a lower bound
        frame = np.repeat(np.arange(40), 4)
        sigma = np.repeat(np.linspace(0.05, 0.5, 40), 4)[:, None] * np.ones(3)
        err = rng.normal(size=sigma.shape) * sigma
        rc = m.risk_coverage(err, sigma, frame)
        for kept, oracle in zip(rc["rmse"], rc["oracle_rmse"]):
            self.assertGreaterEqual(kept + 1e-12, oracle)
        self.assertLess(rc["rmse"][0], 0.7 * rc["random_rmse"])  # an informative sigma helps

    def test_block_rmse_shows_a_rising_trend(self):
        frame = np.repeat(np.arange(30), 4)
        block = np.arange(30) // 10
        err = np.ones((120, 3)) * np.repeat(1.0 + 0.5 * block, 4)[:, None]
        trend = m.block_rmse(err, frame, block)
        self.assertEqual(trend["blocks"], [0, 1, 2])
        np.testing.assert_allclose(trend["rmse"], [1.0, 1.5, 2.0])
        self.assertAlmostEqual(trend["last_over_first"], 2.0)

    def test_energy_summary_separates_bias_from_spread(self):
        rng = np.random.default_rng(4)
        sigma = np.linspace(0.001, 0.01, 200)
        err = 0.5 + rng.normal(size=200) * sigma  # a reference offset of 0.5 eV/atom
        out = m.energy_summary(err, sigma)
        self.assertAlmostEqual(out["energy_bias"], 0.5, delta=0.002)
        self.assertGreater(out["energy_rmse"], 0.49)
        self.assertLess(out["energy_rmse_centred"], 0.01)
        self.assertGreater(out["energy_spearman"], 0.3)
        self.assertNotIn("energy_spearman", m.energy_summary(err))


class FrameDiagnosticsTests(unittest.TestCase):
    def test_white_noise_frames_are_all_effective(self):
        rng = np.random.default_rng(0)
        values = [m.effective_frames(rng.standard_normal(2000)) for _ in range(40)]
        self.assertGreater(np.mean(values), 0.95 * 2000)
        self.assertLessEqual(max(values), 2000)

    def test_ar1_matches_theory(self):
        rng = np.random.default_rng(1)
        for phi in (0.5, 0.8, 0.9):
            values = []
            for _ in range(40):
                x = np.zeros(4000)
                noise = rng.standard_normal(4000)
                for i in range(1, 4000):
                    x[i] = phi * x[i - 1] + noise[i]
                values.append(m.effective_frames(x))
            theory = 4000 * (1 - phi) / (1 + phi)
            self.assertLess(abs(np.mean(values) / theory - 1), 0.1, phi)

    def test_window_is_the_smallest_that_covers_five_times(self):
        rng = np.random.default_rng(2)
        x = np.cumsum(rng.standard_normal(60))
        y = x - x.mean()
        rho = [np.sum(y[:60 - k] * y[k:]) / np.sum(y * y) for k in range(60)]
        taus = [0.5 + sum(rho[1:w + 1]) for w in range(1, 60)]
        want = next(tau for w, tau in enumerate(taus, 1) if w >= 5 * tau)
        self.assertAlmostEqual(m.integrated_time(x), want)
        self.assertGreaterEqual(m.effective_frames(np.arange(50.0)), 1)
        self.assertEqual(m.effective_frames((-1.0) ** np.arange(50)), 50)  # anticorrelated: capped at N
        self.assertTrue(np.isnan(m.effective_frames(np.ones(50))))

    def test_error_spread(self):
        got = m.error_spread(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        self.assertAlmostEqual(got["err_cv"], np.sqrt(2.5) / 3)
        self.assertAlmostEqual(got["err_iqr_ratio"], 2 / 3)


class SigmaFloorTests(unittest.TestCase):
    """ADR-0009 note 2026-12-19: one sigma floor wherever a metric divides by sigma."""

    def test_floor_is_below_one_float32_spacing_of_resolvable_spreads(self):
        # one member one spacing away among up to five, on a component of 2^-5 eV/A or more
        spacing = np.spacing(np.float32(2.0 ** -5))
        self.assertGreater(spacing / np.sqrt(5), m.SIGMA_FLOOR)
        a = np.float32(0.05)
        pair = np.array([a, np.nextafter(a, np.float32(1))], dtype=np.float32).astype(float)
        self.assertGreater(pair.std(ddof=1), m.SIGMA_FLOOR)

    def test_zero_sigma_gives_finite_metrics(self):
        err, sigma, frame = synthetic(n_frames=50)
        sigma = sigma.copy()
        sigma[:5, 0] = 0.0
        with np.errstate(all="raise"):  # no divide-by-zero anywhere
            row = m.set_metrics(err, sigma, frame, alpha=m.nll_scale(err, sigma),
                                conformal_q=m.conformal_multiplier(err, sigma))
        self.assertTrue(all(np.isfinite(v) for v in row.values()))
        self.assertEqual(m.sigma_check(sigma)["n_floored"], 5)
        self.assertEqual(m.sigma_check(sigma)["n_zero"], 5)

    def test_sigma_above_the_floor_is_untouched(self):
        err, sigma, frame = synthetic(n_frames=50)
        self.assertEqual(m.sigma_check(sigma)["n_floored"], 0)
        # every metric equals the formula without a floor, bit for bit
        self.assertEqual(m.gaussian_nll(err, sigma),
                         float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + 0.5 * (err / sigma) ** 2)))
        self.assertEqual(m.nll_scale(err, sigma), float(np.sqrt(np.mean((err / sigma) ** 2))))
        self.assertEqual(m.coverage(err, sigma, 1.0), float(np.mean(np.abs(err) <= sigma)))
        tiny = sigma.copy()
        tiny[0, 0] = 0.0  # flooring one component changes only that component's terms
        nll = 0.5 * np.log(2 * np.pi * tiny ** 2 + (tiny == 0) * m.SIGMA_FLOOR ** 2) \
            + 0.5 * (err / np.where(tiny == 0, m.SIGMA_FLOOR, tiny)) ** 2
        self.assertAlmostEqual(m.gaussian_nll(err, tiny) / float(np.mean(nll)), 1.0, places=12)

    def test_non_finite_sigma_is_not_hidden(self):
        err, sigma, _ = synthetic(n_frames=10)
        sigma = sigma.copy()
        sigma[0, 0] = np.nan
        sigma[1, 1] = np.inf
        self.assertTrue(np.isnan(m.gaussian_nll(err, sigma)))
        self.assertTrue(np.isnan(m.floor_sigma(sigma)[0, 0]))
        check = m.sigma_check(sigma)
        self.assertEqual((check["n_nonfinite"], check["n_floored"]), (2, 0))

    def test_identical_members_are_reported(self):
        rng = np.random.default_rng(0)
        members = rng.normal(size=(3, 20, 3)).astype(np.float32)
        members[2] = members[0]
        members[1, 0, 0] = members[0, 0, 0]  # one shared component is not a copy
        got = m.identical_members(members)
        self.assertEqual(got["identical_pairs"], [[0, 2]])
        self.assertEqual(got["max_identical_fraction"], 1.0)
        self.assertEqual(m.identical_members(members[:2])["identical_pairs"], [])


if __name__ == "__main__":
    unittest.main()
