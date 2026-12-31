"""Last-layer shallow ensemble: cached features, joint fit, saved members (CPU toy model)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from toy_mace import lif_frames, toy_model

from mlpdft import last_layer_ensemble as lle
from mlpdft import llpr
from mlpdft.mace_batches import frames_to_data
from mlpdft.shallow_ensemble import ensemble_nll
from mlpdft.uq_evaluate import load_arms, predict

quiet = lambda *_: None


def single_head_model(seed=0):
    model = toy_model(heads=("Default",), seed=seed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class FeatureTest(unittest.TestCase):
    def test_a_batch_gives_each_frames_own_rows(self):
        model, frames = single_head_model(), lif_frames(5)
        spec = llpr.last_layer(model)
        data = frames_to_data(model, frames)
        single = [llpr.frame_features(model, spec, item) for item in data]
        got = lle.force_features(model, spec, frames, batch_size=2, log=quiet)  # batches of 2, 2 and 1
        np.testing.assert_allclose(got["J"], np.concatenate([s["J"] for s in single], axis=1), atol=1e-12)
        for key in ("forces", "F_rest"):
            np.testing.assert_allclose(got[key], np.concatenate([s[key].ravel() for s in single]), atol=1e-12)
        np.testing.assert_allclose(spec.weights @ got["J"] + got["F_rest"], got["forces"], atol=1e-10)
        np.testing.assert_array_equal(got["reference"],
                                      np.concatenate([a.arrays["REF_forces"].ravel() for a in frames]))


class FitTest(unittest.TestCase):
    """Errors whose size depends on the input: the ensemble must learn where they are large."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.w0 = rng.normal(size=6)
        cls.jac = rng.normal(size=(6, 20000)) * np.array([1, 1, 1, 0.3, 0.1, 0.03])[:, None]
        cls.sigma = 0.02 * np.abs(cls.jac[0]) + 0.005
        cls.target = (cls.w0 + 0.01) @ cls.jac + cls.sigma * rng.normal(size=20000)

    def fit(self, **options):
        return lle.fit_members(self.jac, self.target, self.w0, log=quiet, **options)

    def test_joint_fit_converges_and_finds_the_large_errors(self):
        fit = self.fit(n_members=4, seed=123)
        record = fit["record"]
        self.assertTrue(record["converged"])
        self.assertLess(record["end"]["nll"], record["start"]["nll"] - 0.1)
        self.assertLess(record["max_abs_gradient"], 1e-3)
        self.assertGreaterEqual(record["end"]["rmse_mean_force"], record["rmse_least_squares_last_layer"] - 1e-12)
        predictions = fit["weights"] @ self.jac
        spread = predictions.std(axis=0)
        self.assertGreater(np.corrcoef(spread, self.sigma)[0, 1], 0.8)
        direct = ensemble_nll(torch.as_tensor(predictions), torch.as_tensor(self.target))
        self.assertAlmostEqual(float(direct), record["end"]["nll"], places=9)

    def test_same_seed_same_members(self):
        one, two = self.fit(n_members=3, seed=5), self.fit(n_members=3, seed=5)
        np.testing.assert_array_equal(one["weights"], two["weights"])

    def test_the_draw_is_centred_with_unit_biased_variance(self):
        z = lle.draw_members(4, 20000, 0)
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
        self.assertAlmostEqual(float(z.var(axis=0).mean()), 1.0, places=1)

    def test_whitening_reproduces_the_posterior_covariance(self):
        prior = lle.posterior(self.jac, self.w0 @ self.jac - self.target)
        cov = prior["alpha2"] * np.linalg.inv(self.jac @ self.jac.T + prior["varsigma2"] * np.eye(6))
        np.testing.assert_allclose(prior["whiten"] @ prior["whiten"].T, cov, rtol=1e-8)


class ArmTest(unittest.TestCase):
    def test_written_weights_give_the_linear_forces(self):
        model, frames = single_head_model(), lif_frames(1)
        spec = llpr.last_layer(model)
        feats = llpr.frame_features(model, spec, frames_to_data(model, frames)[0])
        new = spec.weights + np.random.default_rng(0).normal(scale=0.1, size=spec.dim)
        lle.set_last_layer(model, spec, new)
        np.testing.assert_allclose(llpr.last_layer(model).weights, new, atol=1e-12)
        after = llpr.frame_features(model, llpr.last_layer(model), frames_to_data(model, frames)[0])
        np.testing.assert_allclose(after["forces"].ravel(), new @ feats["J"] + feats["F_rest"].ravel(), atol=1e-10)

    def test_multi_head_models_are_refused(self):
        model = toy_model()
        spec = llpr.last_layer(model, "h0")
        with self.assertRaises(ValueError):
            lle.set_last_layer(model, spec, spec.weights)

    def test_arm_trains_only_the_last_layer_and_the_evaluator_reads_it(self):
        model, frames = single_head_model(), lif_frames(6)
        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base.model", Path(tmp) / "lastlayer-toy"
            torch.save(model, base)
            record = lle.train_arm("lastlayer-toy", base, frames, out, frames[:3], n_members=4, dtype="float64",
                                   batch_size=4, max_iterations=100, log=quiet)
            self.assertEqual(record["trained_parameters"], 4 * (6 + 4))
            self.assertLess(record["fit"]["end"]["nll"], record["fit"]["start"]["nll"])
            self.assertEqual(json.loads((out / "last_layer_record.json").read_text())["analysis_features"]["frames"], 3)
            arms = load_arms(out, zero_shot=True)  # no foundation model in the manifest: no extra arm
            self.assertEqual(list(arms), ["lastlayer-toy"])
            mean, sigma, members, _ = predict(arms["lastlayer-toy"], out, frames, "cpu", "float64")
            stored = np.load(out / "features_train.npz")
            weights = np.load(out / "last_layer_weights.npz")["weights"]
            linear = (weights @ stored["J"] + stored["F_rest"]).reshape(4, -1, 3)
            np.testing.assert_allclose(members, linear, atol=1e-9)
            np.testing.assert_allclose(sigma, linear.std(axis=0, ddof=1), atol=1e-9)
            saved = torch.load(out / "models" / "lastlayer_toy_2.model", weights_only=False)
            changed = {n for (n, p), q in zip(saved.named_parameters(), model.parameters()) if not torch.equal(p, q)}
            self.assertEqual(changed, {"readouts.0.linear.weight", "readouts.1.linear_2.weight"})

    def test_bases_are_parsed(self):
        got = lle.parse_bases("lastlayer-a=run/x+y/m.model=ab lastlayer-b=z.model=cd")
        self.assertEqual(got["lastlayer-a"], {"file": "run/x+y/m.model", "sha256": "ab"})
        self.assertEqual(got["lastlayer-b"]["sha256"], "cd")


if __name__ == "__main__":
    unittest.main()
