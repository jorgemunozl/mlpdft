"""Matched-size variants of uq_evaluate: k-member subsets of every ensemble, and the shallow warm-up."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from math import comb
from pathlib import Path
from unittest.mock import patch

import numpy as np

import uq_fixture
from mlpdft import uq_evaluate, uq_inference, uq_metrics


def run_fixture(tmp: Path, arms: dict | None = None, **kwargs) -> dict:
    run, data = uq_fixture.build(tmp, arms)
    options = {"device": "cpu", "dtype": "float64", "block_steps": 100, "n_boot": 40, "target": 0.9,
               "predictor": uq_fixture.predictor, "zero_shot": False, "workers": 1}
    options.update(kwargs)
    return uq_evaluate.evaluate(run, data, **options)


def assert_close_tree(test: unittest.TestCase, got, want, path="", rel=1e-12):
    if isinstance(want, dict):
        test.assertEqual(sorted(got), sorted(want), path)
        for k in want:
            assert_close_tree(test, got[k], want[k], f"{path}.{k}", rel)
    elif isinstance(want, list):
        test.assertEqual(len(got), len(want), path)
        for i, (g, w) in enumerate(zip(got, want)):
            assert_close_tree(test, g, w, f"{path}[{i}]", rel)
    elif isinstance(want, float):
        if math.isnan(want):
            test.assertTrue(math.isnan(got), path)
        else:
            test.assertTrue(math.isclose(got, want, rel_tol=rel, abs_tol=1e-14), f"{path}: {got} != {want}")
    else:
        test.assertEqual(got, want, path)


FLOOR_KEYS = ("sigma_floor", "member_check")  # added by the sigma floor (ADR-0009 note 2026-12-19)


def without_floor_keys(arms: dict) -> dict:
    """The arms with each row's sigma-floor and member-check records removed, for the pre-floor golden file."""
    return {name: {**arm, "sets": {set_name: {k: v for k, v in row.items() if k not in FLOOR_KEYS}
                                   for set_name, row in arm["sets"].items()}}
            for name, arm in arms.items()}


def synthetic_pairs(n_subsets, rng, n_frames=24, atoms=4):
    frame = np.repeat(np.arange(n_frames), atoms)
    errs, sigmas = [], []
    for _ in range(n_subsets):
        sigma = np.abs(rng.normal(0.1, 0.03, size=(len(frame), 3))) + 0.01
        errs.append(rng.normal(size=sigma.shape) * sigma * rng.uniform(0.5, 2.0))
        sigmas.append(sigma)
    return errs, sigmas, frame, np.arange(n_frames) // 4


class SummarizeSubsetsTest(unittest.TestCase):
    def test_one_subset_equals_summarize(self):
        errs, sigmas, frame, block = synthetic_pairs(1, np.random.default_rng(0))
        full = uq_metrics.summarize(errs[0], sigmas[0], frame, block, alpha=1.3, conformal_q=1.7, n_boot=30)
        one = uq_metrics.summarize_subsets(errs, sigmas, frame, block, alphas=[1.3], conformal_qs=[1.7], n_boot=30)
        self.assertEqual(one.pop("n_subsets"), 1)
        self.assertEqual(one.pop("subset_points"), [full["point"]])
        self.assertEqual(json.dumps(one, sort_keys=True), json.dumps(full, sort_keys=True))

    def test_point_is_the_mean_and_the_interval_comes_from_shared_draws(self):
        errs, sigmas, frame, block = synthetic_pairs(4, np.random.default_rng(1))
        alphas, qs = [1.0, 1.2, 0.9, 1.5], [1.6, 1.7, 1.5, 2.0]
        got = uq_metrics.summarize_subsets(errs, sigmas, frame, block, alphas=alphas, conformal_qs=qs, n_boot=50)
        singles = [uq_metrics.summarize(e, s, frame, block, alpha=a, conformal_q=q, n_boot=50)
                   for e, s, a, q in zip(errs, sigmas, alphas, qs)]
        for key, value in got["point"].items():
            self.assertAlmostEqual(value, np.mean([s["point"][key] for s in singles]), places=12)
        self.assertEqual(got["subset_points"], [s["point"] for s in singles])
        # the interval: in each draw (the same frames for every subset) average, then take percentiles
        averaged = {k: [] for k in got["point"]}
        for frames in uq_metrics.bootstrap_frames(block, 50):
            draws = [uq_metrics.set_metrics(*uq_metrics._select(e, s, frame, frames), a, q, 0.9)
                     for e, s, a, q in zip(errs, sigmas, alphas, qs)]
            for k in averaged:
                averaged[k].append(np.mean([d[k] for d in draws]))
        for k, values in averaged.items():
            np.testing.assert_allclose(got["ci95"][k], np.percentile(values, [2.5, 97.5]), rtol=1e-12)
        # which is not the average of the subsets' own intervals
        own = np.mean([s["ci95"]["force_rmse"] for s in singles], axis=0)
        self.assertFalse(np.allclose(own, got["ci95"]["force_rmse"]))
        # and summarize draws the same frames as bootstrap_frames
        first = uq_metrics.summarize(errs[0], sigmas[0], frame, block, n_boot=50)
        rmse = [uq_metrics.set_metrics(*uq_metrics._select(errs[0], sigmas[0], frame, f))["force_rmse"]
                for f in uq_metrics.bootstrap_frames(block, 50)]
        np.testing.assert_allclose(first["ci95"]["force_rmse"], np.percentile(rmse, [2.5, 97.5]), rtol=1e-12)

    def test_mean_tree(self):
        a = {"n": 3, "x": 1.0, "l": [1.0, 2.0], "s": "kept", "d": {"y": 2.0}}
        b = {"n": 3, "x": 3.0, "l": [3.0, 6.0], "s": "kept", "d": {"y": 4.0}}
        self.assertEqual(uq_evaluate._mean_tree([a, b]),
                         {"n": 3, "x": 2.0, "l": [2.0, 4.0], "s": "kept", "d": {"y": 3.0}})


class SubsetVariantsTest(unittest.TestCase):
    def test_subset_sizes_and_counts(self):
        self.assertEqual(uq_evaluate.subset_sizes(4), [3, 2])
        self.assertEqual(uq_evaluate.subset_sizes(3), [2])
        self.assertEqual(uq_evaluate.subset_sizes(2), [])
        with tempfile.TemporaryDirectory() as tmp:
            report = run_fixture(Path(tmp))
        arms = report["arms"]
        expected = {"mhc@k3": ("mhc", 4, 3), "mhc@k2": ("mhc", 4, 2), "committee@k2": ("committee", 3, 2)}
        variants = {n: a for n, a in arms.items() if "variant_of" in a}
        self.assertEqual(sorted(variants), sorted(expected))
        for name, (parent, m, k) in expected.items():
            v = variants[name]
            self.assertEqual(v["variant_of"], parent)
            self.assertEqual((v["variant"]["k"], v["variant"]["of_members"]), (k, m))
            self.assertEqual(v["variant"]["n_subsets"], comb(m, k))
            self.assertEqual(len(v["variant"]["subsets"]), comb(m, k))
            self.assertEqual(len(v["alpha_subsets"]), comb(m, k))
            self.assertAlmostEqual(v["alpha"], np.mean(v["alpha_subsets"]))
            for set_name, row in v["sets"].items():
                self.assertEqual(row["n_subsets"], comb(m, k))
                self.assertEqual(row["role"], arms[parent]["sets"][set_name]["role"])
                self.assertEqual(row["diversity"]["members"], k)
                for key, value in row["point"].items():
                    self.assertAlmostEqual(value, np.mean([p[key] for p in row["subset_points"]]), places=12)
        self.assertNotIn("single@k2", arms)
        self.assertIn("shift_auroc_vs_id", arms["mhc@k3"]["sets"]["shift_far"])
        self.assertIn("block_rmse", arms["mhc@k3"]["sets"]["shift_far"])  # one trajectory
        self.assertIn("energy_spearman", arms["mhc@k3"]["sets"]["test_replicas"]["energy"])

    def test_subset_of_every_member_equals_the_full_arm(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(uq_evaluate, "subset_sizes", lambda n: [n] if n > 1 else []):
            report = run_fixture(Path(tmp))
        for arm, m in (("mhc", 4), ("committee", 3)):
            full, whole = report["arms"][arm], report["arms"][f"{arm}@k{m}"]
            self.assertEqual(whole["variant"]["n_subsets"], 1)
            self.assertAlmostEqual(whole["alpha"], full["alpha"], places=12)
            self.assertAlmostEqual(whole["conformal_q"], full["conformal_q"], places=12)
            for name, row in full["sets"].items():
                got = dict(whole["sets"][name])
                for extra in ("n_subsets", "subset_points"):
                    got.pop(extra)
                got["sigma_floor"] = {k: v for k, v in got["sigma_floor"].items() if k != "n_floored_subsets"}
                want = dict(row)
                want.pop("member_check")  # members are checked on the full arm only
                want["diversity"] = {k: v for k, v in want["diversity"].items() if k != "member_rmse"}
                assert_close_tree(self, got, want, f"{arm}/{name}", rel=1e-10)

    def test_by_hand_average_of_one_subset_set(self):
        """mhc@k3 on the test set: score each 3-head subset by hand and average."""
        with tempfile.TemporaryDirectory() as tmp:
            report = run_fixture(Path(tmp), n_boot=5)
            run = Path(tmp) / "run"
            from ase.io import read
            fr = read(Path(tmp) / "data" / "test_replicas.extxyz", index=":")
            cal = read(Path(tmp) / "data" / "cal_replicas.extxyz", index=":")
            arm = {"members": [{"name": f"mhc_{i}"} for i in range(4)]}
            ref = np.concatenate([a.arrays["REF_forces"] for a in fr])
            members = uq_fixture.predictor(arm, run, fr, "cpu", "float64")[2]
            ref_cal = np.concatenate([a.arrays["REF_forces"] for a in cal])
            cal_members = uq_fixture.predictor(arm, run, cal, "cpu", "float64")[2]
        frame = np.repeat(np.arange(len(fr)), 4)
        rmse, nll_cal = [], []
        for drop in range(4):
            keep = [i for i in range(4) if i != drop]
            alpha = uq_metrics.nll_scale(cal_members[keep].mean(0) - ref_cal, cal_members[keep].std(0, ddof=1))
            e, s = members[keep].mean(0) - ref, members[keep].std(0, ddof=1)
            point = uq_metrics.set_metrics(e, s, frame, alpha)
            rmse.append(point["force_rmse"])
            nll_cal.append(point["nll_cal"])
        point = report["arms"]["mhc@k3"]["sets"]["test_replicas"]["point"]
        self.assertAlmostEqual(point["force_rmse"], np.mean(rmse), places=12)
        self.assertAlmostEqual(point["nll_cal"], np.mean(nll_cal), places=12)

    def test_full_arms_are_unchanged(self):
        """Regression: what 601255e wrote for the full arms, with subsets and warm-up lookup on."""
        golden = json.loads(uq_fixture.GOLDEN.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            report = run_fixture(Path(tmp))
            off = run_fixture(Path(tmp) / "off", subsets=False)
        full = {n: a for n, a in report["arms"].items() if "variant_of" not in a}
        self.assertEqual(sorted(full), sorted(golden["arms"]))
        # The sigma floor adds records but changes no value: no sigma of the fixture is below it.
        for arm in full.values():
            for row in arm["sets"].values():
                if "sigma_floor" in row:
                    self.assertEqual(row["sigma_floor"]["n_floored"], 0)
        assert_close_tree(self, json.loads(json.dumps(without_floor_keys(full))), golden["arms"], "arms")
        for key in ("calibration_set", "conformal_target", "dtype"):
            self.assertEqual(report[key], golden[key])
        # Changed on purpose since 601255e: rules 2 and 3 read the calibration replicas
        # (ADR-0009 note 2026-12-19); the metrics themselves are unchanged.
        self.assertEqual((report["id_reference_set"], report["id_reference_note"]),
                         (golden["calibration_set"], "calibration replicas"))
        self.assertEqual(json.dumps(off["arms"], sort_keys=True), json.dumps(full, sort_keys=True))
        self.assertNotIn("subset_sizes", off)

    def test_orx_rows_and_summary_carry_the_variants(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            report = run_fixture(Path(tmp), report_orx=True, orx_rows_only=True)
            uq_evaluate.print_summary(report)
        rows = [json.loads(line[len("::orx:: "):]) for line in out.getvalue().splitlines()
                if line.startswith("::orx:: ")]
        arms = {r["m"]["arm"] for r in rows if r.get("row") == "results"}
        self.assertTrue({"mhc", "committee", "mhc@k3", "mhc@k2", "committee@k2"} <= arms)
        signals = {k for r in rows if "row" not in r for k in r["m"]}
        self.assertIn("force_rmse_mhc_k3", signals)
        self.assertIn("rho_frame_committee_k2", signals)
        self.assertIn("force_rmse_mhc", signals)
        self.assertRegex(out.getvalue(), r"mhc@k3\s+test_replicas\s+force RMSE .*\[mean of 4 subsets of mhc\]")

    def test_no_subsets_switch(self):
        captured = {}

        def fake_evaluate(*args, **kwargs):
            captured.update(kwargs)
            return {"calibration_set": None, "id_reference_set": None, "id_reference_note": "", "arms": {}}

        for argv, subsets in (([], True), (["--no-subsets"], False)):
            with patch.object(uq_evaluate, "evaluate", fake_evaluate), \
                    patch.object(sys, "argv", ["uq_evaluate", "--run-dir", "r", "--dataset-dir", "d",
                                               "--device", "cpu", *argv]), \
                    contextlib.redirect_stdout(io.StringIO()):
                uq_evaluate.main()
            self.assertIs(captured["subsets"], subsets)
            self.assertIs(captured["shallow_warmup"], True)


def shallow_arms():
    heads = [f"shallow_head_{i}" for i in range(4)]
    return {"shallow-nll": {"kind": "ensemble", "method": "shallow_nll",
                            "members": [{"name": h, "model_path": "shallow_nll/models/shallow_nll.model", "head": h}
                                        for h in heads]}}


def write_record(run: Path, warmup: dict) -> None:
    (run / "shallow_nll").mkdir(parents=True, exist_ok=True)
    (run / "shallow_nll" / "shallow_nll_record.json").write_text(json.dumps({"arm": "shallow-nll", "warmup": warmup}))


class ShallowWarmupTest(unittest.TestCase):
    def evaluate(self, tmp: Path, warmup: dict | None, make_model: bool):
        run, data = uq_fixture.build(tmp, shallow_arms())
        if warmup is not None:
            write_record(run, warmup)
        if make_model:
            path = run / "shallow_nll_warmup" / "models" / "shallow_nll_warmup.model"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100, n_boot=10,
                                          target=0.9, predictor=uq_fixture.predictor, zero_shot=False)
        return report, out.getvalue(), run

    def test_skipped_with_a_reason_when_missing(self):
        cases = {
            "no record": (None, False, "no shallow-nll run record"),
            "own trainer": ({"trainer": "own"}, False, "saved no warm-up model (warm-up trainer: own)"),
            "file gone": ({"trainer": "mace", "run": "shallow_nll_warmup",
                           "model": "/cluster/run/shallow_nll_warmup/models/shallow_nll_warmup.model"},
                          False, "warm-up model file not found"),
        }
        for label, (warmup, make_model, reason) in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                report, printed, _ = self.evaluate(Path(tmp), warmup, make_model)
                self.assertNotIn("shallow-warmup", report["arms"])
                self.assertIn(reason, report["variants_skipped"]["shallow-warmup"])
                self.assertIn("skipping variant shallow-warmup", printed)
                self.assertIn("shallow-nll@k3", report["arms"])  # the rest goes on

    def test_record_in_the_experiment_manifest_is_found(self):
        arm = {**shallow_arms()["shallow-nll"]}
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "experiment_manifest.json").write_text(json.dumps(
                {"runs": [{"arm": "mhc"}, {"arm": "shallow-nll", "warmup": {"trainer": "mace", "model": "w.model"}}]}))
            (base / "w.model").write_bytes(b"")
            warm, reason = uq_evaluate.shallow_warmup_arm({**arm, "_base": str(base)})
        self.assertEqual(reason, "")
        self.assertEqual(warm["members"][0]["model_path"], str((base / "w.model").resolve()))

    def test_evaluated_like_mhc_with_its_own_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            # recorded at its cluster path; found in the run directory copied here
            warmup = {"trainer": "mace", "epochs": 30, "run": "shallow_nll_warmup",
                      "model": "/cluster/run/shallow_nll_warmup/models/shallow_nll_warmup.model"}
            report, _, run = self.evaluate(Path(tmp), warmup, make_model=True)
            arms = report["arms"]
            self.assertEqual(list(arms), ["shallow-nll", "shallow-nll@k3", "shallow-nll@k2", "shallow-warmup",
                                          "shallow-warmup@k3", "shallow-warmup@k2"])
            warm = arms["shallow-warmup"]
            self.assertEqual(warm["variant_of"], "shallow-nll")
            self.assertEqual(warm["variant"]["kind"], "warmup")
            self.assertEqual(warm["variant"]["model"],
                             str(run / "shallow_nll_warmup" / "models" / "shallow_nll_warmup.model"))
            self.assertEqual(warm["sets"]["test_replicas"]["diversity"]["members"], 4)
            self.assertIsNotNone(warm["alpha"])
            self.assertTrue((run / "evaluation" / "shallow-warmup" / "test_replicas.npz").exists())
            self.assertEqual(arms["shallow-warmup@k3"]["variant_of"], "shallow-warmup")
            self.assertEqual(arms["shallow-warmup@k3"]["variant"]["n_subsets"], 4)
            self.assertEqual(arms["shallow-warmup@k2"]["variant"]["n_subsets"], 6)
            self.assertNotIn("variants_skipped", report)
            # the warm-up heads are the shallow arm's heads, read from the warm-up model
            names = [s[0] for s in arms["shallow-warmup@k3"]["variant"]["subsets"]]
            self.assertTrue(all(n.startswith("warmup_shallow_head_") for n in names))

    def test_switched_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, data = uq_fixture.build(Path(tmp), shallow_arms())
            report = uq_evaluate.evaluate(run, data, device="cpu", dtype="float64", block_steps=100, n_boot=5,
                                          target=0.9, predictor=uq_fixture.predictor, zero_shot=False,
                                          shallow_warmup=False)
        self.assertNotIn("shallow-warmup", report["arms"])
        self.assertNotIn("variants_skipped", report)


class InferenceIgnoresVariantsTest(unittest.TestCase):
    def test_inference_rebuilds_the_evaluator_s_subsets(self):
        """On one trajectory a cell is the whole set, so both modules must give the same numbers."""
        arms = {name: {"kind": "ensemble", "members": [
            {"name": f"{name}_{i}", "model_path": "x", "head": None} for i in range(n)]}
            for name, n in (("committee", 5), ("mhc", 4))}
        with tempfile.TemporaryDirectory() as tmp:
            evaluated = run_fixture(Path(tmp), arms)
            roles, data = uq_inference.load_runs([Path(tmp) / "run"])
            report = uq_inference.infer(roles, data, reference="committee")
        rows = report["sets"]["test_timeblock"]["arms"]
        self.assertEqual(sorted(rows), sorted(evaluated["arms"]))
        for arm, row in rows.items():
            point = evaluated["arms"][arm]["sets"]["test_timeblock"]["point"]
            for ours, theirs in (("rho_frame", "spearman_frame"), ("rho_atom", "spearman_atom"),
                                 ("miscal_cal", "miscal_area_cal"), ("nll_cal", "nll_cal"),
                                 ("conformal_coverage", "conformal_coverage_90")):
                if ours == "nll_cal" and arm.endswith("@k2"):
                    continue  # set by near-ties of two members, which float32 member_err does not resolve
                self.assertTrue(math.isclose(row[ours]["mean"], point[theirs], rel_tol=1e-5), f"{arm} {ours}")
            self.assertTrue(math.isclose(row["force_rmse"], point["force_rmse"], rel_tol=1e-5), arm)

    def test_variant_in_one_run_only_does_not_break_pooling(self):
        from test_uq_inference import write_runs

        with tempfile.TemporaryDirectory() as tmp:
            dirs = write_runs(Path(tmp), n_seeds=2, per_run=10)
            before = uq_inference.load_runs(dirs)
            metrics = dirs[0] / "evaluation" / "metrics.json"
            report = json.loads(metrics.read_text())
            report["arms"]["shallow-warmup"] = {**report["arms"]["mhc"], "variant_of": "shallow-nll"}
            metrics.write_text(json.dumps(report))
            (dirs[0] / "evaluation" / "shallow-warmup").symlink_to(dirs[0] / "evaluation" / "mhc")
            after = uq_inference.load_runs(dirs)
        self.assertEqual(sorted(after[1]), sorted(before[1]))


if __name__ == "__main__":
    unittest.main()
