import contextlib
import csv
import io
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import stats

from mlpdft import uq_inference as ui
from mlpdft import uq_metrics as um

ATOMS = 4


def _set_frames(runs, per_run, step0=0):
    run = np.repeat(np.array(runs), per_run)
    scf = step0 + 10 * np.arange(len(run))
    return run, scf


MEMBERS = {"committee": 5, "snapshots": 4, "mhc": 4, "shallow-nll": 4}
THERMAL = {"shift_hot": ("shift_thermal", [f"h{i}" for i in range(6)])}


def write_runs(tmp: Path, n_seeds=3, per_run=60, quality=None, seed=0, members=None, extra_sets=None):
    """Seed-set runs in the uq_evaluate layout, with the registered member counts.

    Each frame has a true error scale ``d``. ``quality[arm]`` sets how well the
    arm's sigma follows ``d`` (1 = exactly, 0 = unrelated); ``err_scale[arm]``
    multiplies its errors. Ensemble members share the error and add their own.
    """
    quality = quality or {"committee": 0.5, "snapshots": 0.95, "mhc": 0.5, "shallow-nll": 0.5, "llpr": 0.5}
    err_scale = {"mhc": 2.0}
    members = {**MEMBERS, **(members or {})}
    sets = {"cal_replicas": ("calibration", ["c1", "c2", "c3"]),
            "test_replicas": ("test", ["t1", "t2", "t3"]),
            "test_timeblock": ("test_timeblock", ["tb"]),
            "shift_x": ("shift_chemistry", ["sx"]), **(extra_sets or {})}
    rng = np.random.default_rng(seed)
    truth = {}
    for name, (role, runs) in sets.items():
        run, scf = _set_frames(runs, per_run if len(runs) > 1 else 3 * per_run)
        scale = 3.0 if role.startswith("shift") else 1.0
        truth[name] = (run, scf, scale * rng.lognormal(0, 0.5, len(run)))
    dirs = []
    for s in range(n_seeds):
        r = np.random.default_rng(100 + s)
        ev = tmp / f"seed{s}" / "evaluation"
        report = {"arms": {}}
        for arm in (*members, "llpr", "frozen-probe"):
            report["arms"][arm] = {"sets": {n: {"role": role} for n, (role, _) in sets.items()}}
            (ev / arm).mkdir(parents=True, exist_ok=True)
            for name, (run, scf, d) in truth.items():
                d_atom = np.repeat(d, ATOMS)[:, None]
                err = err_scale.get(arm, 1.0) * d_atom * r.standard_normal((len(d_atom), 3))
                arrays = {}
                if arm == "frozen-probe":
                    sigma = np.full_like(err, np.nan)
                else:
                    q = quality[arm]
                    noise = r.lognormal(0, 0.5, (len(d), 1)).repeat(ATOMS, 0)
                    sigma = np.broadcast_to((d_atom ** q) * noise ** (1 - q) * 0.5, err.shape).copy()
                if arm in members:
                    each = err + sigma * r.standard_normal((members[arm], *err.shape))
                    arrays["member_err"] = each.astype(np.float32)
                    err, sigma = each.mean(axis=0), each.std(axis=0, ddof=1)
                frame = np.repeat(np.arange(len(d)), ATOMS)
                np.savez_compressed(ev / arm / f"{name}.npz", err=err, sigma=sigma, frame=frame,
                                    run=run, scf_step=scf, **arrays)
        (ev / "metrics.json").write_text(json.dumps(report))
        dirs.append(tmp / f"seed{s}")
    return dirs


def verdicts_in(tree) -> list:
    """Every verdict below a node of the report."""
    if isinstance(tree, dict):
        own = [v for k, v in tree.items() if k in ("verdict", "usable_error_bar")]
        return own + [v for child in tree.values() for v in verdicts_in(child)]
    return []


class IntervalTests(unittest.TestCase):
    def test_two_way_matches_the_formula(self):
        cells = np.array([[1.0, 2.0, 3.0], [2.0, 2.5, 4.0], [0.5, 1.5, 2.0]])
        iv = ui.two_way_interval(cells)
        msd = 3 * np.var(cells.mean(axis=1), ddof=1)
        mss = 3 * np.var(cells.mean(axis=0), ddof=1)
        self.assertAlmostEqual(iv["se"], np.sqrt((msd + mss) / 9))
        self.assertAlmostEqual(iv["df"], (msd + mss) ** 2 / (msd ** 2 / 2 + mss ** 2 / 2))
        self.assertAlmostEqual(iv["mean"], cells.mean())
        self.assertLess(iv["low"], iv["mean"])

    def test_one_unit_is_a_seed_interval(self):
        iv = ui.two_way_interval(np.array([[1.0, 2.0, 3.0]]))
        self.assertTrue(iv["conditional"])
        self.assertAlmostEqual(iv["df"], 2.0)

    def test_one_cell_has_a_value_and_no_interval(self):
        iv = ui.two_way_interval(np.array([[2.0]]))
        self.assertEqual(iv["mean"], 2.0)
        self.assertTrue(np.isnan(iv["low"]) and np.isnan(iv["high"]))
        self.assertEqual(ui.compare_verdict(iv, True), "not separated")
        self.assertEqual(ui.accuracy_verdict(iv), "inconclusive")

    def test_holm(self):
        out = ui.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(out["a"]["p_holm"], 0.03)
        self.assertAlmostEqual(out["c"]["p_holm"], 0.06)
        self.assertAlmostEqual(out["b"]["p_holm"], 0.06)
        self.assertEqual([out[k]["reject"] for k in "acb"], [True, False, False])

    def test_seed_inconsistency(self):
        iv = {"low": 0.1, "high": 0.5, "per_seed": [0.3, 0.4, -0.1]}
        self.assertEqual(ui.compare_verdict(iv, True), "inconsistent across seeds")
        self.assertEqual(ui.compare_verdict({"low": -0.5, "high": -0.1, "per_seed": [-0.2, -0.3, -0.1]}, False),
                         "better")


class EndToEndTests(unittest.TestCase):
    def test_verdicts_on_synthetic_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = write_runs(Path(tmp))
            roles, data = ui.load_runs(dirs)
            report = ui.infer(roles, data, {"shift_x": 600})
        test = report["sets"]["test_replicas"]
        self.assertEqual(test["units"], 3)
        self.assertTrue(report["calibrated"])
        snap, mhc = test["arms"]["snapshots"], test["arms"]["mhc"]
        self.assertGreater(snap["delta_rho_frame"]["mean"], 0)
        self.assertEqual(snap["rmse_ratio"]["verdict"], "comparable")
        self.assertEqual(mhc["rmse_ratio"]["verdict"], "worse")
        self.assertEqual(mhc["delta_rho_frame"]["verdict"], "not separated")
        self.assertNotIn("rho_frame", test["arms"]["frozen-probe"])
        self.assertIn("rmse_ratio", test["arms"]["frozen-probe"])
        self.assertEqual(report["reference_arm"], "committee@k4")
        self.assertFalse(report["pipeline_check"])
        self.assertEqual(set(report["primary"]), {f"{a}:{m}" for a in ("snapshots", "mhc", "shallow-nll", "llpr")
                                                   for m in ("rho_frame", "miscal_cal")})
        for res in report["primary"].values():
            self.assertEqual(res["verdict"] in ("better", "worse"), res["p_holm"] <= 0.05)
        self.assertEqual(report["sets"]["shift_x"]["units"], 3)
        self.assertEqual(report["sets"]["shift_x"]["arms"]["committee@k4"]["auroc_vs_id"]["verdict"],
                         "detects the shift")
        self.assertIn("committee@k4", report["leakage"])
        # rule 4: no calibration verdict under shift; rule 10: none at all on test_timeblock
        shifted = report["sets"]["shift_x"]["arms"]["snapshots"]
        self.assertNotIn("verdict", shifted["delta_miscal_cal"])
        self.assertNotIn("usable_error_bar", shifted)
        self.assertIn("verdict", shifted["delta_rho_frame"])
        self.assertEqual(verdicts_in(report["sets"]["test_timeblock"]), [])

    def test_single_trajectory_without_blocks_is_conditional(self):
        with tempfile.TemporaryDirectory() as tmp:
            roles, data = ui.load_runs(write_runs(Path(tmp)))
            report = ui.infer(roles, data)
        shift = report["sets"]["shift_x"]
        self.assertEqual(shift["units"], 1)
        self.assertTrue(shift["arms"]["committee@k4"]["rho_frame"]["conditional"])

    def test_time_blocks_are_never_shorter_than_asked(self):
        fdoped = np.arange(500, 8701, 20)  # 411 frames: 8 full blocks of 1,000 steps and 220 left over
        blocks = ui.time_blocks(fdoped, 1000)
        counts = np.bincount(blocks)
        self.assertEqual(counts.tolist(), [50] * 7 + [61])
        self.assertEqual(ui.time_blocks(np.arange(15980, 18971, 10), 1000).tolist(), [0] * 100 + [1] * 100 + [2] * 100)
        self.assertEqual(set(ui.time_blocks(np.arange(0, 500, 10), 1000)), {0})

    def test_the_drifting_film_gets_no_time_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            roles, data = ui.load_runs(write_runs(Path(tmp)))
            with self.assertRaisesRegex(ValueError, "drifts"):
                ui.infer(roles, data, {"shift_interface": 200})




class MatchedReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dirs = write_runs(Path(tmp.name), per_run=20, extra_sets=THERMAL)
        cls.roles, cls.data = ui.load_runs(cls.dirs)
        cls.report = ui.infer(cls.roles, cls.data)

    def test_cells_are_the_mean_over_hand_computed_subsets(self):
        """committee@k4 from the saved arrays, with none of the module's helpers."""
        want = {k: np.zeros((3, 3)) for k in ("log_rmse", "rho_frame", "miscal_cal", "conformal_coverage")}
        auroc = np.zeros((3, 3))
        for s, run in enumerate(self.dirs):
            with np.load(run / "evaluation" / "committee" / "cal_replicas.npz") as z:
                cal = z["member_err"].astype(float)
            with np.load(run / "evaluation" / "committee" / "shift_x.npz") as z:
                out = z["member_err"].astype(float)
            with np.load(run / "evaluation" / "committee" / "test_replicas.npz") as z:
                test, runs, frame = z["member_err"].astype(float), z["run"], z["frame"]
            for left_out in range(5):
                kept = [m for m in range(5) if m != left_out]
                e_cal, s_cal = cal[kept].mean(0), cal[kept].std(0, ddof=1)
                alpha = np.sqrt(np.mean((e_cal / s_cal) ** 2))
                scores = np.sort(np.abs(e_cal / s_cal).ravel())
                q = scores[int(np.ceil((len(scores) + 1) * 0.9)) - 1]
                s_out = np.sqrt((out[kept].std(0, ddof=1).reshape(-1, ATOMS * 3) ** 2).mean(1))
                for u, replica in enumerate(("t1", "t2", "t3")):
                    atoms = runs[frame] == replica
                    e, sig = test[kept][:, atoms].mean(0), test[kept][:, atoms].std(0, ddof=1)
                    per_frame = [np.sqrt((x.reshape(-1, ATOMS * 3) ** 2).mean(1)) for x in (e, sig)]
                    levels = np.linspace(0.01, 0.99, 99)
                    observed = [np.mean(np.abs(e) <= stats.norm.ppf(0.5 + p / 2) * alpha * sig) for p in levels]
                    want["log_rmse"][u, s] += np.sqrt(np.mean(e ** 2)) / 5
                    want["rho_frame"][u, s] += stats.spearmanr(*per_frame).statistic / 5
                    want["miscal_cal"][u, s] += np.mean(np.abs(observed - levels)) / 5
                    want["conformal_coverage"][u, s] += np.mean(np.abs(e) <= q * sig) / 5
                    auroc[u, s] += np.mean(s_out[:, None] > per_frame[1][None, :]) / 5
        want["log_rmse"] = np.log(want["log_rmse"])
        got = ui.score_arm("committee", self.data["committee"], ["test_replicas"], "cal_replicas", {}, 4)
        row = self.report["sets"]["test_replicas"]["arms"]["committee@k4"]
        for key, cells in want.items():
            np.testing.assert_allclose(got["test_replicas"]["cells"][key], cells, rtol=1e-10, err_msg=key)
            if key in row:
                self.assertAlmostEqual(row[key]["mean"], cells.mean(), places=10)
        self.assertAlmostEqual(row["force_rmse"], np.exp(want["log_rmse"]).mean(), places=10)
        shift = self.report["sets"]["shift_x"]["arms"]["committee@k4"]["auroc_vs_id"]
        self.assertAlmostEqual(shift["mean"], auroc.mean(), places=10)
        self.assertEqual((shift["units"], shift["seeds"]), (3, 3))
        # a paired comparison subtracts those cells
        mhc = ui.score_arm("mhc", self.data["mhc"], ["test_replicas"], "cal_replicas", {})["test_replicas"]["cells"]
        delta = self.report["sets"]["test_replicas"]["arms"]["mhc"]["delta_rho_frame"]
        self.assertAlmostEqual(delta["mean"], (mhc["rho_frame"] - want["rho_frame"]).mean(), places=10)
        self.assertAlmostEqual(self.report["primary"]["mhc:rho_frame"]["p"], delta["p"])

    def test_full_committee_and_size_curves_are_exploratory(self):
        arms = self.report["sets"]["test_replicas"]["arms"]
        curves = {f"{a}@k{k}" for a in MEMBERS for k in (2, 3)}
        flagged = {a for a, row in arms.items() if row["exploratory"]}
        self.assertEqual(flagged, curves | {"committee"})
        self.assertEqual(next(iter(arms)), "committee@k4")
        for arm in flagged:
            self.assertEqual(verdicts_in(arms[arm]), [], arm)
            self.assertIn("delta_rho_frame", arms[arm])
        self.assertFalse(any(key.split(":")[0] in flagged for key in self.report["primary"]))
        self.assertFalse(self.report["sets"]["test_replicas"]["exploratory"])
        self.assertTrue(self.report["sets"]["shift_x"]["exploratory"])

    def test_thermal_shift_set_has_six_replica_units(self):
        entry = self.report["sets"]["shift_hot"]
        self.assertEqual((entry["role"], entry["units"], entry["exploratory"]), ("shift_thermal", 6, True))
        for arm in ("committee@k4", "mhc", "llpr"):
            row = entry["arms"][arm]
            self.assertEqual((row["rho_frame"]["units"], row["rho_frame"]["seeds"]), (6, 3))
            self.assertFalse(row["rho_frame"]["conditional"])
            self.assertEqual((row["auroc_vs_id"]["units"], row["auroc_vs_id"]["verdict"]), (3, "detects the shift"))
            self.assertEqual(row["auroc_vs_id_by_shift_replica"]["units"], 6)
            self.assertAlmostEqual(row["auroc_vs_id_by_shift_replica"]["mean"], row["auroc_vs_id"]["mean"])
            self.assertEqual(row["diagnostics"]["trajectories"], 6)
        self.assertFalse(any("shift_hot" in key for key in self.report["primary"]))

    def test_diagnostics_are_per_trajectory_and_averaged_over_cells(self):
        values = []
        for d in self.data["llpr"]["test_replicas"]:
            rmse, _ = um.per_frame(d["err"], d["sigma"], d["frame"])
            values += [(x.std(ddof=1) / x.mean(), um.effective_frames(x)) for x in rmse.reshape(3, 20)]
        got = self.report["sets"]["test_replicas"]["arms"]["llpr"]["diagnostics"]
        for i, key in enumerate(("err_cv", "n_eff")):
            column = [v[i] for v in values]
            self.assertAlmostEqual(got[key]["mean"], np.mean(column))
            self.assertAlmostEqual(got[key]["min"], min(column))
            self.assertAlmostEqual(got[key]["max"], max(column))
        self.assertTrue(got["exploratory"])
        self.assertIn("n_eff_sigma", got)
        probe = self.report["sets"]["test_replicas"]["arms"]["frozen-probe"]["diagnostics"]
        self.assertIn("err_iqr_ratio", probe)
        self.assertNotIn("n_eff_sigma", probe)

    def test_uneven_frames_are_refused(self):
        d = {"run": np.array(["a"] * 4), "scf_step": np.array([0, 10, 20, 35])}
        with self.assertRaisesRegex(ValueError, "not evenly spaced"):
            ui.trajectories(d, "x")
        with self.assertRaisesRegex(ValueError, "not evenly spaced"):  # steps never recorded
            ui.trajectories({**d, "scf_step": np.full(4, -1)}, "x")
        d = {"run": np.array(["a", "b", "a", "b"]), "scf_step": np.array([10, 0, 0, 7])}
        self.assertEqual([g.tolist() for g in ui.trajectories(d, "x")], [[2, 0], [1, 3]])

    def test_another_label_rung_has_no_primary_family(self):
        report = ui.infer(self.roles, self.data, labels=250)
        self.assertEqual(report["primary"], {})
        self.assertTrue(report["sets"]["test_replicas"]["exploratory"])
        self.assertEqual(report["sets"]["test_replicas"]["arms"]["mhc"]["rmse_ratio"]["verdict"], "worse")

    def test_family_sizes_and_members_are_enforced(self):
        def without(*arms):
            return {a: s for a, s in self.data.items() if a not in arms}

        def cut(arm, n):
            return {**self.data, arm: {name: [{**d, "member_err": d["member_err"][:n]} for d in seeds]
                                       for name, seeds in self.data[arm].items()}}

        for data, message in ((cut("committee", 3), "committee has 3 members, not 5"),
                              (cut("committee", 4), "committee has 4 members, not 5"),
                              (cut("mhc", 3), "mhc has 3 members, not 4"),
                              (without("llpr"), "llpr is missing"), (without("snapshots"), "snapshots is missing"),
                              ({a: {n: s[:2] for n, s in sets.items()} for a, sets in self.data.items()},
                               "2 seed sets, not 3")):
            with self.assertRaisesRegex(ValueError, message):
                ui.infer(self.roles, data)
        mixed = cut("mhc", 3)
        mixed["mhc"]["shift_x"] = self.data["mhc"]["shift_x"]
        with self.assertRaisesRegex(ValueError, "number of members differs"):
            ui.infer(self.roles, mixed)

    def test_full_committee_reference_is_a_pipeline_check(self):
        report = ui.infer(self.roles, self.data, reference="committee")
        self.assertTrue(report["pipeline_check"])
        self.assertEqual((report["reference_arm"], report["primary"]), ("committee", {}))
        self.assertEqual(verdicts_in(report["sets"]), [])
        self.assertNotIn("rmse_ratio", report["sets"]["test_replicas"]["arms"]["committee"])
        with self.assertRaisesRegex(ValueError, "the reference is"):
            ui.infer(self.roles, self.data, reference="mhc")

    def test_identical_members_are_floored_not_undefined(self):
        """Two float32 members can agree on a component: sigma 0 is raised to the floor, alpha stays finite.

        Before the sigma floor (ADR-0009 note 2026-12-19) alpha was infinite and
        every calibrated metric of that cell NaN.
        """
        data = {a: {n: [dict(d) for d in seeds] for n, seeds in sets.items()} for a, sets in self.data.items()}
        tied = data["mhc"]["cal_replicas"][0]["member_err"].copy()
        tied[1, 0, 0] = tied[0, 0, 0]
        data["mhc"]["cal_replicas"][0]["member_err"] = tied
        report = ui.infer(self.roles, data)
        row = report["sets"]["test_replicas"]["arms"]["mhc@k2"]
        self.assertNotIn("undefined_cells", row["miscal_cal"])
        self.assertTrue(np.isfinite(row["miscal_cal"]["mean"]))
        self.assertTrue(np.isfinite(row["rho_frame"]["mean"]))
        self.assertEqual(len(report["primary"]), 8)


class LayoutAndOutputTests(unittest.TestCase):
    def test_arm_groups_are_read_as_one_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = write_runs(Path(tmp), n_seeds=1, per_run=10)
            flat = ui.load_runs(dirs)
            ev = dirs[0] / "evaluation"
            report = json.loads((ev / "metrics.json").read_text())
            for arm, entry in report["arms"].items():
                group = dirs[0] / f"group-{arm}" / "evaluation"
                group.mkdir(parents=True)
                (ev / arm).rename(group / arm)
                (group / "metrics.json").write_text(json.dumps({"arms": {arm: entry}}))
            (ev / "metrics.json").unlink()
            grouped = ui.load_runs(dirs)
            self.assertEqual(grouped[0], flat[0])
            self.assertEqual(sorted(grouped[1]), sorted(flat[1]))
            again = dirs[0] / "group-again" / "evaluation"
            again.mkdir(parents=True)
            (again / "metrics.json").write_text(json.dumps({"arms": {"mhc": report["arms"]["mhc"]}}))
            with self.assertRaisesRegex(ValueError, "two arm groups"):
                ui.load_runs(dirs)
            with self.assertRaisesRegex(ValueError, "no evaluation/metrics.json"):
                ui.load_runs([Path(tmp) / "nowhere"])

    def test_arms_on_different_frames_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = write_runs(Path(tmp), n_seeds=1, per_run=10)
            path = dirs[0] / "evaluation" / "mhc" / "shift_x.npz"
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            np.savez_compressed(path, **{**arrays, "scf_step": arrays["scf_step"] + 10})
            with self.assertRaisesRegex(ValueError, "not the frames"):
                ui.load_runs(dirs)

    def run_main(self, *args):
        with patch.object(sys, "argv", ["uq_inference", *map(str, args)]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            ui.main()
        return out.getvalue()

    def test_command_line_table_and_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dirs = write_runs(tmp / "full", per_run=12)
            self.run_main("--runs", *dirs, "--out", tmp / "r.json", "--table", tmp / "r.csv")
            report = json.loads((tmp / "r.json").read_text())
            with (tmp / "r.csv").open(newline="") as fh:
                rows = {(r["set"], r["arm"]): r for r in csv.DictReader(fh)}
            self.assertEqual(len(rows), sum(len(s["arms"]) for s in report["sets"].values()))
            row, source = rows["test_replicas", "snapshots"], report["sets"]["test_replicas"]["arms"]["snapshots"]
            self.assertAlmostEqual(float(row["force_rmse_meV_per_A"]), 1000 * source["force_rmse"], delta=0.01)
            for key in ("rmse_ratio", "rho_frame", "miscal_cal"):
                for column, end in ((key, "mean"), (f"{key}_low", "low"), (f"{key}_high", "high")):
                    self.assertAlmostEqual(float(row[column]), source[key][end], places=4)
            self.assertAlmostEqual(float(row["n_eff"]), source["diagnostics"]["n_eff"]["mean"], places=3)
            self.assertEqual(row["verdict_accuracy"], source["rmse_ratio"]["verdict"])
            self.assertEqual(row["verdict_rho_vs_reference"], source["delta_rho_frame"]["verdict"])
            self.assertEqual((row["exploratory"], row["reference_arm"]), ("False", "committee@k4"))
            self.assertEqual(rows["test_replicas", "committee@k4"]["rmse_ratio"], "")
            self.assertEqual(rows["test_replicas", "frozen-probe"]["rho_frame"], "")
            self.assertEqual(rows["test_replicas", "mhc@k3"]["exploratory"], "True")
            self.assertEqual(rows["shift_x", "mhc"]["exploratory"], "True")

            small = write_runs(tmp / "small", n_seeds=1, per_run=10, members={"committee": 3, "snapshots": 3})
            with self.assertRaisesRegex(SystemExit, "--reference committee"):
                self.run_main("--runs", *small, "--out", tmp / "s.json")
            self.assertFalse((tmp / "s.json").exists())
            said = self.run_main("--runs", *small, "--out", tmp / "s.json", "--reference", "committee")
            self.assertIn("pipeline check", said)
            # one trajectory and one seed set: null, not NaN, in the file
            shift = json.loads((tmp / "s.json").read_text())["sets"]["shift_x"]["arms"]["committee"]
            self.assertIsNone(shift["rho_frame"]["low"])


if __name__ == "__main__":
    unittest.main()
