"""Committee of five and four kept snapshots (2026-12-11).

Seeds, the committee's member count, the bootstrap draws of members 1-3, the
matched-size subsets and the settings of every cluster node file.
"""

import re
import shutil
import subprocess
import tempfile
import unittest
from math import comb
from pathlib import Path

from toy_mace import lif_frames

from mlpdft import project_run_time as prt
from mlpdft import uq_evaluate
from mlpdft.snapshot_schedule import snapshot_schedule

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "configs" / "shift_ladder" / "nodes"
SEED_SETS = {1: [123, 124, 125, 126, 127], 2: [223, 224, 225, 226, 227], 3: [323, 324, 325, 326, 327]}
EXPECTED_NODES = {f"L{labels}-s{k}" for labels in (250, 500, 1000, 1536) for k in (1, 2, 3)}


class SeedTests(unittest.TestCase):
    def test_parse_seeds_takes_one_to_eight_unique_seeds(self):
        import mlpdft.uq_compare as uc

        self.assertEqual(uc.parse_seeds("123,124,125,126,127"), [123, 124, 125, 126, 127])
        self.assertEqual(uc.parse_seeds("7"), [7])
        self.assertEqual(uc.parse_seeds(",".join(map(str, range(8)))), list(range(8)))
        with self.assertRaisesRegex(ValueError, "1 to 8 unique seeds"):
            uc.parse_seeds(",".join(map(str, range(9))))
        with self.assertRaisesRegex(ValueError, "1 to 8 unique seeds"):
            uc.parse_seeds("123,124,125,126,123")
        with self.assertRaisesRegex(ValueError, "1 to 8 unique seeds"):
            uc.parse_seeds("")

    def test_committee_arms_need_at_least_three_seeds(self):
        import mlpdft.uq_compare as uc

        for arm in uc.COMMITTEE_ARMS:
            for n in (3, 5, 8):
                uc.check_seed_count((arm,), list(range(n)))
            for n in (1, 2):
                with self.assertRaisesRegex(SystemExit, "at least 3"):
                    uc.check_seed_count((arm, "mhc"), list(range(n)))
        uc.check_seed_count(("mhc", "snapshots", "frozen-probe", "shallow-nll", "llpr", "zero-shot"), [123])

    def test_multihead_bootstrap_needs_three_seeds_unless_skipped(self):
        import mlpdft.uq_compare as uc

        uc.check_seed_count(("multihead-bootstrap",), [1, 2, 3, 4, 5])
        with self.assertRaisesRegex(SystemExit, "multihead-bootstrap"):
            uc.check_seed_count(("multihead-bootstrap",), [1, 2])
        uc.check_seed_count(("multihead-bootstrap",), [1, 2], skip_multihead=True)


class BootstrapDrawTests(unittest.TestCase):
    """Each member's block bootstrap is drawn from its own seed alone."""

    def _draw(self, tmp: Path, seeds, names=None) -> dict:
        import mlpdft.uq_compare as uc

        return uc._make_bootstrap_files(lif_frames(14, seed=3), tmp, seeds, 3, names=names)

    def test_members_of_a_three_seed_committee_are_unchanged_in_a_five_seed_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            three = self._draw(tmp / "three", [123, 124, 125], [f"committee_seed_{s}" for s in (123, 124, 125)])
            five_seeds = SEED_SETS[1]
            five = self._draw(tmp / "five", five_seeds, [f"committee_seed_{s}" for s in five_seeds])
            self.assertEqual(sorted(five), sorted(f"committee_seed_{s}" for s in five_seeds))
            for name, path in three.items():
                self.assertEqual(path.read_bytes(), five[name].read_bytes(), name)
            self.assertEqual(len({path.read_bytes() for path in five.values()}), 5)

    def test_default_names_refuse_more_seeds_than_names(self):
        import mlpdft.uq_compare as uc

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(list(self._draw(Path(tmp) / "a", [1, 2, 3])), list(uc.TARGET_HEADS))
            self.assertEqual(list(self._draw(Path(tmp) / "b", [1, 2])), list(uc.TARGET_HEADS[:2]))
            with self.assertRaisesRegex(ValueError, "one name per seed"):
                self._draw(Path(tmp) / "c", [1, 2, 3, 4, 5])
            with self.assertRaisesRegex(ValueError, "one per seed"):
                self._draw(Path(tmp) / "d", [1, 2, 3], ["x", "y"])


class SubsetSizeTests(unittest.TestCase):
    def test_every_ensemble_meets_the_others_at_four_three_and_two(self):
        self.assertEqual(uq_evaluate.subset_sizes(5), [4, 3, 2])
        self.assertEqual(uq_evaluate.subset_sizes(4), [3, 2])
        self.assertEqual(uq_evaluate.subset_sizes(3), [2])
        self.assertEqual(uq_evaluate.subset_sizes(2), [])

    def test_five_and_four_member_arms_are_scored_on_their_subsets(self):
        from test_uq_subsets import run_fixture

        arms = {name: {"kind": "ensemble", "members": [
            {"name": f"{name}_{i}", "model_path": "x", "head": None} for i in range(n)]}
            for name, n in (("committee", 5), ("snapshots", 4))}
        with tempfile.TemporaryDirectory() as tmp:
            report = run_fixture(Path(tmp), arms, n_boot=5)
        variants = {n: a for n, a in report["arms"].items() if "variant_of" in a}
        expected = {"committee@k4": ("committee", 5, 4), "committee@k3": ("committee", 5, 3),
                    "committee@k2": ("committee", 5, 2), "snapshots@k3": ("snapshots", 4, 3),
                    "snapshots@k2": ("snapshots", 4, 2)}
        self.assertEqual(sorted(variants), sorted(expected))
        for name, (parent, m, k) in expected.items():
            v = variants[name]
            self.assertEqual((v["variant_of"], v["variant"]["of_members"], v["variant"]["k"]), (parent, m, k))
            self.assertEqual(v["variant"]["n_subsets"], comb(m, k))
        self.assertEqual(report["subset_sizes"], [2, 3, 4])


def source_env(path: Path) -> dict[str, str]:
    """The settings ``run_shift_ladder.sh`` sees: the file sourced by bash in an empty environment."""
    keys = ("LABELS", "SEEDS", "ARM_GROUPS", "EXTRA_ARGS", "EVAL_ARGS", "DATA_REPO", "DATA_REVISION")
    script = 'set -a; source "$1"; ' + "; ".join(f'printf "%s\\0" "${{{key}:-}}"' for key in keys)
    out = subprocess.run(["bash", "-c", script, "_", str(path)], env={"PATH": "/usr/bin:/bin"},
                         check=True, capture_output=True, text=True).stdout
    return dict(zip(keys, out.split("\0")))


def flag(args: str, name: str) -> int | None:
    match = re.search(rf"(?:^|\s){re.escape(name)}\s+(\d+)(?:\s|$)", args)
    return int(match[1]) if match else None


@unittest.skipUnless(shutil.which("bash"), "needs bash to source the node files")
class NodeFileTests(unittest.TestCase):
    def test_every_node_has_a_committee_of_five_and_four_kept_snapshots(self):
        files = {path.stem: path for path in NODES.glob("*.env")}
        self.assertEqual(set(files), EXPECTED_NODES)
        pins = set()
        for name, path in sorted(files.items()):
            with self.subTest(node=name):
                labels, k = map(int, re.fullmatch(r"L(\d+)-s(\d)", name).groups())
                env = source_env(path)
                self.assertEqual(int(env["LABELS"]), labels)
                seeds = [int(s) for s in env["SEEDS"].split(",")]
                self.assertEqual(seeds, SEED_SETS[k])
                self.assertEqual(len(set(seeds)), 5)
                args = env["EXTRA_ARGS"]
                epochs = flag(args, "--epochs")
                self.assertEqual(flag(args, "--snapshot-count"), 4)
                self.assertEqual(flag(args, "--snapshot-cycle-epochs"), epochs // 3)
                self.assertEqual(flag(args, "--snapshot-burn-in-cycles"), 1)
                for option in ("--snapshot-count", "--snapshot-cycle-epochs", "--snapshot-burn-in-cycles"):
                    self.assertEqual(len(re.findall(rf"(?:^|\s){option}\s", args)), 1, option)
                schedule = snapshot_schedule(epochs, 4, 1, epochs // 3)
                self.assertEqual(schedule.total_epochs, 5 * (epochs // 3))
                self.assertEqual(len(schedule.member_epochs), 4)
                self.assertGreaterEqual(schedule.member_epochs[0], epochs // 3)  # after the burn-in
                # the frozen-body arms come from the runs with solved last layers
                self.assertEqual(env["ARM_GROUPS"].split(), ["snapshots", "committee"])
                pins.add((env["DATA_REPO"], env["DATA_REVISION"]))
        self.assertEqual(len(pins), 1)  # scripts/stage_offline.sh stages one dataset for all

    def test_the_new_node_matches_its_seed_set_siblings_except_seeds_and_groups(self):
        s1, s2 = source_env(NODES / "L1000-s1.env"), source_env(NODES / "L1000-s2.env")
        for key in ("LABELS", "EXTRA_ARGS", "EVAL_ARGS", "DATA_REPO", "DATA_REVISION"):
            self.assertEqual(s1[key], s2[key], key)

    def test_every_cluster_job_carries_the_same_reference_energy_shift(self):
        """ADR-0008, result note 2026-12-17: the unshifted references damage the forces under shift."""
        files = [*NODES.glob("*.env"), ROOT / "configs" / "shift_ladder" / "smoke_cluster.env"]
        for path in files:
            with self.subTest(file=path.name):
                values = re.findall(r"(?:^|\s)--reference-energy-shift\s+(\S+)", source_env(path)["EXTRA_ARGS"])
                self.assertEqual(values, ["-3.08096"])

    def test_every_cluster_job_trains_without_the_weight_penalty_and_checks_its_training(self):
        """ADR-0009, 2027-01-01: MACE's default penalty outweighed the loss; the limit is the training check's."""
        def values(path, option):
            return re.findall(rf"(?:^|\s){option}\s+(\S+)", source_env(path)["EXTRA_ARGS"])

        for path in NODES.glob("*.env"):
            with self.subTest(file=path.name):
                self.assertEqual(values(path, "--weight-decay"), ["0"])
                self.assertEqual(values(path, "--train-rmse-limit"), ["1.02"])
        smoke = ROOT / "configs" / "shift_ladder" / "smoke_cluster.env"
        self.assertEqual(values(smoke, "--weight-decay"), ["0"])
        self.assertEqual(values(smoke, "--train-rmse-limit"), ["1000"])  # a few epochs cannot miss it

    def test_cluster_smoke_trains_a_five_member_committee(self):
        env = source_env(ROOT / "configs" / "shift_ladder" / "smoke_cluster.env")
        self.assertEqual([int(s) for s in env["SEEDS"].split(",")], SEED_SETS[1])
        self.assertEqual(env["ARM_GROUPS"].split(), ["snapshots", "committee"])
        args = env["EXTRA_ARGS"]
        self.assertEqual(flag(args, "--snapshot-count"), 4)
        schedule = snapshot_schedule(flag(args, "--epochs"), 4, flag(args, "--snapshot-burn-in-cycles"),
                                     flag(args, "--snapshot-cycle-epochs"))
        self.assertEqual((schedule.cycle_epochs, schedule.total_epochs, schedule.member_epochs),
                         (2, 10, (3, 5, 7, 9)))


class ProjectionTests(unittest.TestCase):
    def test_committee_cost_scales_with_the_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            five, unset = Path(tmp) / "five.env", Path(tmp) / "unset.env"
            body = 'LABELS=1000\nARM_GROUPS="committee committee-forcefirst"\nEXTRA_ARGS="--epochs 51 --probe-epochs 60"\n'
            five.write_text("SEEDS=123,124,125,126,127\n" + body)
            unset.write_text(body)
            target, default = prt.settings(prt.read_env(five)), prt.settings(prt.read_env(unset))
        self.assertEqual((target.committee_members, default.committee_members), (5, 3))
        measured = {"per_sample": {"full": 0.05, "probe": 0.04}, "per_atom": {"eval_member": 0.001},
                    "shallow_heads": 4, "overhead": {}, "setup": 0.0}
        data = prt.Data(train_atoms=64, monitor_frames=103, monitor_atoms=64, eval_sets=[(300, 64)])
        rows, rows3 = prt.project(measured, default, target, data), prt.project(measured, default, default, data)
        self.assertAlmostEqual(rows["committee"]["train"], 5 * 51 * 1000 * 0.05)
        self.assertAlmostEqual(rows["committee"]["evaluate"], 5 * 300 * 64 * 0.001)
        self.assertAlmostEqual(rows["committee-forcefirst"]["train"], 5 * (51 * 0.05 + 60 * 0.04) * 1000)
        self.assertAlmostEqual(rows3["committee"]["train"], 3 * 51 * 1000 * 0.05)
        self.assertEqual((prt.train_jobs("committee-forcefirst", target), prt.train_jobs("snapshots", target)),
                         (10, 1))


if __name__ == "__main__":
    unittest.main()
