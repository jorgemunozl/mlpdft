"""Exploratory baselines: sigma = c |F_pred| and the SOAP-distance shift detector."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from mlpdft import exploratory_baselines as eb
from mlpdft import uq_metrics

N_ATOMS = 4


def make_set(root, name, scale, rng, n_frames=12):
    """Dataset frames and the arm's npz; the errors grow with |F_pred|, c_true = 0.1."""
    frames, errs = [], []
    for i in range(n_frames):
        f_pred = scale * rng.normal(size=(N_ATOMS, 3))
        err = 0.1 * np.linalg.norm(f_pred, axis=1, keepdims=True) * rng.normal(size=(N_ATOMS, 3))
        atoms = Atoms("Li2F2", positions=rng.random((N_ATOMS, 3)) * 4, cell=[4, 4, 4], pbc=True)
        atoms.arrays["REF_forces"] = f_pred - err
        atoms.info.update(scf_step=500 * i, run="R")
        frames.append(atoms)
        errs.append(err)
    write(root / "data" / f"{name}.extxyz", frames, format="extxyz")
    frame = np.repeat(np.arange(n_frames), N_ATOMS)
    out = root / "committee" / "evaluation" / "committee"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{name}.npz", err=np.concatenate(errs), sigma=np.full((len(frame), 3), 0.01 * scale),
             frame=frame, scf_step=np.arange(n_frames) * 500, run=np.array(["R"] * n_frames))


@pytest.fixture
def run(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "data").mkdir()
    make_set(tmp_path, "test_timeblock", 1.0, rng)
    make_set(tmp_path, "shift_fdoped", 10.0, rng)
    sets = {"test_timeblock": {"role": "test_timeblock"}, "shift_fdoped": {"role": "shift_composition"}}
    (tmp_path / "data" / "manifest.json").write_text(json.dumps({"sets": sets}))
    rows = {"test_timeblock": {"point": {"force_rmse": 1.0}},
            "shift_fdoped": {"point": {"force_rmse": 2.0}, "shift_auroc_vs_id": 1.0}}
    metrics = {"calibration_set": None, "id_reference_set": "test_timeblock",
               "arms": {"committee": {"sets": rows}, "committee@k4": {"sets": rows}}}
    (tmp_path / "committee" / "evaluation" / "metrics.json").write_text(json.dumps(metrics))
    return tmp_path


def test_force_norm_fit_and_metrics(run):
    result = eb.evaluate_group(run / "committee", run / "data", n_boot=20)
    rows = {(r["sigma_source"], r["set"]): r for r in result["rows"]}
    assert len(rows) == 4  # two sigmas, two sets; the subset variant has no npz
    fit = rows["force_norm", "test_timeblock"]
    assert fit["c"] == pytest.approx(0.1, rel=0.2)
    assert fit["dry_run_in_sample"] and fit["c_fit_set"] == "test_timeblock"
    assert fit["shift_auroc_vs_id"] is None
    shifted = rows["force_norm", "shift_fdoped"]
    assert shifted["c"] == fit["c"]  # applied unchanged
    assert shifted["shift_auroc_vs_id"] == 1.0
    assert shifted["coverage_2sigma_cal"] == pytest.approx(0.95, abs=0.08)
    d = result["arms"]["committee"]["sets"]["test_timeblock"]
    assert np.allclose(d["force_norm"][:, 0], d["force_norm"][:, 2])
    assert fit["c"] == pytest.approx(uq_metrics.nll_scale(d["err"], d["force_norm"]))


def test_soap_auroc_wiring(run):
    arms = eb.evaluate_group(run / "committee", run / "data", n_boot=5)["arms"]
    distances = {"test_timeblock": np.linspace(0, 1, 12), "shift_fdoped": np.linspace(2, 3, 12),
                 "thermal_300K": np.linspace(-2, -1, 6), "far_bli3": np.ones(3)}
    rows = {r["set"]: r for r in eb.soap_rows(distances, arms, "committee")}
    assert set(rows) == {"shift_fdoped", "thermal_300K"}
    assert rows["shift_fdoped"]["soap_auroc"] == 1.0
    assert rows["shift_fdoped"]["sigma_auroc_subsample"] == 1.0
    assert rows["shift_fdoped"]["sigma_auroc_full"] == 1.0
    assert rows["thermal_300K"]["soap_auroc"] == 0.0
    assert rows["thermal_300K"]["sigma_auroc_subsample"] is None


def test_frame_check_fails(run):
    frames = eb.read(run / "data" / "shift_fdoped.extxyz", index=":")
    frames[3].info["scf_step"] += 1
    write(run / "data" / "shift_fdoped.extxyz", frames, format="extxyz")
    with pytest.raises(ValueError, match="scf_step"):
        eb.evaluate_group(run / "committee", run / "data", n_boot=5)
    write(run / "data" / "shift_fdoped.extxyz", frames[:-1], format="extxyz")
    with pytest.raises(ValueError, match="frames"):
        eb.evaluate_group(run / "committee", run / "data", n_boot=5)


def test_every_index():
    assert list(eb.every_index(3, 5)) == [0, 1, 2]
    assert list(eb.every_index(10, 4)) == [0, 2, 5, 7]


def test_soap_distances():
    pytest.importorskip("dscribe")
    rng = np.random.default_rng(1)
    base = Atoms("Li4F4", positions=rng.random((8, 3)) * 5, cell=[5, 5, 5], pbc=True)
    moved = base.copy()
    moved.positions += rng.normal(scale=0.3, size=(8, 3))
    d = eb.soap_frame_distances([base], [base, moved])
    assert d[0] < 1e-3 < d[1]
