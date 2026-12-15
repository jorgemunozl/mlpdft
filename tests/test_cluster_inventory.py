"""scripts/cluster_inventory.py: expected vs received cluster outputs."""
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "cluster_inventory", Path(__file__).resolve().parents[1] / "scripts" / "cluster_inventory.py")
ci = importlib.util.module_from_spec(spec)
sys.modules["cluster_inventory"] = ci  # dataclasses look the module up
spec.loader.exec_module(ci)

MD_IN = "&control\n    calculation = 'md',\n    nstep = 3,\n/\n"
MD_DONE = ("Entering Dynamics:    iteration =  3\n"
           "The maximum number of steps has been reached.\nEnd of molecular dynamics calculation\nJOB DONE.\n")


def make_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    camp = repo / ci.QE_CAMPAIGN
    for job in ("stage1_pilot/bulk_svr_s101", "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"):
        (camp / job).mkdir(parents=True)
        (camp / job / "job.sbatch").write_text("#!/bin/bash\n")
        (camp / job / "pw.in").write_text(MD_IN)
    cut = camp / "stage2_cutoff" / "bulk_LiF"
    (cut / "inputs").mkdir(parents=True)
    (cut / "job.sbatch").write_text("#!/bin/bash\n")
    for name in ("f0_ec40_k3", "f0_ec80_k3"):
        (cut / "inputs" / f"{name}.in").write_text("x\n")
    nodes = repo / ci.NODES
    nodes.mkdir(parents=True)
    (nodes / "L250-s1.env").write_text(
        'LABELS=250\nSEEDS=123,124\nARM_GROUPS="${ARM_GROUPS:-zero-shot frozen-probe,llpr committee}"\n'
        "RESULTS_REPO=owner/runs\n")
    (repo / ci.SMOKE_ENV).write_text('ARM_GROUPS="shallow-nll snapshots"\n')
    return repo


def received(root: Path) -> None:
    qe = root / ci.QE_DIR
    (qe / "stage1_pilot/bulk_svr_s101").mkdir(parents=True)
    (qe / "stage1_pilot/bulk_svr_s101/pw.in").write_text(MD_IN)
    (qe / "stage1_pilot/bulk_svr_s101/pw.out").write_text(MD_DONE)
    out = qe / "stage2_cutoff/bulk_LiF/outputs"
    out.mkdir(parents=True)
    (out / "f0_ec40_k3.out").write_text("JOB DONE.\n")


def by_name(items):
    return {i.name: i for i in items}


def test_qe_expected_vs_received(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    received(root)
    items = by_name(ci.qe_items(repo, root))
    assert items["stage1_pilot/bulk_svr_s101"].status == "ok"
    assert "3/3 MD steps" in items["stage1_pilot/bulk_svr_s101"].detail
    assert items["stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"].status == "missing"
    assert "qe_stage3_results.tar.gz" in items["stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"].fetch
    cut = items["stage2_cutoff/bulk_LiF"]
    assert cut.status == "incomplete" and "1/2" in cut.detail and "f0_ec80_k3" in cut.detail


def test_md_cut_at_max_seconds_and_restart_chain(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    job = root / ci.QE_DIR / "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"
    job.mkdir(parents=True)
    (job / "pw.out").write_text("Entering Dynamics:    iteration =  2\nMaximum CPU time exceeded\nJOB DONE.\n")
    item = by_name(ci.qe_items(repo, root))["stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"]
    assert item.status == "incomplete" and "max_seconds" in item.detail
    (job / "pw.restart1.out").write_text(MD_DONE)
    item = by_name(ci.qe_items(repo, root))["stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"]
    assert item.status == "ok" and "pw.restart1.out" in item.detail


def test_gpu_node_states(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    assert ci.gpu_node_item(repo, root, "L250-s1").status == "missing"
    node = root / ci.GPU_DIR / "L250-s1"
    for gid in ("zero-shot", "frozen-probe+llpr", "committee"):
        (node / gid / "evaluation").mkdir(parents=True)
        (node / gid / "evaluation" / "metrics.json").write_text("{}")
    (node / "committee" / "independent_seed_123").mkdir()
    item = ci.gpu_node_item(repo, root, "L250-s1")
    assert item.status == "incomplete" and "1/2 members" in item.detail
    (node / "committee" / "independent_seed_124").mkdir()
    (node / "committee" / "convergence.json").write_text(json.dumps(
        [{"models": {"seed_124": {"screen_passed": False}}, "screen_passed": False}]))
    (node / "run.log").write_text("log\n")
    item = ci.gpu_node_item(repo, root, "L250-s1")
    assert item.status == "ok" and "screen failed: seed_124" in item.detail


def test_smoke_and_restart_logs(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    logs = root / ci.GPU_DIR / ci.SLURM_LOGS
    logs.mkdir(parents=True)
    (logs / "slurm-shift-ladder-1.out").write_text("completed: shallow-nll snapshots\nfailed: none\n")
    smoke, restart = ci.smoke_items(repo, root)
    assert smoke.status == "ok" and restart.status == "missing"
    (logs / "slurm-shift-ladder-2.out").write_text(
        "group shallow-nll: finished on an earlier attempt, kept\n"
        "group snapshots: finished on an earlier attempt, kept\n"
        "completed: shallow-nll snapshots\nfailed: none\n")
    smoke, restart = ci.smoke_items(repo, root)
    assert smoke.status == "ok" and restart.status == "ok"
    assert restart.detail.endswith("slurm-shift-ladder-2.out")


def tar_with(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_ingest_routes_keeps_and_never_overwrites(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    arc = tar_with(tmp_path / "qe_stage3_results.tar.gz", {
        "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103/pw.in": MD_IN.encode(),
        "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103/pw.out": MD_DONE.encode(),
        "run_outputs/L250-s1/train/committee/arms_manifest.json": b"{}",
        "run_outputs/L250-s1/run.log": b"log\n",
        "logs/slurm-shift-ladder-7.out": b"x\n",
        "notes.txt": b"?\n",
    })
    assert ci.ingest(repo, root, arc) == 0
    assert (root / ci.QE_DIR / "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103/pw.out").read_text() == MD_DONE
    assert (root / ci.GPU_DIR / "L250-s1/committee/arms_manifest.json").exists()
    assert (root / ci.GPU_DIR / "L250-s1/run.log").exists()
    assert (root / ci.GPU_DIR / ci.SLURM_LOGS / "slurm-shift-ladder-7.out").exists()
    assert not (root / "notes.txt").exists()
    assert len(list((root / "inbox").glob("*qe_stage3_results.tar.gz"))) == 1
    assert (root / "INVENTORY.md").exists()
    # the same archive again: no second copy, nothing rewritten
    assert ci.ingest(repo, root, arc) == 0
    assert len(list((root / "inbox").glob("*qe_stage3_results.tar.gz"))) == 1
    # a different file at the same place is reported, not overwritten
    arc2 = tar_with(tmp_path / "again.tar.gz", {
        "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103/pw.out": b"other\n"})
    assert ci.ingest(repo, root, arc2) == 1
    assert (root / ci.QE_DIR / "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103/pw.out").read_text() == MD_DONE


def test_ingest_strips_one_wrapper_folder_and_refuses_unsafe(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    arc = tar_with(tmp_path / "wrapped.tar.gz", {
        "results/stage1_pilot/bulk_svr_s101/pw.out": MD_DONE.encode()})
    ci.ingest(repo, root, arc)
    assert (root / ci.QE_DIR / "stage1_pilot/bulk_svr_s101/pw.out").exists()
    bad = tar_with(tmp_path / "bad.tar.gz", {"../escape.txt": b"x"})
    assert ci.ingest(repo, root, bad) == 2
    assert not (tmp_path / "escape.txt").exists()


def test_link_dataset(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    received(root)
    dataset = tmp_path / "dataset"
    assert ci.link_dataset(repo, root, dataset) == 0
    out = dataset / "LIF64_KJPAW_PILOT_SVR_S101" / "LIF64_KJPAW_PILOT_SVR_S101.out"
    assert out.is_symlink() and out.read_text() == MD_DONE
    assert (dataset / "CUTOFF_CHECK_2026_11/bulk_LiF/outputs/f0_ec40_k3.out").exists()
    assert not (dataset / "LIF64_KJPAW_REP_S103").exists()  # not received yet
    assert ci.link_dataset(repo, root, dataset) == 0  # idempotent


@pytest.mark.parametrize("text,groups", [
    ('ARM_GROUPS="${ARM_GROUPS:-snapshots committee}"\n', "snapshots committee"),
    ("ARM_GROUPS=zero-shot\n", "zero-shot"),
])
def test_parse_env_default(tmp_path, text, groups):
    (tmp_path / "x.env").write_text(text)
    assert ci.parse_env(tmp_path / "x.env")["ARM_GROUPS"] == groups
