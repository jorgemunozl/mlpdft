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

@pytest.fixture(autouse=True)
def no_real_legacy(monkeypatch):
    """Tests never look at the real legacy folders."""
    monkeypatch.setattr(ci, "LEGACY", [])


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
    assert ci.node_ids(repo) == ["L250-s1-wd0"]
    (root / ci.GPU_DIR / "L250-s1").mkdir(parents=True)  # a folder of the replaced version does not count
    assert ci.gpu_node_item(repo, root, "L250-s1-wd0").status == "missing"
    node = root / ci.GPU_DIR / "L250-s1-wd0"
    for gid in ("zero-shot", "frozen-probe+llpr", "committee"):
        (node / gid / "evaluation").mkdir(parents=True)
        (node / gid / "evaluation" / "metrics.json").write_text("{}")
    (node / "committee" / "independent_seed_123").mkdir()
    item = ci.gpu_node_item(repo, root, "L250-s1-wd0")
    assert item.status == "incomplete" and "1/2 members" in item.detail
    (node / "committee" / "independent_seed_124").mkdir()
    (node / "committee" / "convergence.json").write_text(json.dumps(
        [{"models": {"seed_124": {"screen_passed": False}}, "screen_passed": False}]))
    (node / "run.log").write_text("log\n")
    item = ci.gpu_node_item(repo, root, "L250-s1-wd0")
    assert item.status == "ok" and "screen failed: seed_124" in item.detail


def test_node_run_on_runpod_is_read_from_the_mirror(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    run = "r-l250"
    ci.RUNPOD_NODES["L250-s1-wd0"] = run
    try:
        item = ci.gpu_node_item(repo, root, "L250-s1-wd0")
        assert item.status == "missing" and item.fetch == f"run: sync-hf {run}"
        node = root / ci.RUNPOD_DIR / run
        for gid in ("zero-shot", "frozen-probe+llpr", "committee"):
            (node / gid / "evaluation").mkdir(parents=True)
            (node / gid / "evaluation" / "metrics.json").write_text("{}")
        for seed in (123, 124):
            (node / "committee" / f"independent_seed_{seed}").mkdir()
        (node / "run.log").write_text("log\n")
        item = ci.gpu_node_item(repo, root, "L250-s1-wd0")
        assert item.status == "ok" and item.detail.startswith("RunPod run r-l250")
    finally:
        del ci.RUNPOD_NODES["L250-s1-wd0"]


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


def test_stage5_replicas_get_their_own_dataset_names(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    job = "stage5_replicas_bulk_LiF_142K/bulk_LiF_svr_s108"
    folder = repo / ci.QE_CAMPAIGN / job
    folder.mkdir(parents=True)
    (folder / "job.sbatch").write_text("#!/bin/bash\n")
    (folder / "pw.in").write_text(MD_IN)
    names = [str(name) for name, _ in ci.dataset_links(repo, root)]
    assert "LIF64_KJPAW_REP142_S108/LIF64_KJPAW_REP142_S108.out" in names
    assert "qe_stage5_results.tar.gz" in by_name(ci.qe_items(repo, root))[job].fetch


@pytest.mark.parametrize("text,groups", [
    ('ARM_GROUPS="${ARM_GROUPS:-snapshots committee}"\n', "snapshots committee"),
    ("ARM_GROUPS=zero-shot\n", "zero-shot"),
])
def test_parse_env_default(tmp_path, text, groups):
    (tmp_path / "x.env").write_text(text)
    assert ci.parse_env(tmp_path / "x.env")["ARM_GROUPS"] == groups


def test_adopt_legacy_moves_links_and_checksums(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    root = checkout / "cluster_outputs"
    rel_src = checkout / "outputs" / "old_run"
    abs_src = tmp_path / "elsewhere" / "exp"
    for src in (rel_src, abs_src):
        (src / "sub").mkdir(parents=True)
        (src / "a.txt").write_text("a\n")
        (src / "sub" / "b.csv").write_text("1,2\n")
    monkeypatch.setattr(ci, "LEGACY", [("exp-x", "outputs/old_run", "relative"),
                                       ("exp-y", str(abs_src), "absolute")])
    root.mkdir(parents=True)
    assert ci.adopt_legacy(root) == 0
    for name, src in (("exp-x", rel_src), ("exp-y", abs_src)):
        dest = root / ci.LEGACY_DIR / name
        assert src.is_symlink() and src.resolve() == dest.resolve()
        assert (src / "sub" / "b.csv").read_text() == "1,2\n"  # old path still works
        assert len((root / ci.LEGACY_DIR / f"{name}.sha256").read_text().splitlines()) == 2
    items = by_name(ci.legacy_items(root, verify=True))
    assert items["exp-x"].status == "ok" and "checksums verified" in items["exp-x"].detail
    assert "links here" in items["exp-x"].detail
    assert (root / ci.LEGACY_DIR / "README.md").exists()
    assert ci.adopt_legacy(root) == 0  # idempotent
    dest = root / ci.LEGACY_DIR / "exp-x"
    (dest / "sub" / "b.csv").write_text("changed\n")
    assert by_name(ci.legacy_items(root))["exp-x"].status == "ok"  # sizes only without --verify
    assert by_name(ci.legacy_items(root, verify=True))["exp-x"].status == "incomplete"
    (dest / "a.txt").unlink()
    assert "gone" in by_name(ci.legacy_items(root))["exp-x"].detail


def test_adopt_legacy_refuses_to_clobber(tmp_path, monkeypatch):
    root = tmp_path / "cluster_outputs"
    (root / ci.LEGACY_DIR / "exp-x").mkdir(parents=True)
    (tmp_path / "old").mkdir()
    monkeypatch.setattr(ci, "LEGACY", [("exp-x", "old", "clash")])
    assert ci.adopt_legacy(root) == 1
    assert (tmp_path / "old").is_dir() and not (tmp_path / "old").is_symlink()


def test_index_dataset_skips_links_and_flags_changes(tmp_path):
    root, dataset = tmp_path / "cluster_outputs", tmp_path / "dataset"
    root.mkdir()
    (dataset / "RUN_A").mkdir(parents=True)
    (dataset / "RUN_A" / "RUN_A.out").write_text("traj\n")
    (dataset / "RUN_A" / "link.out").symlink_to(dataset / "RUN_A" / "RUN_A.out")
    assert ci.dataset_item(root, dataset).status == "incomplete"  # no list yet
    ci.index_dataset(root, dataset)
    assert (root / ci.DATASET_SUMS).read_text().count("\n") == 1
    assert ci.dataset_item(root, dataset, verify=True).status == "ok"
    (dataset / "RUN_B.out").write_text("new\n")
    item = ci.dataset_item(root, dataset)
    assert item.status == "warning" and "index-dataset" in item.detail


def test_runpod_mirror_items(tmp_path):
    root = tmp_path / "cluster_outputs"
    assert ci.runpod_items(root)[0].status == "missing"
    mirror = root / ci.RUNPOD_DIR
    (mirror / "run-a" / "committee").mkdir(parents=True)
    (mirror / "run-a" / "committee" / "metrics.json").write_text("{}")
    (mirror / ci.HF_FILES).write_text(json.dumps({"runs": {
        "run-a": {"committee/metrics.json": 2},
        "run-b": {"run.log": 10}}}))
    items = by_name(ci.runpod_items(root))
    assert items["run-a"].status == "ok"
    assert items["run-b"].status == "missing" and "sync-hf --all" in items["run-b"].fetch


QE_HEAD = "     Program PWSCF v.7.4 starts on  1Dec2026 at 23:50:17 \n"
QE_TAIL = "   This run was terminated on:  20:30: 9   2Dec2026            \n   JOB DONE.\n"


def test_qe_span_reads_pw_x_start_and_end(tmp_path):
    out = tmp_path / "pw.out"
    out.write_text(QE_HEAD + "x\n" * 10 + QE_TAIL)
    start, end = ci.qe_span([out])
    assert start == ci.dt.datetime(2026, 12, 1, 23, 50, 17)
    assert end == ci.dt.datetime(2026, 12, 2, 20, 30, 9)
    assert ci.span_text((start, end), ci.PERU_TZ) == "2026-12-01 23:50 → 2026-12-02 20:30"
    # the cluster's Central clock is one hour behind Peru in December
    assert ci.span_text((start, end), ci.CLUSTER_TZ) == "2026-12-02 00:50 → 21:30"
    same_day = (ci.dt.datetime(2026, 12, 1, 8, 38), ci.dt.datetime(2026, 12, 1, 8, 39))
    assert ci.span_text(same_day, ci.PERU_TZ) == "2026-12-01 08:38 → 08:39"
    assert ci.span_text(same_day, ci.RUNPOD_TZ) == "2026-12-01 03:38 → 03:39"


def test_log_span_takes_first_and_last_stamp(tmp_path):
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text("2026-10-16 04:41:42.178 INFO: start\nno stamp\n2026-10-16 09:00:00.000 INFO: x\n")
    b.write_text("[2026-10-17 01:02] done\n")
    assert ci.log_span([a, b]) == (ci.dt.datetime(2026, 10, 16, 4, 41), ci.dt.datetime(2026, 10, 17, 1, 2))
    assert ci.log_span([tmp_path / "none.log"]) == (None, None)


def test_ingest_dates_every_download_and_each_file(tmp_path):
    repo, root = make_repo(tmp_path), tmp_path / "out"
    pw_out = (QE_HEAD + MD_DONE + QE_TAIL).encode()
    arc = tar_with(tmp_path / "qe_stage3_results.tar.gz", {
        "stage3_replicas_bulk_LiF/bulk_LiF_svr_s103/pw.out": pw_out})
    stamp = ci.dt.datetime(2026, 12, 20, 14, 15, tzinfo=ci.dt.timezone.utc).timestamp()  # 09:15 in Peru
    os_utime = __import__("os").utime
    os_utime(arc, (stamp, stamp))
    ci.ingest(repo, root, arc)
    kept = root / "inbox" / "2026-12-20_qe_stage3_results.tar.gz"
    assert kept.exists()  # named by the download date
    copy = tmp_path / "again.tar.gz"
    copy.write_bytes(arc.read_bytes())
    ci.ingest(repo, root, copy)  # a second download of the same archive
    ci.ingest(repo, root, kept)  # re-reading our own copy logs nothing
    rows = ci.ledger_rows(root)
    assert [r[2] for r in rows] == ["received", "duplicate"]
    assert rows[0][0] == "2026-12-20 09:15" and rows[1][5] == "again.tar.gz"
    item = by_name(ci.qe_items(repo, root))["stage3_replicas_bulk_LiF/bulk_LiF_svr_s103"]
    assert item.received == "2026-12-20"
    assert item.ran == "2026-12-02 00:50 → 21:30"  # pw.x's Central-time stamps, in Peru time
    inventory = (root / "INVENTORY.md").read_text()
    assert "| Item | Status | Ran | Received | Detail |" in inventory and "duplicate" in inventory


def test_legacy_moved_date_and_upload_dates(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    root = checkout / "cluster_outputs"
    src = checkout / "old"
    (src / "logs").mkdir(parents=True)
    (src / "logs" / "run.log").write_text("2026-10-16 04:41:42 INFO: a\n2026-10-16 07:00:00 INFO: b\n")
    monkeypatch.setattr(ci, "LEGACY", [("exp-x", "old", "an old run")])
    root.mkdir(parents=True)
    ci.adopt_legacy(root)
    item = by_name(ci.legacy_items(root))["exp-x"]
    assert item.ran == "2026-10-16 04:41 → 07:00"
    assert item.received.startswith("moved here ")
    assert "file dates" in item.detail
    mirror = root / ci.RUNPOD_DIR
    mirror.mkdir()
    (mirror / ci.HF_FILES).write_text(json.dumps({
        "runs": {"r": {}}, "uploaded": {"r": ["2026-12-02T23:58:00+00:00", "2026-12-03T01:00:00+00:00"]},
        "synced_runs": {"r": "2026-12-15T11:00:00"}}))
    # 2026-12-03 01:00 UTC is still 2026-12-02 in Peru
    assert ci.hf_received(root, ci.RUNPOD_DIR, "r") == "uploaded 2026-12-02; copied here 2026-12-15"
