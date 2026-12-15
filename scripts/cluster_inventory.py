#!/usr/bin/env python3
"""Keep every output the cluster sends back in one folder, and list what is missing.

The folder (``<repository>/cluster_outputs`` by default, gitignored; override
with ``--root`` or the ``CLUSTER_OUTPUTS`` variable) holds:

    inbox/                         archives exactly as downloaded, date-prefixed,
                                   with their SHA-256 in inbox/SHA256SUMS; never edited
    qe-campaign-2026-11/           QE outputs in the cluster's stage/job layout
    shift-ladder-gpu/<run id>/     one GPU node's results (its run_outputs/<run id>/train)
    shift-ladder-gpu/slurm-logs/   slurm-shift-ladder-<job id>.out files
    INVENTORY.md                   written by ``check``

What is expected comes from the repository: every QE job folder under
``assets/quantum_expresso/campaign-2026-11``, every node in
``configs/shift_ladder/nodes``, and the cluster smoke and restart checks.

    python scripts/cluster_inventory.py check          # exit 1 while anything is missing
    python scripts/cluster_inventory.py ingest ~/Downloads/qe_stage3_results.tar.gz
    python scripts/cluster_inventory.py link-dataset   # dataset/ entries of the QE bring-back table
    python scripts/cluster_inventory.py sync-hf        # GPU node results from the results repository

Only the standard library is needed, except for ``sync-hf`` (huggingface_hub).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

QE_CAMPAIGN = Path("assets/quantum_expresso/campaign-2026-11")
QE_DIR = "qe-campaign-2026-11"
GPU_DIR = "shift-ladder-gpu"
SLURM_LOGS = "slurm-logs"
NODES = Path("configs/shift_ladder/nodes")
SMOKE_ENV = Path("configs/shift_ladder/smoke_cluster.env")
SMOKE_ID = "smoke-cluster"
SMOKE_LOG = re.compile(r"slurm-shift-ladder-.*\.out$")
TAIL_BYTES = 200_000

# QE runbook, "Bring back": cluster job folder -> dataset/ entry.
PILOT_NAMES = {
    "stage1_pilot/bulk_svr_s101": "LIF64_KJPAW_PILOT_SVR_S101",
    "stage1_pilot/bulk_andersen_s102": "LIF64_KJPAW_PILOT_AND_S102",
}
REPLICA_JOB = re.compile(r"stage3_replicas_bulk_LiF/bulk_LiF_\w+_s(\d+)$")


@dataclass
class Item:
    section: str
    name: str
    status: str  # ok | missing | incomplete | warning
    detail: str = ""
    fetch: str = ""  # what to download when not ok


# --------------------------------------------------------------------- helpers

def tail_text(path: Path, nbytes: int = TAIL_BYTES) -> str:
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - nbytes))
        return fh.read().decode("utf-8", "replace")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_env(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of a node env file; ``"${KEY:-default}"`` gives the default."""
    env = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s*([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if not m:
            continue
        value = m.group(2).strip().strip('"').strip("'")
        d = re.fullmatch(r"\$\{\w+:-(.*)\}", value)
        env[m.group(1)] = d.group(1) if d else value
    return env


def size_text(path: Path) -> str:
    n = path.stat().st_size
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


# ------------------------------------------------------------------ QE checks

def pw_outputs(job: Path) -> list[Path]:
    """pw.out, then pw.restart1.out, pw.restart2.out, ... (the runbook's restart chain)."""
    outs = [job / "pw.out"] if (job / "pw.out").exists() else []
    n = 1
    while (job / f"pw.restart{n}.out").exists():
        outs.append(job / f"pw.restart{n}.out")
        n += 1
    return outs


def check_pw(outs: list[Path], pw_in: str) -> tuple[str, str]:
    if not outs:
        return "missing", "no pw.out"
    last = outs[-1]
    text = tail_text(last)
    chain = " + ".join(p.name for p in outs)
    if "JOB DONE" not in text:
        return "incomplete", f"{last.name} has no 'JOB DONE': still running or killed"
    if re.search(r"calculation\s*=\s*'md'", pw_in):
        nstep = re.search(r"nstep\s*=\s*(\d+)", pw_in)
        it = re.findall(r"Entering Dynamics:\s+iteration\s*=\s*(\d+)", text)
        done = "maximum number of steps has been reached" in text or \
            "End of molecular dynamics calculation" in text
        steps = f"{it[-1] if it else '?'}/{nstep.group(1) if nstep else '?'} MD steps"
        if not done:
            why = "stopped at max_seconds" if "Maximum CPU time exceeded" in text else "MD stopped early"
            return "incomplete", f"{steps}, {why}: resubmit with restart_mode = 'restart'"
        return "ok", f"{steps} ({chain}, {size_text(last)})"
    return "ok", f"JOB DONE ({chain})"


def qe_items(repo: Path, root: Path) -> list[Item]:
    items = []
    campaign = repo / QE_CAMPAIGN
    for stage in sorted(p for p in campaign.glob("stage*") if p.is_dir()):
        for job in sorted(p for p in stage.iterdir() if (p / "job.sbatch").exists()):
            rel = job.relative_to(campaign).as_posix()
            got = root / QE_DIR / rel
            fetch = f"{QE_CAMPAIGN.as_posix()}/{rel}/ on the cluster (tar czf qe_{stage.name.split('_')[0]}_results.tar.gz {stage.name})"
            if (job / "inputs").is_dir():  # cutoff stage: one single point per input
                inputs = sorted((job / "inputs").glob("*.in"))
                bad = []
                for inp in inputs:
                    out = got / "outputs" / f"{inp.stem}.out"
                    if not out.exists() or "JOB DONE" not in tail_text(out):
                        bad.append(inp.stem)
                status = "ok" if not bad else ("missing" if len(bad) == len(inputs) else "incomplete")
                detail = f"{len(inputs) - len(bad)}/{len(inputs)} single points"
                if bad and len(bad) < len(inputs):
                    detail += "; missing or unfinished: " + ", ".join(bad)
                items.append(Item("QE", rel, status, detail, fetch if bad else ""))
                continue
            pw_in = (job / "pw.in").read_text() if (job / "pw.in").exists() else ""
            status, detail = check_pw(pw_outputs(got), pw_in)
            if status == "ok" and (got / "pw.in").exists() and (job / "pw.in").exists() \
                    and (got / "pw.in").read_bytes() != (job / "pw.in").read_bytes():
                status, detail = "warning", detail + "; pw.in differs from the repository's"
            if status == "ok" and (job / "reference.txt").exists():  # the preflight
                log = got / "preflight.log"
                if not log.exists():
                    status, detail = "incomplete", "no preflight.log"
                elif "PREFLIGHT PASS" not in log.read_text():
                    status, detail = "warning", "preflight.log does not say PREFLIGHT PASS"
                else:
                    detail += "; PREFLIGHT PASS"
            items.append(Item("QE", rel, status, detail, fetch if status in ("missing", "incomplete") else ""))
    return items


# ----------------------------------------------------------------- GPU checks

def node_ids(repo: Path) -> list[str]:
    def key(p: Path):
        m = re.match(r"L(\d+)-s(\d+)$", p.stem)
        return (int(m.group(2)), int(m.group(1))) if m else (99, 0)
    return [p.stem for p in sorted((repo / NODES).glob("*.env"), key=key)]


def screen_text(conv: Path) -> str:
    try:
        data = json.loads(conv.read_text())
    except (OSError, ValueError):
        return "convergence.json unreadable"
    entries = data if isinstance(data, list) else [data]
    failed = [m for e in entries for m, v in (e.get("models") or {}).items()
              if isinstance(v, dict) and v.get("screen_passed") is False]
    if failed:
        return "screen failed: " + ", ".join(failed)
    if all(e.get("screen_passed") for e in entries):
        return "screen passed"
    return "screen not decided"


def gpu_node_item(repo: Path, root: Path, run_id: str) -> Item:
    env = parse_env(repo / NODES / f"{run_id}.env")
    groups = env.get("ARM_GROUPS", "").split()
    seeds = [s for s in env.get("SEEDS", "").split(",") if s]
    node = root / GPU_DIR / run_id
    fetch = (f"run_outputs/{run_id}/ on the cluster (train/ and run.log), or ask for "
             f"`bash scripts/upload_results.sh {run_id}` and then run sync-hf")
    if not node.is_dir():
        return Item("GPU", run_id, "missing", f"{len(groups)} arm groups expected: {' '.join(groups)}", fetch)
    parts, bad = [], 0
    for group in groups:
        gid = group.replace(",", "+")
        g = node / gid
        if (g / "evaluation" / "metrics.json").exists():
            note = "done"
            if group == "committee" and seeds:
                n = len([p for p in g.glob("independent_seed_*") if p.is_dir()])
                if n != len(seeds):
                    note, bad = f"done with {n}/{len(seeds)} members", bad + 1
            if (g / "convergence.json").exists():
                note += f", {screen_text(g / 'convergence.json')}"
            parts.append(f"{gid}: {note}")
        elif (g / "arms_manifest.json").exists():
            parts.append(f"{gid}: trained, not evaluated")
            bad += 1
        elif g.is_dir():
            parts.append(f"{gid}: unfinished")
            bad += 1
        else:
            parts.append(f"{gid}: missing")
            bad += 1
    if not (node / "run.log").exists():
        parts.append("no run.log")
    status = "ok" if not bad else "incomplete"
    if status == "ok" and "no run.log" in parts:
        status = "warning"
    return Item("GPU", run_id, status, "; ".join(parts), fetch if bad else "")


def smoke_items(repo: Path, root: Path) -> list[Item]:
    if not (repo / SMOKE_ENV).exists():
        return []
    groups = parse_env(repo / SMOKE_ENV).get("ARM_GROUPS", "").split()
    logs = sorted((root / GPU_DIR / SLURM_LOGS).glob("*.out")) if (root / GPU_DIR / SLURM_LOGS).is_dir() else []
    if (root / GPU_DIR / SMOKE_ID / "run.log").exists():
        logs.append(root / GPU_DIR / SMOKE_ID / "run.log")
    first = restart = None
    for log in logs:
        text = log.read_text(errors="replace")
        if "failed: none" not in text:
            continue
        if f"completed: {' '.join(groups)}" in text and first is None and \
                text.count("finished on an earlier attempt, kept") < len(groups):
            first = log
        if text.count("finished on an earlier attempt, kept") >= len(groups):
            restart = log
    fetch = (f"the slurm-shift-ladder-<job id>.out of the {SMOKE_ID} jobs, into "
             f"{GPU_DIR}/{SLURM_LOGS}/")
    return [
        Item("GPU", f"{SMOKE_ID} (smoke check)", "ok" if first else "missing",
             f"log {first.name}" if first else f"a log ending 'completed: {' '.join(groups)}' and 'failed: none'",
             "" if first else fetch),
        Item("GPU", f"{SMOKE_ID} (restart check)", "ok" if restart else "missing",
             f"log {restart.name}" if restart else "a log with 'finished on an earlier attempt, kept' for every group",
             "" if restart else fetch),
    ]


def gpu_items(repo: Path, root: Path) -> list[Item]:
    return smoke_items(repo, root) + [gpu_node_item(repo, root, r) for r in node_ids(repo)]


# ------------------------------------------------------------------ inventory

def inbox_rows(root: Path) -> list[tuple[str, str, str]]:
    sums = read_sums(root)
    rows = []
    for p in sorted((root / "inbox").glob("*")) if (root / "inbox").is_dir() else []:
        if p.name == "SHA256SUMS" or not p.is_file():
            continue
        digest = next((h for h, n in sums.items() if n == p.name), "")
        rows.append((p.name, size_text(p), digest[:16]))
    return rows


def write_inventory(root: Path, items: list[Item]) -> Path:
    try:
        from zoneinfo import ZoneInfo
        now = dt.datetime.now(ZoneInfo("America/Lima")).strftime("%Y-%m-%d %H:%M Peru time")
    except Exception:  # pragma: no cover - zoneinfo data missing
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    counts = {s: sum(i.status == s for i in items) for s in ("ok", "warning", "incomplete", "missing")}
    lines = [
        "# Cluster outputs: inventory",
        "",
        f"Written {now} by `scripts/cluster_inventory.py check`; do not edit by hand.",
        "",
        f"{counts['ok']} complete, {counts['warning']} with a warning, "
        f"{counts['incomplete']} incomplete, {counts['missing']} missing (of {len(items)}).",
        "",
    ]
    for section, title in (("QE", "QE campaign 2026-11 (`qe-campaign-2026-11/`)"),
                           ("GPU", "GPU shift-ladder campaign, tag cluster-run-2 (`shift-ladder-gpu/`)")):
        lines += [f"## {title}", "", "| Item | Status | Detail |", "|---|---|---|"]
        for i in items:
            if i.section == section:
                lines.append(f"| `{i.name}` | {i.status} | {i.detail.replace('|', '/')} |")
        lines.append("")
    todo = [i for i in items if i.fetch]
    lines += ["## To download", ""]
    lines += [f"- `{i.name}`: {i.fetch}" for i in todo] or ["Nothing: every expected output is here."]
    lines += ["", "Put each archive in `inbox/` with `python scripts/cluster_inventory.py ingest <archive>`.", ""]
    rows = inbox_rows(root)
    lines += ["## Archives received (`inbox/`)", "", "| File | Size | SHA-256 (first 16) |", "|---|---|---|"]
    lines += [f"| `{n}` | {s} | `{h}` |" for n, s, h in rows] or ["| none | | |"]
    lines.append("")
    path = root / "INVENTORY.md"
    path.write_text("\n".join(lines))
    return path


def check(repo: Path, root: Path, quiet: bool = False) -> int:
    root.mkdir(parents=True, exist_ok=True)
    items = qe_items(repo, root) + gpu_items(repo, root)
    path = write_inventory(root, items)
    if not quiet:
        width = max(len(i.name) for i in items)
        for i in items:
            print(f"{i.status:10s} {i.name:{width}s}  {i.detail}")
        print(f"inventory: {path}")
    return 0 if all(i.status in ("ok", "warning") for i in items) else 1


# --------------------------------------------------------------------- ingest

def read_sums(root: Path) -> dict[str, str]:
    f = root / "inbox" / "SHA256SUMS"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[h] = name.strip()
    return out


def route(parts: list[str], ids: set[str]) -> Path | None:
    """Where an archive member goes, relative to the root, or None if unknown."""
    if not parts:
        return None
    if SMOKE_LOG.search(parts[-1]):
        return Path(GPU_DIR, SLURM_LOGS, parts[-1])
    if parts[0].startswith("stage"):
        return Path(QE_DIR, *parts)
    if parts[0] in (QE_DIR, GPU_DIR):
        return Path(*parts)
    if parts[0] == "run_outputs" and len(parts) >= 3:
        if parts[2] == "train" and len(parts) >= 4:
            return Path(GPU_DIR, parts[1], *parts[3:])
        if parts[2] == "run.log" and len(parts) == 3:
            return Path(GPU_DIR, parts[1], "run.log")
        return None
    if parts[0] in ids:
        return Path(GPU_DIR, *parts)
    return None


def ingest(repo: Path, root: Path, archive: Path) -> int:
    archive = archive.expanduser().resolve()
    inbox = root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    digest = sha256(archive)
    sums = read_sums(root)
    if digest in sums:
        kept = inbox / sums[digest]
        print(f"already received as inbox/{kept.name}; unpacking again skips identical files")
    else:
        kept = inbox / f"{dt.date.today().isoformat()}_{archive.name}"
        if kept.exists():
            kept = inbox / f"{dt.datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{archive.name}"
        shutil.copy2(archive, kept)
        with open(inbox / "SHA256SUMS", "a") as fh:
            fh.write(f"{digest}  {kept.name}\n")
        print(f"kept as inbox/{kept.name} (sha256 {digest[:16]}…)")
    ids = set(node_ids(repo)) | {SMOKE_ID}
    with tarfile.open(kept) as tf:
        members = tf.getmembers()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                print(f"refused: unsafe member {m.name!r}; nothing unpacked", file=sys.stderr)
                return 2
        files = [m for m in members if m.isfile()]
        split = [[x for x in Path(m.name).parts if x != "."] for m in files]
        tops = {s[0] for s in split if s}
        if len(tops) == 1 and route([*tops][0:1] + ["x"], ids) is None and all(len(s) > 1 for s in split):
            split = [s[1:] for s in split]  # one wrapper folder around everything
        written = same = 0
        conflicts, unknown = [], []
        for m, parts in zip(files, split):
            rel = route(parts, ids)
            if rel is None:
                unknown.append(m.name)
                continue
            dest = root / rel
            data = tf.extractfile(m).read()
            if dest.exists():
                if dest.read_bytes() == data:
                    same += 1
                else:
                    conflicts.append(rel.as_posix())
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            os.utime(dest, (m.mtime, m.mtime))
            written += 1
    print(f"unpacked {written} new files, {same} already identical")
    for c in conflicts:
        print(f"not overwritten (a different file is already there): {c}", file=sys.stderr)
    for u in unknown:
        print(f"left in the archive (no known place): {u}", file=sys.stderr)
    check(repo, root)
    return 1 if conflicts else 0


# --------------------------------------------------------------- link-dataset

def dataset_links(repo: Path, root: Path) -> list[tuple[Path, Path]]:
    """(link in dataset/, target in the QE folder) pairs of the runbook's bring-back table."""
    qe = root / QE_DIR
    campaign = repo / QE_CAMPAIGN
    pairs: list[tuple[Path, Path]] = []
    for job in sorted(campaign.glob("stage0_preflight/*/job.sbatch")):
        src = qe / job.parent.relative_to(campaign)
        pairs += [(Path("CUTOFF_CHECK_2026_11/preflight") / f, src / f) for f in ("preflight.log", "pw.out", "pw.in")]
    for env in sorted(campaign.glob("stage2_cutoff/*/job.sbatch")):
        name = env.parent.name
        pairs.append((Path("CUTOFF_CHECK_2026_11") / name / "outputs", qe / "stage2_cutoff" / name / "outputs"))
    jobs = dict(PILOT_NAMES)
    for job in sorted(campaign.glob("stage3_replicas_bulk_LiF/*/job.sbatch")):
        rel = job.parent.relative_to(campaign).as_posix()
        m = REPLICA_JOB.match(rel)
        if m:
            jobs[rel] = f"LIF64_KJPAW_REP_S{m.group(1)}"
    for rel, name in jobs.items():
        src = qe / rel
        pairs.append((Path(name) / f"{name}.in", src / "pw.in"))
        for i, out in enumerate(pw_outputs(src) or [src / "pw.out"]):
            suffix = ".out" if i == 0 else f".restart{i}.out"
            pairs.append((Path(name) / f"{name}{suffix}", out))
    return pairs


def link_dataset(repo: Path, root: Path, dataset: Path) -> int:
    made = kept = 0
    problems = []
    for link, target in dataset_links(repo, root):
        path = dataset / link
        if not target.exists():
            continue  # not received yet; `check` lists it
        if path.is_symlink():
            if Path(os.readlink(path)) == target:
                kept += 1
                continue
            problems.append(f"{link}: a link to {os.readlink(path)} is already there")
            continue
        if path.exists():
            problems.append(f"{link}: a real file or folder is already there")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=target.is_dir())
        made += 1
    print(f"dataset links: {made} made, {kept} already there")
    for p in problems:
        print(f"left alone: {p}", file=sys.stderr)
    return 1 if problems else 0


# -------------------------------------------------------------------- sync-hf

def sync_hf(repo: Path, root: Path, run_ids: list[str]) -> int:
    from huggingface_hub import HfApi, snapshot_download

    results_repo = parse_env(repo / NODES / f"{node_ids(repo)[0]}.env")["RESULTS_REPO"]
    there = {f.split("/")[0] for f in HfApi().list_repo_files(results_repo)}
    ids = run_ids or node_ids(repo)
    for run_id in ids:
        if run_id not in there:
            print(f"{run_id}: not in {results_repo} yet")
            continue
        snapshot_download(results_repo, allow_patterns=[f"{run_id}/*"], local_dir=root / GPU_DIR)
        print(f"{run_id}: synced")
    return check(repo, root)


# ----------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=here, help="repository root (default: this script's)")
    ap.add_argument("--root", type=Path, default=None,
                    help="cluster outputs folder (default: $CLUSTER_OUTPUTS or <repo>/cluster_outputs)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="compare expected with present; write INVENTORY.md")
    p = sub.add_parser("ingest", help="keep a downloaded archive in inbox/ and unpack it")
    p.add_argument("archive", type=Path)
    p = sub.add_parser("link-dataset", help="link received QE outputs into dataset/ (bring-back table)")
    p.add_argument("--dataset", type=Path, default=None, help="default: <repo>/dataset")
    p = sub.add_parser("sync-hf", help="mirror GPU node results from the results repository")
    p.add_argument("run_ids", nargs="*")
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    root = (args.root or Path(os.environ.get("CLUSTER_OUTPUTS") or repo / "cluster_outputs")).expanduser().resolve()
    if args.cmd == "check":
        return check(repo, root)
    if args.cmd == "ingest":
        return ingest(repo, root, args.archive)
    if args.cmd == "link-dataset":
        return link_dataset(repo, root, (args.dataset or repo / "dataset").expanduser().resolve())
    return sync_hf(repo, root, args.run_ids)


if __name__ == "__main__":
    sys.exit(main())
