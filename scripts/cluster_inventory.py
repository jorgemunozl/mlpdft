#!/usr/bin/env python3
"""Keep every output the cluster sends back in one folder, and list what is missing.

The folder (``<repository>/cluster_outputs`` by default, gitignored; override
with ``--root`` or the ``CLUSTER_OUTPUTS`` variable) holds:

    inbox/                         archives exactly as downloaded, date-prefixed,
                                   with their SHA-256 in inbox/SHA256SUMS; never edited
    qe-campaign-2026-11/           QE outputs in the cluster's stage/job layout
    shift-ladder-gpu/<run id>/     one GPU node's results (its run_outputs/<run id>/train)
    shift-ladder-gpu/slurm-logs/   slurm-shift-ladder-<job id>.out files
    runpod-gpu/<run id>/           GPU runs made elsewhere (RunPod), mirrored from the
                                   results repository; HF_FILES.json lists what it holds
    legacy/<name>/                 outputs of the experiments before design C, moved
                                   here with a link left at the old path, and
                                   legacy/<name>.sha256 listing every file
    dataset.sha256                 every file of dataset/ (indexed in place, not moved)
    inbox/LEDGER.tsv               every download, dated, new or duplicate
    inbox/RECEIVED.json            which archive brought each unpacked file
    legacy/ADOPTED.json            when each legacy folder was moved in
    INVENTORY.md                   written by ``check``, with when each output ran
                                   (from pw.x's own start/end lines or the log
                                   timestamps) and when it reached this machine

What is expected comes from the repository: every QE job folder under
``assets/quantum_expresso/campaign-2026-11``, every node in
``configs/shift_ladder/nodes``, the cluster smoke and restart checks, the
``LEGACY`` table below, and the two checksum lists.

    python scripts/cluster_inventory.py check [--verify] # exit 1 while anything is missing
    python scripts/cluster_inventory.py ingest ~/Downloads/qe_stage3_results.tar.gz
    python scripts/cluster_inventory.py link-dataset     # dataset/ entries of the QE bring-back table
    python scripts/cluster_inventory.py sync-hf [--all]  # GPU runs from the results repository
    python scripts/cluster_inventory.py adopt-legacy     # move the LEGACY folders in, link them back
    python scripts/cluster_inventory.py index-dataset    # (re)write dataset.sha256

``check`` confirms that every listed file exists; ``--verify`` also re-hashes
them. Only the standard library is needed, except for ``sync-hf``
(huggingface_hub).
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
# Run ids of scripts/cluster_run.sh: the node (or the smoke check) and the recipe.
# The jobs without the suffix trained with the weight penalty and are replaced
# (ADR-0009, 2027-01-01).
RUN_SUFFIX = "-wd0"
SMOKE_ID = "smoke-cluster" + RUN_SUFFIX
SMOKE_LOG = re.compile(r"slurm-shift-ladder-.*\.out$")
TAIL_BYTES = 200_000

# QE runbook, "Bring back": cluster job folder -> dataset/ entry.
PILOT_NAMES = {
    "stage1_pilot/bulk_svr_s101": "LIF64_KJPAW_PILOT_SVR_S101",
    "stage1_pilot/bulk_andersen_s102": "LIF64_KJPAW_PILOT_AND_S102",
}
REPLICA_JOB = re.compile(r"stage3_replicas_bulk_LiF/bulk_LiF_\w+_s(\d+)$")
# Stage 5: 142 K replicas (ADR-0008 note 2026-12-17) -> LIF64_KJPAW_REP142_S<seed>
REPLICA142_JOB = re.compile(r"stage5_replicas_bulk_LiF_142K/bulk_LiF_\w+_s(\d+)$")

RUNPOD_DIR = "runpod-gpu"
# Ladder nodes that ran on a rented GPU instead of the cluster: node's run id ->
# run id in the results repository, mirrored into runpod-gpu/. None now: L1000-s1
# ran there (a1184679) with the weight penalty and goes to the cluster again.
RUNPOD_NODES: dict[str, str] = {}
HF_FILES = "HF_FILES.json"
LEGACY_DIR = "legacy"
DATASET_SUMS = "dataset.sha256"
# Outputs made before design C. (folder in legacy/, where it was, what it is).
# A relative path is relative to the folder that holds cluster_outputs/.
# The run ids and cluster folders come from each run's experiment_manifest.json.
LEGACY = [
    ("exp-01_lif_uq_001_runuq", "~/OpenResearch/uq-mlip-lithium-ion/uq_experiment_number_two",
     "exp-01 committee, snapshots and MHC bootstrap, run lif_uq_001 (100 epochs), cluster folder Luis/runuq"),
    ("exp-02_lif_uq_001_runuq_v2", "outputs/outputs_v3",
     "exp-02 snapshots with committee and MHC bootstrap, run lif_uq_001 (150 epochs), cluster folder Luis/runuq_v2"),
    ("exp-03_lif_uq_mhc_001_runuq_v3", "outputs/outputs_v4",
     "exp-03 MHC and frozen probe, run lif_uq_mhc_001 (150 epochs), cluster folder Luis/runuq_v3"),
    ("qe-job-folders_lack", "lack",
     "older QE job folders (inputs, conversion scripts, SLURM logs), 2025-06 to 2026-07"),
]


@dataclass
class Item:
    section: str
    name: str
    status: str  # ok | missing | incomplete | warning
    detail: str = ""
    fetch: str = ""  # what to download when not ok
    ran: str = ""  # start -> end, from the outputs themselves
    received: str = ""  # when it reached this machine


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


# ---------------------------------------------------------------------- dates

MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
QE_START = re.compile(r"starts on\s+(\d{1,2})([A-Z][a-z]{2})(\d{4}) at\s+(\d{1,2}):\s*(\d{1,2}):\s*(\d{1,2})")
QE_END = re.compile(r"terminated on:\s+(\d{1,2}):\s*(\d{1,2}):\s*(\d{1,2})\s+(\d{1,2})([A-Z][a-z]{2})(\d{4})")
LOG_STAMP = re.compile(r"(?m)^\[?(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})")
LEDGER = "LEDGER.tsv"
LEDGER_HEAD = ["downloaded", "ingested", "event", "inbox file", "sha256 (first 16)", "original file"]
RECEIVED = "RECEIVED.json"
ADOPTED = "ADOPTED.json"
Span = tuple  # (start or None, end or None)
# Clocks the outputs were stamped with; everything is shown in Peru time.
PERU_TZ = "America/Lima"
CLUSTER_TZ = "America/Chicago"  # TAMU FASTER, College Station (pw.x and job logs)
RUNPOD_TZ = "UTC"  # RunPod containers


def peru(t: dt.datetime | None, zone: str) -> dt.datetime | None:
    if t is None:
        return None
    from zoneinfo import ZoneInfo
    if t.tzinfo is None:
        t = t.replace(tzinfo=ZoneInfo(zone))
    return t.astimezone(ZoneInfo(PERU_TZ)).replace(tzinfo=None)


def head_text(path: Path, nbytes: int = 20_000) -> str:
    with open(path, "rb") as fh:
        return fh.read(nbytes).decode("utf-8", "replace")


def _qe_time(day, mon, year, h, m, sec):
    if mon not in MONTHS:
        return None
    return dt.datetime(int(year), MONTHS[mon], int(day), int(h), int(m), int(sec))


def qe_span(outs: list[Path]) -> Span:
    """Start and end as pw.x prints them (the cluster's local clock)."""
    if not outs:
        return None, None
    m = QE_START.search(head_text(outs[0]))
    start = _qe_time(*m.groups()) if m else None
    m = QE_END.search(tail_text(outs[-1], 5_000))
    end = _qe_time(*(m.groups()[3:] + m.groups()[:3])) if m else None
    return start, end


def log_span(paths: list[Path]) -> Span:
    """First and last timestamp at the start of a log line."""
    first = last = None
    for p in paths:
        if not p.is_file():
            continue
        head = LOG_STAMP.findall(head_text(p, 2_000_000))
        tail = LOG_STAMP.findall(tail_text(p, 50_000))
        if head:
            t = dt.datetime(*map(int, head[0]))
            first = t if first is None else min(first, t)
        if tail:
            t = dt.datetime(*map(int, tail[-1]))
            last = t if last is None else max(last, t)
    return first, last


def merge_spans(spans: list[Span]) -> Span:
    starts = [a for a, _ in spans if a]
    ends = [b for _, b in spans if b]
    return (min(starts) if starts else None), (max(ends) if ends else None)


def span_text(span: Span, zone: str) -> str:
    """The span in Peru time; `zone` is the clock the stamps were written in."""
    start, end = peru(span[0], zone), peru(span[1], zone)
    if start and end:
        same = start.date() == end.date()
        return f"{start:%Y-%m-%d %H:%M} → {end:%H:%M}" if same else f"{start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M}"
    if start:
        return f"{start:%Y-%m-%d %H:%M} → (no end line)"
    if end:
        return f"? → {end:%Y-%m-%d %H:%M}"
    return ""


def mtime_span(folder: Path) -> Span:
    times = [(folder / rel).stat().st_mtime for rel in walk_files(folder)]
    if not times:
        return None, None
    return (peru(dt.datetime.fromtimestamp(min(times), dt.timezone.utc), PERU_TZ),
            peru(dt.datetime.fromtimestamp(max(times), dt.timezone.utc), PERU_TZ))


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def ledger_rows(root: Path) -> list[list[str]]:
    f = root / "inbox" / LEDGER
    if not f.exists():
        return []
    return [line.split("\t") for line in f.read_text().splitlines()[1:] if line.strip()]


def append_ledger(root: Path, row: list[str]) -> None:
    f = root / "inbox" / LEDGER
    if not f.exists():
        f.write_text("\t".join(LEDGER_HEAD) + "\n")
    with open(f, "a") as fh:
        fh.write("\t".join(row) + "\n")


def received_text(root: Path, rels: list[str]) -> str:
    """Download date of the archive(s) that brought these files (first download)."""
    got = read_json(root / "inbox" / RECEIVED, {})
    first = {}
    for row in ledger_rows(root):
        if row[2] == "received":
            first.setdefault(row[3], row[0][:10])
    names = sorted({got[r] for r in rels if r in got})
    return ", ".join(first.get(n, "?") for n in names)


def hf_received(root: Path, folder: str, run: str) -> str:
    data = read_json(root / folder / HF_FILES, {})
    up = (data.get("uploaded") or {}).get(run)
    synced = (data.get("synced_runs") or {}).get(run) or data.get("synced")
    parts = []
    if up:
        a, b = (f"{peru(dt.datetime.fromisoformat(x), PERU_TZ):%Y-%m-%d}" for x in (up[0], up[-1]))
        parts.append(f"uploaded {a}" if a == b else f"uploaded {a} → {b}")
    if synced:
        parts.append(f"copied here {synced[:10]}")
    return "; ".join(parts)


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
                outs = sorted((got / "outputs").glob("*.out")) if (got / "outputs").is_dir() else []
                items.append(Item("QE", rel, status, detail, fetch if bad else "",
                                  ran=span_text(merge_spans([qe_span([o]) for o in outs]), CLUSTER_TZ),
                                  received=received_text(root, [o.relative_to(root).as_posix() for o in outs])))
                continue
            pw_in = (job / "pw.in").read_text() if (job / "pw.in").exists() else ""
            outs = pw_outputs(got)
            status, detail = check_pw(outs, pw_in)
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
            items.append(Item("QE", rel, status, detail, fetch if status in ("missing", "incomplete") else "",
                              ran=span_text(qe_span(outs), CLUSTER_TZ),
                              received=received_text(root, [o.relative_to(root).as_posix() for o in outs])))
    return items


# ----------------------------------------------------------------- GPU checks

def node_ids(repo: Path) -> list[str]:
    """Run ids of the nodes: <node file>-wd0."""
    def key(p: Path):
        m = re.match(r"L(\d+)-s(\d+)$", p.stem)
        return (int(m.group(2)), int(m.group(1))) if m else (99, 0)
    return [p.stem + RUN_SUFFIX for p in sorted((repo / NODES).glob("*.env"), key=key)]


def node_env(repo: Path, run_id: str) -> dict[str, str]:
    return parse_env(repo / NODES / f"{run_id.removesuffix(RUN_SUFFIX)}.env")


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
    env = node_env(repo, run_id)
    groups = env.get("ARM_GROUPS", "").split()
    seeds = [s for s in env.get("SEEDS", "").split(",") if s]
    rented = RUNPOD_NODES.get(run_id)
    folder, zone = (RUNPOD_DIR, RUNPOD_TZ) if rented else (GPU_DIR, CLUSTER_TZ)
    node = root / folder / (rented or run_id)
    fetch = (f"run: sync-hf {rented}" if rented else
             f"run_outputs/{run_id}/ on the cluster (train/ and run.log), or ask for "
             f"`bash scripts/upload_results.sh {run_id}` and then run sync-hf")
    where = [f"RunPod run {rented[:8]}"] if rented else []
    if not node.is_dir():
        return Item("GPU", run_id, "missing",
                    "; ".join(where + [f"{len(groups)} arm groups expected: {' '.join(groups)}"]), fetch)
    parts, bad = list(where), 0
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
    received = received_text(root, [(node / "run.log").relative_to(root).as_posix()]) \
        or hf_received(root, folder, rented or run_id)
    return Item("GPU", run_id, status, "; ".join(parts), fetch if bad else "",
                ran=span_text(log_span([node / "run.log"]), zone), received=received)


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
    def dates(log):
        if log is None:
            return {}
        return {"ran": span_text(log_span([log]), CLUSTER_TZ),
                "received": received_text(root, [log.relative_to(root).as_posix()])}
    return [
        Item("GPU", f"{SMOKE_ID} (smoke check)", "ok" if first else "missing",
             f"log {first.name}" if first else f"a log ending 'completed: {' '.join(groups)}' and 'failed: none'",
             "" if first else fetch, **dates(first)),
        Item("GPU", f"{SMOKE_ID} (restart check)", "ok" if restart else "missing",
             f"log {restart.name}" if restart else "a log with 'finished on an earlier attempt, kept' for every group",
             "" if restart else fetch, **dates(restart)),
    ]


def gpu_items(repo: Path, root: Path) -> list[Item]:
    return smoke_items(repo, root) + [gpu_node_item(repo, root, r) for r in node_ids(repo)]


# ------------------------------------------------------------ checksum lists

def walk_files(folder: Path) -> set[str]:
    """Regular files under folder, relative; links are neither followed nor listed."""
    out = set()
    for dirpath, _dirs, names in os.walk(folder):
        for name in names:
            p = Path(dirpath) / name
            if not p.is_symlink() and p.is_file():
                out.add(p.relative_to(folder).as_posix())
    return out


def hash_tree(folder: Path) -> dict[str, str]:
    return {rel: sha256(folder / rel) for rel in sorted(walk_files(folder))}


def write_sum_file(path: Path, sums: dict[str, str]) -> None:
    """sha256sum format, so `cd <folder> && sha256sum -c <file>` also works."""
    path.write_text("".join(f"{h}  {rel}\n" for rel, h in sums.items()))


def read_sum_file(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            out[rel] = h
    return out


def sums_item(section: str, name: str, folder: Path, sum_file: Path, verify: bool, what: str,
              fix: str) -> Item:
    if not folder.is_dir():
        return Item(section, name, "missing", f"{what}; folder not found")
    if not sum_file.exists():
        return Item(section, name, "incomplete", f"{what}; no checksum list: run {fix}")
    sums = read_sum_file(sum_file)
    present = walk_files(folder)
    gone = sorted(set(sums) - present)
    new = sorted(present - set(sums))
    kept = sorted(set(sums) & present)
    changed = [rel for rel in kept if sha256(folder / rel) != sums[rel]] if verify else []
    size = sum((folder / rel).stat().st_size for rel in kept)
    detail = f"{what}; {len(sums)} files, {size / 1e9:.2f} GB"
    status = "ok"
    if gone:
        status = "incomplete"
        detail += f"; {len(gone)} listed files gone (first: {gone[0]})"
    if changed:
        status = "incomplete"
        detail += f"; {len(changed)} files changed since listed (first: {changed[0]})"
    if new:
        status = "warning" if status == "ok" else status
        detail += f"; {len(new)} files not in the list (first: {new[0]}): run {fix}"
    if verify and not gone and not changed:
        detail += "; checksums verified"
    return Item(section, name, status, detail)


# --------------------------------------------------------------------- legacy

def legacy_source(root: Path, where: str) -> Path:
    p = Path(where).expanduser()
    return p if p.is_absolute() else root.parent / p


def legacy_items(root: Path, verify: bool = False) -> list[Item]:
    items = []
    for name, where, what in LEGACY:
        dest = root / LEGACY_DIR / name
        item = sums_item("Legacy", name, dest, root / LEGACY_DIR / f"{name}.sha256", verify, what, "adopt-legacy")
        if item.status == "missing":
            item.detail = f"{what}; not moved in yet (expected at {where}): run adopt-legacy"
        else:
            logs = [p for p in dest.rglob("*.log") if "debug" not in p.name and not p.is_symlink()]
            item.ran = span_text(log_span(logs), CLUSTER_TZ)
            files = mtime_span(dest)
            if files[0]:
                item.detail += f"; file dates {files[0]:%Y-%m-%d} → {files[1]:%Y-%m-%d}"
            moved = read_json(root / LEGACY_DIR / ADOPTED, {}).get(name, {}).get("moved")
            item.received = f"moved here {moved[:10]}" if moved else ""
            src = legacy_source(root, where)
            if src.is_symlink() and src.resolve() == dest.resolve():
                item.detail += f"; old path {where} links here"
            else:
                item.detail += f"; no link at the old path {where}"
                item.status = "warning" if item.status == "ok" else item.status
        items.append(item)
    return items


def write_legacy_readme(root: Path) -> None:
    lines = [
        "# Legacy outputs (before design C)",
        "",
        "Moved here unchanged by `scripts/cluster_inventory.py adopt-legacy`; a link at",
        "each old path points here, so older records and analyses still resolve.",
        "`<name>.sha256` lists every file (`cd <name> && sha256sum -c ../<name>.sha256`).",
        "",
        "| Folder | Old path | What |",
        "|---|---|---|",
    ]
    lines += [f"| `{n}` | `{w}` | {t} |" for n, w, t in LEGACY]
    (root / LEGACY_DIR / "README.md").write_text("\n".join(lines) + "\n")


def adopt_legacy(root: Path) -> int:
    (root / LEGACY_DIR).mkdir(parents=True, exist_ok=True)
    problems = []
    for name, where, _what in LEGACY:
        src, dest = legacy_source(root, where), root / LEGACY_DIR / name
        sums = root / LEGACY_DIR / f"{name}.sha256"
        if src.is_symlink() and src.resolve() == dest.resolve():
            print(f"{name}: already here, linked from {where}")
        elif dest.exists():
            problems.append(f"{name}: {dest} exists but {where} is not a link to it")
            continue
        elif src.is_symlink() or not src.is_dir():
            problems.append(f"{name}: {where} is not a folder")
            continue
        elif src.stat().st_dev != dest.parent.stat().st_dev:
            problems.append(f"{name}: {where} is on another disk; not moved")
            continue
        else:
            os.rename(src, dest)  # same disk: a rename, nothing is copied
            src.symlink_to(dest, target_is_directory=True)
            print(f"{name}: moved from {where}; a link is left there")
        if not sums.exists():
            listed = hash_tree(dest)
            write_sum_file(sums, listed)
            print(f"{name}: {len(listed)} files checksummed")
        adopted = read_json(root / LEGACY_DIR / ADOPTED, {})
        if name not in adopted:  # the link left at the old path was made by the move
            moved = dt.datetime.fromtimestamp(os.lstat(src).st_mtime).isoformat(timespec="seconds")
            adopted[name] = {"moved": moved, "from": where}
            (root / LEGACY_DIR / ADOPTED).write_text(json.dumps(adopted, indent=1, sort_keys=True) + "\n")
    write_legacy_readme(root)
    for p in problems:
        print(f"not done: {p}", file=sys.stderr)
    return 1 if problems else 0


# -------------------------------------------------------------------- dataset

def dataset_item(root: Path, dataset: Path, verify: bool = False) -> Item:
    return sums_item("Dataset", "dataset/", dataset, root / DATASET_SUMS, verify,
                     f"QE trajectories and derived sets, indexed in place at {dataset}", "index-dataset")


def dataset_runs(dataset: Path) -> list[tuple[str, str, str]]:
    """(QE output, when it ran, size) for every pw.x output in dataset/ (links skipped)."""
    rows = []
    if not dataset.is_dir():
        return rows
    for rel in sorted(walk_files(dataset)):
        if not rel.endswith(".out"):
            continue
        span = qe_span([dataset / rel])
        if span[0] or span[1]:
            rows.append((rel, span_text(span, CLUSTER_TZ), size_text(dataset / rel)))
    return rows


def index_dataset(root: Path, dataset: Path) -> int:
    listed = hash_tree(dataset)
    write_sum_file(root / DATASET_SUMS, listed)
    print(f"{DATASET_SUMS}: {len(listed)} files of {dataset} (links into this folder are not listed)")
    return 0


# --------------------------------------------------------------------- runpod

def runpod_items(root: Path) -> list[Item]:
    meta = root / RUNPOD_DIR / HF_FILES
    if not meta.exists():
        return [Item("RunPod", "results repository", "missing", "not mirrored yet", "run: sync-hf --all")]
    data = json.loads(meta.read_text())
    items = []
    for run, files in sorted(data["runs"].items()):
        folder = root / RUNPOD_DIR / run
        bad = [f for f, size in files.items()
               if not (folder / f).is_file() or (folder / f).stat().st_size != size]
        status = "ok" if not bad else ("missing" if len(bad) == len(files) else "incomplete")
        detail = f"{len(files)} files, {sum(files.values()) / 1e6:.1f} MB"
        if bad:
            detail += f"; {len(bad)} missing or of another size (first: {bad[0]})"
        logs = [folder / "run.log"] if (folder / "run.log").is_file() else \
            [p for p in folder.rglob("*.log") if "debug" not in p.name]
        items.append(Item("RunPod", run, status, detail, "" if status == "ok" else "run: sync-hf --all",
                          ran=span_text(log_span(logs), RUNPOD_TZ), received=hf_received(root, RUNPOD_DIR, run)))
    return items


# ------------------------------------------------------------------ inventory

def inbox_rows(root: Path) -> list[tuple[str, str, str]]:
    sums = read_sums(root)
    rows = []
    for p in sorted((root / "inbox").glob("*")) if (root / "inbox").is_dir() else []:
        if p.name in ("SHA256SUMS", LEDGER, RECEIVED) or not p.is_file():
            continue
        digest = next((h for h, n in sums.items() if n == p.name), "")
        rows.append((p.name, size_text(p), digest[:16]))
    return rows


def write_inventory(root: Path, items: list[Item], dataset: Path | None = None) -> Path:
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
        "All times are Peru time (UTC-5). Ran: start and end as the outputs record them (pw.x's own",
        "start and end lines, or the first and last log timestamp), converted from the cluster's",
        "US Central clock or RunPod's UTC. Received: when the output reached this machine (the",
        "download date of its archive, its upload to the results repository, or the date a legacy",
        "folder was moved in).",
        "",
    ]
    for section, title in (("QE", "QE campaign 2026-11 (`qe-campaign-2026-11/`)"),
                           ("GPU", "GPU shift-ladder campaign, tag cluster-run-7 (`shift-ladder-gpu/`)"),
                           ("RunPod", "GPU runs on RunPod, mirror of the results repository (`runpod-gpu/`)"),
                           ("Legacy", "Experiments before design C (`legacy/`)"),
                           ("Dataset", "Dataset, indexed in place (`dataset.sha256`)")):
        lines += [f"## {title}", "", "| Item | Status | Ran | Received | Detail |", "|---|---|---|---|---|"]
        for i in items:
            if i.section == section:
                lines.append(f"| `{i.name}` | {i.status} | {i.ran} | {i.received} | {i.detail.replace('|', '/')} |")
        lines.append("")
        if section == "Dataset" and dataset is not None:
            runs = dataset_runs(dataset)
            lines += ["Each pw.x output in `dataset/`, with the dates it prints:", "",
                      "| Output | Ran | Size |", "|---|---|---|"]
            lines += [f"| `{r}` | {when} | {size} |" for r, when, size in runs] or ["| none | | |"]
            lines.append("")
    todo = [i for i in items if i.fetch]
    lines += ["## To download", ""]
    lines += [f"- `{i.name}`: {i.fetch}" for i in todo] or ["Nothing: every expected output is here."]
    lines += ["", "Put each archive in `inbox/` with `python scripts/cluster_inventory.py ingest <archive>`.", ""]
    rows = inbox_rows(root)
    lines += ["## Archives kept (`inbox/`)", "", "| File | Size | SHA-256 (first 16) |", "|---|---|---|"]
    lines += [f"| `{n}` | {s} | `{h}` |" for n, s, h in rows] or ["| none | | |"]
    lines += ["", "## Downloads, dated (`inbox/LEDGER.tsv`)", "",
              "| " + " | ".join(LEDGER_HEAD) + " |", "|" + "---|" * len(LEDGER_HEAD)]
    lines += ["| " + " | ".join(r) + " |" for r in ledger_rows(root)] or ["| none |" + " |" * (len(LEDGER_HEAD) - 1)]
    lines.append("")
    path = root / "INVENTORY.md"
    path.write_text("\n".join(lines))
    return path


def check(repo: Path, root: Path, quiet: bool = False, verify: bool = False) -> int:
    root.mkdir(parents=True, exist_ok=True)
    items = (qe_items(repo, root) + gpu_items(repo, root) + runpod_items(root)
             + legacy_items(root, verify) + [dataset_item(root, root.parent / "dataset", verify)])
    path = write_inventory(root, items, root.parent / "dataset")
    if not quiet:
        width = max(len(i.name) for i in items)
        for i in items:
            dates = "  ".join(x for x in (f"ran {i.ran}" if i.ran else "",
                                          f"received {i.received}" if i.received else "") if x)
            print(f"{i.status:10s} {i.name:{width}s}  {dates or i.detail}")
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
    downloaded = peru(dt.datetime.fromtimestamp(archive.stat().st_mtime, dt.timezone.utc), PERU_TZ)
    now = f"{peru(dt.datetime.now(dt.timezone.utc), PERU_TZ):%Y-%m-%d %H:%M}"
    if digest in sums:
        kept = inbox / sums[digest]
        if archive.parent != inbox.resolve():  # not just re-reading our own copy
            append_ledger(root, [f"{downloaded:%Y-%m-%d %H:%M}", now, "duplicate", kept.name,
                                 digest[:16], archive.name])
        print(f"already received as inbox/{kept.name}; unpacking again skips identical files")
    else:
        kept = inbox / f"{downloaded:%Y-%m-%d}_{archive.name}"
        if kept.exists():
            kept = inbox / f"{downloaded:%Y-%m-%d_%H%M%S}_{archive.name}"
        shutil.copy2(archive, kept)
        with open(inbox / "SHA256SUMS", "a") as fh:
            fh.write(f"{digest}  {kept.name}\n")
        append_ledger(root, [f"{downloaded:%Y-%m-%d %H:%M}", now, "received", kept.name, digest[:16], archive.name])
        print(f"kept as inbox/{kept.name} (sha256 {digest[:16]}…)")
    got = read_json(inbox / RECEIVED, {})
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
                    got.setdefault(rel.as_posix(), kept.name)
                else:
                    conflicts.append(rel.as_posix())
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            os.utime(dest, (m.mtime, m.mtime))  # keep the cluster's file dates
            got[rel.as_posix()] = kept.name
            written += 1
    (inbox / RECEIVED).write_text(json.dumps(got, indent=0, sort_keys=True) + "\n")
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
    for job in sorted(campaign.glob("stage5_replicas_bulk_LiF_142K/*/job.sbatch")):
        rel = job.parent.relative_to(campaign).as_posix()
        m = REPLICA142_JOB.match(rel)
        if m:
            jobs[rel] = f"LIF64_KJPAW_REP142_S{m.group(1)}"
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

def sync_hf(repo: Path, root: Path, run_ids: list[str], all_runs: bool = False) -> int:
    """Mirror runs of the results repository: cluster nodes into shift-ladder-gpu/,
    every other run (RunPod) into runpod-gpu/, whose HF_FILES.json records the
    files and sizes that `check` then expects."""
    from huggingface_hub import HfApi, snapshot_download

    results_repo = node_env(repo, node_ids(repo)[0])["RESULTS_REPO"]
    info = HfApi().model_info(results_repo, files_metadata=True)
    files: dict[str, dict[str, int]] = {}
    for s in info.siblings:
        top, _, rest = s.rfilename.partition("/")
        if rest:
            files.setdefault(top, {})[rest] = s.size or 0
    cluster = set(node_ids(repo)) | {SMOKE_ID}
    ids = sorted(files) if all_runs else (run_ids or sorted(cluster))
    uploads: dict[str, list[str]] = {}
    for c in HfApi().list_repo_commits(results_repo):
        m = re.match(r"run ([^/\s]+)", c.title or "")
        if m:
            uploads.setdefault(m.group(1), []).append(c.created_at.isoformat(timespec="seconds"))
    mirrored: dict[str, dict[str, dict]] = {GPU_DIR: {}, RUNPOD_DIR: {}}
    for run_id in ids:
        if run_id not in files:
            print(f"{run_id}: not in {results_repo} yet")
            continue
        dest = GPU_DIR if run_id in cluster else RUNPOD_DIR
        snapshot_download(results_repo, revision=info.sha, allow_patterns=[f"{run_id}/*"], local_dir=root / dest)
        mirrored[dest][run_id] = files[run_id]
        print(f"{run_id}: synced into {dest}/")
    now = dt.datetime.now().isoformat(timespec="seconds")
    for dest, runs in mirrored.items():
        if not runs:
            continue
        meta = root / dest / HF_FILES
        data = read_json(meta, {"runs": {}})
        data.update(repo=results_repo, revision=info.sha, synced=now)
        data.setdefault("runs", {}).update(runs)
        data.setdefault("uploaded", {}).update({r: sorted(uploads[r]) for r in runs if r in uploads})
        data.setdefault("synced_runs", {}).update({r: now for r in runs})
        meta.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return check(repo, root)


# ----------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=here, help="repository root (default: this script's)")
    ap.add_argument("--root", type=Path, default=None,
                    help="cluster outputs folder (default: $CLUSTER_OUTPUTS or <repo>/cluster_outputs)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="compare expected with present; write INVENTORY.md")
    p.add_argument("--verify", action="store_true", help="also re-hash every checksummed file")
    p = sub.add_parser("ingest", help="keep a downloaded archive in inbox/ and unpack it")
    p.add_argument("archive", type=Path)
    p = sub.add_parser("link-dataset", help="link received QE outputs into dataset/ (bring-back table)")
    p.add_argument("--dataset", type=Path, default=None, help="default: dataset/ next to the outputs folder")
    p = sub.add_parser("sync-hf", help="mirror GPU runs from the results repository")
    p.add_argument("run_ids", nargs="*", help="default: the cluster nodes")
    p.add_argument("--all", action="store_true", help="every run in the repository (RunPod runs too)")
    sub.add_parser("adopt-legacy", help="move the LEGACY folders in, link them back, checksum them")
    p = sub.add_parser("index-dataset", help="write dataset.sha256 for dataset/")
    p.add_argument("--dataset", type=Path, default=None, help="default: dataset/ next to the outputs folder")
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    root = (args.root or Path(os.environ.get("CLUSTER_OUTPUTS") or repo / "cluster_outputs")).expanduser().resolve()
    dataset = (getattr(args, "dataset", None) or root.parent / "dataset").expanduser().resolve()
    if args.cmd == "check":
        return check(repo, root, verify=args.verify)
    if args.cmd == "ingest":
        return ingest(repo, root, args.archive)
    if args.cmd == "link-dataset":
        return link_dataset(repo, root, dataset)
    if args.cmd == "adopt-legacy":
        status = adopt_legacy(root)
        return max(status, check(repo, root))
    if args.cmd == "index-dataset":
        index_dataset(root, dataset)
        return check(repo, root)
    return sync_hf(repo, root, args.run_ids, args.all)


if __name__ == "__main__":
    sys.exit(main())
