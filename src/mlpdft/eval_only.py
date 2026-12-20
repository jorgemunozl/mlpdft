"""Eval-only shift-ladder runs: score models of an earlier run on the current sets.

``scripts/run_shift_ladder.sh`` uses these steps when the node settings name
``EVAL_FROM_RUN`` (an earlier run's folder in ``RESULTS_REPO``) or
``EXTRA_SET_FILE`` (a set staged on the host). Both are off by default.

* ``stage-extra-set``: checks the staged file's SHA-256 against
  ``EXTRA_SET_SHA256``, copies it into the dataset folder as
  ``<name>.extxyz`` and adds it to ``manifest.json`` with its role, which must
  be a shift role (``shift_...``): ``uq_evaluate`` then scores it like the
  other shift sets, with AUROC against the in-distribution reference.
  Running it again on the same folder is a no-op when the entry matches.
* ``fetch-run``: downloads the trained arm groups of an earlier run from
  ``RESULTS_REPO`` into ``<train dir>/<group>/``, without their
  ``evaluation/`` folders, so the run script evaluates them and trains nothing.
  Every group must have its ``arms_manifest.json`` and every model file it
  names; the recorded ``foundation_model`` (an absolute path on the training
  machine) is replaced by the local registry model, and the original kept as
  ``foundation_model_recorded``. ``eval_from_run.json`` in each group records
  the source run, the repository revision and each model file's SHA-256.
* ``zero-shot-group``: writes the manifest of the zero-shot group (no trained
  arm; ``uq_evaluate`` adds the foundation model), as ``uq_compare --arms
  zero-shot`` would, without running ``uq_compare``.
* ``check-groups``: fails unless every group folder holds a manifest whose
  model files all exist (the guard that keeps an eval-only run from training).
* ``foundation``: downloads the registry foundation model if it is missing and
  checks its SHA-256 when ``FOUNDATION_MODEL_SHA256`` is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

RESERVED_ROLES = ("train", "monitor", "calibration", "test", "test_timeblock")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
FOUNDATION_KEY = "mace_omat_medium"  # uq_compare's default --model-key
ZERO_SHOT = "zero-shot"


class EvalOnlyError(SystemExit):
    """A refusal with a message; exits with status 3 (distinct from a crash)."""

    def __init__(self, message: str):
        print(f"eval-only: {message}", file=sys.stderr)
        super().__init__(3)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_entry(path: Path, role: str, digest: str) -> dict:
    """Manifest entry of an extended XYZ set, in the fields of build_shift_ladder_dataset."""
    from ase.io import read

    frames = read(path, index=":")
    if not frames:
        raise EvalOnlyError(f"{path}: no frames")
    steps = [int(a.info["scf_step"]) for a in frames if "scf_step" in a.info]
    runs = sorted({str(a.info.get("run", "")) for a in frames})
    types = sorted({str(a.info.get("config_type", "")) for a in frames})
    missing = [i for i, a in enumerate(frames) if "REF_energy" not in a.info or "REF_forces" not in a.arrays]
    if missing:
        raise EvalOnlyError(f"{path}: {len(missing)} frames lack REF_energy or REF_forces (first: {missing[0]})")
    return {
        "role": role, "source_runs": runs, "source_file": path.name,
        "config_type": types[0] if len(types) == 1 else types, "frames": len(frames),
        "atoms_per_frame": len(frames[0]),
        "scf_steps": [min(steps), max(steps)] if steps else None,
        "sha256": digest, "added_by": "scripts/run_shift_ladder.sh (EXTRA_SET_FILE)",
    }


def stage_extra_set(data_dir: Path, source: Path, name: str, role: str, expected: str) -> dict:
    """Copy a staged set into the dataset folder and add it to manifest.json."""
    expected = (expected or "").strip().lower()
    if not NAME_PATTERN.match(name or ""):
        raise EvalOnlyError(f"EXTRA_SET_NAME {name!r}: letters, digits and underscores only")
    if role in RESERVED_ROLES or not (role or "").startswith("shift_"):
        raise EvalOnlyError(f"EXTRA_SET_ROLE {role!r}: must be a shift role (shift_...), "
                            f"not one of {', '.join(RESERVED_ROLES)}")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise EvalOnlyError("EXTRA_SET_SHA256 must be a 64-character hex SHA-256")
    source = Path(source)
    if not source.is_file():
        raise EvalOnlyError(f"EXTRA_SET_FILE {source} does not exist (stage it on the host first)")
    digest = sha256(source)
    if digest != expected:
        raise EvalOnlyError(f"EXTRA_SET_FILE {source}: SHA-256 {digest} differs from EXTRA_SET_SHA256 {expected}")
    manifest_path = Path(data_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    target = Path(data_dir) / f"{name}.extxyz"
    old = manifest["sets"].get(name)
    if old is not None:
        if old.get("sha256") == digest and old.get("role") == role and target.is_file() and sha256(target) == digest:
            print(f"extra set {name}: already staged ({digest[:12]}, role {role})")
            return old
        raise EvalOnlyError(f"set {name} is already in the dataset with another file or role")
    if target.exists():
        raise EvalOnlyError(f"{target} exists but is not in manifest.json")
    entry = set_entry(source, role, digest)
    shutil.copyfile(source, target)
    if sha256(target) != digest:
        raise EvalOnlyError(f"{target}: copy does not match its source")
    manifest["sets"][name] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"extra set {name}: {entry['frames']} frames of {len(entry['source_runs'])} runs, role {role}, "
          f"SHA-256 {digest[:12]} verified, added to {manifest_path}")
    return entry


def model_paths(manifest: dict) -> list[str]:
    """Every model or covariance path an arms manifest names (relative to its folder)."""
    paths = []
    for arm in manifest.get("arms", {}).values():
        if not isinstance(arm, dict):
            continue
        paths += [m["model_path"] for m in arm.get("members", [])]
        for key in ("model_path", "covariance"):
            if arm.get(key):
                paths.append(arm[key])
    return paths


def check_group(folder: Path, allow_empty: bool = False) -> list[Path]:
    """The model files of one group; refuses a group that is not ready to evaluate."""
    manifest_path = folder / "arms_manifest.json"
    if not manifest_path.is_file():
        raise EvalOnlyError(f"{folder}: no arms_manifest.json; an eval-only run never trains")
    paths = model_paths(json.loads(manifest_path.read_text()))
    if not paths and not allow_empty:
        raise EvalOnlyError(f"{manifest_path}: names no trained model")
    files = [folder / p for p in paths]
    absolute = [p for p in paths if Path(p).is_absolute()]
    if absolute:
        raise EvalOnlyError(f"{manifest_path}: absolute model paths {absolute} (from another machine)")
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise EvalOnlyError(f"{folder}: model files missing: {', '.join(missing)}")
    return files


def foundation_path() -> Path:
    from mlpdft.constants import MODEL_REGISTRY

    return MODEL_REGISTRY[FOUNDATION_KEY].path


def localize_foundation(folder: Path, foundation: Path) -> None:
    """Point a downloaded manifest's foundation_model at the local registry model."""
    path = folder / "arms_manifest.json"
    manifest = json.loads(path.read_text())
    recorded = manifest.get("foundation_model")
    if recorded and recorded != str(foundation):
        manifest.setdefault("foundation_model_recorded", recorded)
    manifest["foundation_model"] = str(foundation)
    path.write_text(json.dumps(manifest, indent=2))


def fetch_run(repo: str, run: str, groups: list[str], train_dir: Path, revision: str | None,
              foundation: Path, download=None) -> None:
    """Download the trained groups of ``run`` (no evaluation/) into ``train_dir/<group>``."""
    train_dir.mkdir(parents=True, exist_ok=True)
    wanted = [g for g in groups if g != ZERO_SHOT and not (train_dir / g / "arms_manifest.json").is_file()]
    for g in groups:
        if g != ZERO_SHOT and g not in wanted:
            print(f"group {g}: already fetched on an earlier attempt")
    if wanted:
        if download is None:
            from huggingface_hub import HfApi, snapshot_download

            revision = revision or HfApi().model_info(repo).sha

            def download(local_dir: Path) -> None:
                snapshot_download(repo_id=repo, repo_type="model", revision=revision, local_dir=str(local_dir),
                                  allow_patterns=[f"{run}/{g}/*" for g in wanted],
                                  ignore_patterns=["*/evaluation/*", "*/checkpoints/*", "*.pt"])
        with tempfile.TemporaryDirectory(dir=train_dir, prefix=".fetch-") as tmp:
            download(Path(tmp))
            for g in wanted:
                src = Path(tmp) / run / g
                if not src.is_dir():
                    raise EvalOnlyError(f"{repo}/{run}/{g} not found (revision {revision})")
                shutil.rmtree(src / "evaluation", ignore_errors=True)
                dest = train_dir / g
                if dest.exists():  # unfinished folder of an earlier attempt, without a manifest
                    shutil.rmtree(dest)
                shutil.move(str(src), str(dest))
    for g in groups:
        if g == ZERO_SHOT:
            continue
        folder = train_dir / g
        if (folder / "evaluation").exists() and not (folder / "evaluation" / "metrics.json").is_file():
            shutil.rmtree(folder / "evaluation")
        files = check_group(folder)
        localize_foundation(folder, foundation)
        record = folder / "eval_from_run.json"
        if g in wanted or not record.is_file():
            record.write_text(json.dumps({
                "source_repo": repo, "source_run": run, "source_group": g, "revision": revision,
                "models": {str(f.relative_to(folder)): sha256(f) for f in files},
            }, indent=2))
        print(f"group {g}: {len(files)} model files from {repo}/{run}/{g} ready to evaluate")


def zero_shot_group(train_dir: Path, foundation: Path) -> None:
    folder = train_dir / ZERO_SHOT
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "arms_manifest.json").write_text(json.dumps({
        "format_version": 1, "paths_relative_to": "run directory (this file's folder)",
        "foundation_model": str(foundation), "arms": {},
        "note": "eval-only run: no training; uq_evaluate adds the foundation model as the zero-shot arm",
    }, indent=2))
    print(f"group {ZERO_SHOT}: foundation model {foundation}")


def ensure_foundation(expected: str | None, offline: bool) -> Path:
    path = foundation_path()
    if not path.is_file():
        if offline:
            raise EvalOnlyError(f"foundation model missing: {path} (run scripts/stage_offline.sh)")
        from huggingface_hub import snapshot_download

        from mlpdft.constants import MODEL_REGISTRY

        snapshot_download(repo_id=MODEL_REGISTRY[FOUNDATION_KEY].hf_id, repo_type="model",
                          local_dir=str(path.parent))
    if not path.is_file():
        raise EvalOnlyError(f"foundation model missing after download: {path}")
    digest = sha256(path)
    if expected and digest != expected.strip().lower():
        raise EvalOnlyError(f"foundation model {path}: SHA-256 {digest} differs from FOUNDATION_MODEL_SHA256")
    print(f"foundation model {path}: SHA-256 {digest}")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stage-extra-set")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--file", required=True, type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--role", required=True)
    p.add_argument("--sha256", required=True)
    p = sub.add_parser("fetch-run")
    p.add_argument("--repo", default=os.environ.get("RESULTS_REPO"))
    p.add_argument("--run", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--train-dir", required=True, type=Path)
    p.add_argument("groups", nargs="+")
    p = sub.add_parser("zero-shot-group")
    p.add_argument("--train-dir", required=True, type=Path)
    p = sub.add_parser("check-groups")
    p.add_argument("--train-dir", required=True, type=Path)
    p.add_argument("groups", nargs="+")
    p = sub.add_parser("foundation")
    p.add_argument("--sha256", default=None)
    p.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    if args.command == "stage-extra-set":
        stage_extra_set(args.data_dir, args.file, args.name, args.role, args.sha256)
    elif args.command == "fetch-run":
        if not args.repo:
            raise EvalOnlyError("RESULTS_REPO is not set")
        fetch_run(args.repo, args.run, args.groups, args.train_dir, args.revision or None, foundation_path())
    elif args.command == "zero-shot-group":
        zero_shot_group(args.train_dir, foundation_path())
    elif args.command == "check-groups":
        for g in args.groups:
            check_group(args.train_dir / g, allow_empty=(g == ZERO_SHOT))
        print(f"eval-only: groups {', '.join(args.groups)} ready; nothing will be trained")
    elif args.command == "foundation":
        ensure_foundation(args.sha256, args.offline)


if __name__ == "__main__":
    main()
