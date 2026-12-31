"""Two descriptive baselines a referee asked for. EXPLORATORY: used in no verdict.

(a) ``sigma = c |F_pred|``: the uncertainty of an atom is proportional to the
    norm of its predicted force (the same value on its three components). ``c``
    (the evaluator's NLL factor alpha) and the split-conformal q are fitted on
    the calibration set and applied unchanged to every set. Without calibration
    replicas they are fitted on the in-distribution reference set, and every row
    says ``dry_run_in_sample=True``. The arm's own sigma is scored beside it,
    fitted the same way on the same set.

(b) SOAP distance to the training pool as a shift detector (smooth overlap of
    atomic positions; the method of the paper's ``figs/fig_distance.py``), next
    to the arm's per-frame RMS sigma on the same evenly spaced frames.

Every number comes from ``uq_metrics`` with the evaluator's bootstrap blocks.

Usage
-----
    python -m mlpdft.exploratory_baselines --group-dir <node>/committee [<node>/snapshots] \\
        --dataset-dir <dataset> --soap-json <fig_distance.json> --out-dir <out>

``--soap-compute`` computes the distances instead (needs dscribe 2.1.1).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from ase.io import read

from mlpdft import uq_metrics
from mlpdft.uq_evaluate import FORCES_KEY, _summaries, blocks_for

TARGET = 0.9
FRAMES_PER_SET = 100  # evenly spaced frames per set for the SOAP comparison
POOL_FRAMES = 384
SOAP_SPECIES = {"Li": 3, "F": 9}
# names in fig_distance.json -> dataset set names; "temperature" (300 K replicas) has no evaluation npz
SOAP_JSON_NAMES = {"time_block": "test_timeblock", "state": "shift_bulk_npt", "temperature": "thermal_300K",
                   "f_doped": "shift_fdoped", "li_metal": "shift_li_metal", "film": "shift_interface"}
METRICS = ("spearman_frame", "spearman_atom", "miscal_area_cal", "nll_cal", "coverage_1sigma_cal",
           "coverage_2sigma_cal", "conformal_coverage_90")


def every_index(length: int, n: int) -> np.ndarray:
    """Indices of at most n evenly spaced items, as ``figdata.every``."""
    if length <= n:
        return np.arange(length)
    return np.array([int(i * length / n) for i in range(n)])


def force_norm_sigma(f_pred: np.ndarray) -> np.ndarray:
    """|F_pred| of each atom, repeated on its three components."""
    return np.repeat(np.linalg.norm(f_pred, axis=1)[:, None], 3, axis=1)


def check_frames(data: dict, frames: list, label: str) -> None:
    """The dataset frames must be the frames of the npz: count, atoms per frame, scf_step and run."""
    frame = data["frame"]
    if len(data["scf_step"]) != len(frames) or int(frame.max()) + 1 != len(frames):
        raise ValueError(f"{label}: npz has {len(data['scf_step'])} frames, the dataset {len(frames)}")
    atoms = np.bincount(frame, minlength=len(frames))
    if np.any(atoms != np.array([len(a) for a in frames])) or len(data["err"]) != len(frame):
        raise ValueError(f"{label}: atoms per frame differ between npz and dataset")
    steps = np.array([a.info.get("scf_step", -1) for a in frames])
    if np.any(steps != data["scf_step"]):
        raise ValueError(f"{label}: scf_step differs between npz and dataset")
    runs = np.array([str(a.info.get("run", "")) for a in frames])
    if "run" in data and np.any(runs != data["run"].astype(str)):
        raise ValueError(f"{label}: run differs between npz and dataset")


def load_set(npz: Path, extxyz: Path, block_steps: int) -> dict:
    """One evaluation set of one arm: err, own sigma, |F_pred| sigma, frame, blocks."""
    with np.load(npz) as z:
        data = {k: z[k] for k in z.files}
    frames = read(extxyz, index=":")
    check_frames(data, frames, f"{npz.parent.name}/{npz.stem}")
    ref = np.concatenate([a.arrays[FORCES_KEY] for a in frames])
    return {"err": data["err"], "sigma": data["sigma"], "force_norm": force_norm_sigma(data["err"] + ref),
            "frame": data["frame"], "block": blocks_for(frames, block_steps)[0]}


def fit_constants(err: np.ndarray, sigma: np.ndarray, target: float = TARGET) -> tuple[float, float]:
    return uq_metrics.nll_scale(err, sigma), uq_metrics.conformal_multiplier(err, sigma, target)


def baseline_rows(sets: dict, fit_set: str, id_set: str, sigma_key: str, n_boot: int,
                  workers: int = 1) -> list[dict]:
    """Calibrated metrics of one sigma (``force_norm`` or ``sigma``) on every set, constants from ``fit_set``."""
    alpha, q = fit_constants(sets[fit_set]["err"], sets[fit_set][sigma_key])
    summaries = _summaries({name: (d["err"], d[sigma_key], d["frame"], d["block"], alpha, q, TARGET, n_boot)
                            for name, d in sets.items()}, workers)  # uq_metrics.summarize per set
    rows = []
    for name, d in sets.items():
        summary = summaries[name]
        row = {"set": name, "n_frames": summary["n_frames"], "n_atoms": summary["n_atoms"],
               "n_blocks": summary["n_blocks"], "c": alpha, "conformal_q": q, "id_set": id_set}
        for metric in METRICS:
            row[metric] = summary["point"][metric]
            row[f"{metric}_lo"], row[f"{metric}_hi"] = summary["ci95"][metric]
        ref = sets[id_set]
        row["shift_auroc_vs_id"] = None if name == id_set else uq_metrics.shift_auroc(
            ref[sigma_key], ref["frame"], d[sigma_key], d["frame"])
        rows.append(row)
    return rows


def evaluate_group(group_dir: Path, dataset_dir: Path, *, block_steps: int = 1000, n_boot: int = 1000,
                   workers: int = 1) -> dict:
    """Baseline (a) for every arm of one arm-group folder that has saved npz files."""
    report = json.loads((group_dir / "evaluation" / "metrics.json").read_text())
    roles = {n: s["role"] for n, s in json.loads((dataset_dir / "manifest.json").read_text())["sets"].items()}
    calibration, id_reference = report["calibration_set"], report["id_reference_set"]
    fit_set = calibration or id_reference
    rows, raw, arms = [], [], {}
    for arm, arm_report in report["arms"].items():
        folder = group_dir / "evaluation" / arm
        if not folder.is_dir():  # member-subset variants write no npz
            continue
        sets = {name: load_set(folder / f"{name}.npz", dataset_dir / f"{name}.extxyz", block_steps)
                for name in arm_report["sets"] if (folder / f"{name}.npz").is_file()}
        id_set = next((n for n in sets if roles[n] == "test"), id_reference)
        if fit_set not in sets or id_set not in sets:
            raise ValueError(f"{group_dir.name}/{arm}: no npz for the fit set {fit_set} or the ID set {id_set}")
        arms[arm] = {"sets": sets, "id_set": id_set, "report": arm_report}
        sources = [("force_norm", "force_norm")]
        if all(np.all(np.isfinite(d["sigma"])) for d in sets.values()):
            sources.append(("arm_sigma", "sigma"))
        for source, key in sources:
            for row in baseline_rows(sets, fit_set, id_set, key, n_boot, workers):
                rows.append({"group": group_dir.name, "arm": arm, "sigma_source": source, "role": roles[row["set"]],
                             "c_fit_set": fit_set, "dry_run_in_sample": calibration is None,
                             "exploratory": True, **row})
        for name in sets:
            saved = arm_report["sets"][name]
            raw.append({"group": group_dir.name, "arm": arm, "set": name, **saved.get("point", {}),
                        "shift_auroc_vs_id": saved.get("shift_auroc_vs_id")})
    return {"rows": rows, "raw": raw, "arms": arms}


def soap_frame_distances(pool_frames: list, frames: list, *, n_pool: int = POOL_FRAMES, r_cut: float = 5.0,
                         sigma: float = 0.5, n_max: int = 8, l_max: int = 6) -> np.ndarray:
    """Per frame, the mean over atoms of sqrt(2 - 2k) to the nearest same-species pool environment.

    ``k`` is the dot product of unit-normalised SOAP vectors; the pool is
    ``n_pool`` evenly spaced frames of ``pool_frames``. Same method as the
    paper's ``figs/fig_distance.py`` (dscribe 2.1.1, imported lazily).
    """
    from dscribe.descriptors import SOAP

    soap = SOAP(species=list(SOAP_SPECIES), r_cut=r_cut, n_max=n_max, l_max=l_max, sigma=sigma,
                periodic=True, sparse=False)

    def environments(chosen: list) -> dict:
        vectors = {s: [] for s in SOAP_SPECIES}
        owner = {s: [] for s in SOAP_SPECIES}
        for i, atoms in enumerate(chosen):
            x = soap.create(atoms).astype(np.float64)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            for s, z in SOAP_SPECIES.items():
                rows = np.flatnonzero(atoms.numbers == z)
                vectors[s].append(x[rows].astype(np.float32))
                owner[s].append(np.full(len(rows), i))
        return {s: (np.concatenate(vectors[s]), np.concatenate(owner[s])) for s in SOAP_SPECIES}

    pool = environments([pool_frames[i] for i in every_index(len(pool_frames), n_pool)])
    query = environments(frames)
    total, count = np.zeros(len(frames)), np.zeros(len(frames))
    for s in SOAP_SPECIES:
        x, own = query[s]
        if len(x) == 0:
            continue
        if len(pool[s][0]) == 0:
            raise ValueError(f"the pool has no {s} environment")
        nearest = np.concatenate([(x[i:i + 256] @ pool[s][0].T).max(axis=1) for i in range(0, len(x), 256)])
        total += np.bincount(own, np.sqrt(np.clip(2.0 - 2.0 * nearest, 0.0, None)), len(frames))
        count += np.bincount(own, minlength=len(frames))
    return total / count


def distances_from_json(path: Path) -> dict:
    per_frame = json.loads(path.read_text())["settings"]["base"]["per_frame"]
    return {target: np.array(per_frame[name]["all"]) for name, target in SOAP_JSON_NAMES.items() if name in per_frame}


def computed_distances(dataset_dir: Path, names: list) -> dict:
    pool = read(dataset_dir / "train_pool.extxyz", index=":")
    out = {}
    for name in names:
        frames = read(dataset_dir / f"{name}.extxyz", index=":")
        out[name] = soap_frame_distances(pool, [frames[i] for i in every_index(len(frames), FRAMES_PER_SET)])
    return out


def soap_rows(distances: dict, arms: dict, group: str, id_set: str | None = None) -> list[dict]:
    """AUROC of the SOAP distance against the arm's RMS sigma on the same frames, per shift set.

    ``distances`` holds the per-frame distances of the ``every_index`` subsample
    of each set. Boron sets (``far_*``) are skipped.
    """
    rows = []
    for arm, a in arms.items():
        sets, reference = a["sets"], id_set or a["id_set"]
        if reference not in distances:
            raise ValueError(f"no SOAP distances for the ID set {reference}; use --soap-compute")
        d_id = distances[reference]

        def rms_sigma(name: str) -> np.ndarray | None:
            d = sets[name]
            if not np.all(np.isfinite(d["sigma"])):
                return None
            values = uq_metrics.per_frame(d["err"], d["sigma"], d["frame"])[1]
            picked = values[every_index(len(values), FRAMES_PER_SET)]
            if len(picked) != len(distances[name]):
                raise ValueError(f"{name}: {len(distances[name])} SOAP distances for {len(picked)} frames")
            return picked

        sigma_id = rms_sigma(reference)
        for name, d_shift in distances.items():
            if name == reference or name.startswith("far_"):
                continue
            row = {"group": group, "arm": arm, "set": name, "id_set": reference, "exploratory": True,
                   "n_id_frames": len(d_id), "n_shift_frames": len(d_shift),
                   "soap_distance_median_id": float(np.median(d_id)),
                   "soap_distance_median": float(np.median(d_shift)),
                   "soap_auroc": uq_metrics.auroc(d_id, d_shift),
                   "sigma_auroc_subsample": None, "sigma_auroc_full": None}
            if name in sets:
                sigma_shift = rms_sigma(name)
                if sigma_id is not None and sigma_shift is not None:
                    row["sigma_auroc_subsample"] = uq_metrics.auroc(sigma_id, sigma_shift)
                if reference == a["id_set"]:
                    row["sigma_auroc_full"] = a["report"]["sets"][name].get("shift_auroc_vs_id")
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group-dir", required=True, type=Path, nargs="+", help="arm-group folders of a run")
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    soap = ap.add_mutually_exclusive_group()
    soap.add_argument("--soap-json", type=Path, help="fig_distance.json with per-frame distances")
    soap.add_argument("--soap-compute", action="store_true", help="compute the distances (needs dscribe)")
    ap.add_argument("--soap-id-set", default=None, help="ID set of (b); default: the ID set of (a)")
    ap.add_argument("--block-steps", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                    help="CPU processes for the bootstrap (1 = in process)")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, raw, distance_rows = [], [], []
    distances = distances_from_json(args.soap_json) if args.soap_json else None
    for group_dir in args.group_dir:
        result = evaluate_group(group_dir, args.dataset_dir, block_steps=args.block_steps, n_boot=args.n_boot,
                                workers=args.workers)
        rows += result["rows"]
        raw += result["raw"]
        if args.soap_compute and distances is None:
            names = sorted({n for a in result["arms"].values() for n in a["sets"]})
            distances = computed_distances(args.dataset_dir, names)
        if distances is not None:
            distance_rows += soap_rows(distances, result["arms"], group_dir.name, args.soap_id_set)
    write_csv(args.out_dir / "force_norm_baseline.csv", rows)
    write_csv(args.out_dir / "arm_raw_metrics.csv", raw)
    if distance_rows:
        write_csv(args.out_dir / "soap_shift_auroc.csv", distance_rows)
    for r in rows:
        auroc = r["shift_auroc_vs_id"]
        print(f"{r['arm']:10s} {r['sigma_source']:10s} {r['set']:16s} c {r['c']:.4g}  rho_f {r['spearman_frame']:.3f}"
              f"  rho_a {r['spearman_atom']:.3f}  miscal {r['miscal_area_cal']:.3f}  NLL {r['nll_cal']:.3f}"
              f"  cov {r['coverage_1sigma_cal']:.3f}/{r['coverage_2sigma_cal']:.3f}/{r['conformal_coverage_90']:.3f}"
              f"  AUROC {'-' if auroc is None else f'{auroc:.3f}'}")
    for r in distance_rows:
        fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        print(f"SOAP {r['arm']:10s} {r['set']:16s} SOAP {fmt(r['soap_auroc'])}  sigma sub "
              f"{fmt(r['sigma_auroc_subsample'])}  sigma full {fmt(r['sigma_auroc_full'])}")


if __name__ == "__main__":
    main()
