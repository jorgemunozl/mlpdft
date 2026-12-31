"""Seed-pooled, paired intervals and the ADR-0009 verdicts across design-C runs.

Each design-C run holds one seed set and writes, through ``uq_evaluate``,
``<run>/evaluation/metrics.json`` (set roles) and
``<run>/evaluation/<arm>/<set>.npz`` (per-atom ``err``, ``sigma`` and ``frame``,
per-member ``member_err``, per-frame ``run`` and ``scf_step``); a run trained in
arm groups has one ``evaluation`` per group, ``<run>/<group>/evaluation``. This
module reads the runs of one label rung and applies
``assets/research/decisions/ADR-0009``:

* **cells:** a metric is computed per data unit (a replica, or a time block of
  one trajectory) and per seed set; a comparison uses the per-cell difference
  between two arms on the same frames;
* **interval:** a two-way t interval over data units x seed sets with variance
  (MS_D + MS_S) / (a b) and Satterthwaite degrees of freedom; with one data
  unit, a t interval over the seed sets only, labelled conditional;
* **reference** (note of 2026-12-11): ``committee@k4``, the matched size. Each
  of the five 4-of-5 member subsets predicts with its mean and sample standard
  deviation, is calibrated with its own alpha and conformal multiplier, and is
  scored in every cell like a full arm; the cell value is the mean over the
  subsets. It is built from the saved ``member_err``;
* **verdicts:** rules 2 (accuracy), 3 (ranking), 4 (calibration), 5 (shift
  detection), 7 (seed consistency), 9 (Holm on the primary family) and 10
  (leakage). Calibration gets no verdict under shift (rule 4), and nothing on
  ``test_timeblock`` does (rule 10). Cost (rule 6) and label-rung trends (rule 8) are not handled here;
* **exploratory, without verdicts:** the full five-member committee and the
  size curves ``<arm>@k3`` and ``<arm>@k2`` (``"exploratory": true``), and the
  ``diagnostics`` of every arm: how much the per-frame error varies
  (``err_cv``, ``err_iqr_ratio``) and how many independent frames a trajectory
  holds (``n_eff``, ``n_eff_sigma``), which say whether a rank correlation had
  anything to rank. ``n_eff`` is an upper bound for an oscillating or drifting
  series. The calibrated metrics of ``@k2``, and partly of ``@k3``, say little
  about ensemble size: the NLL scale alpha averages 1/sigma^2, which with two
  or three members is set by the few components where they nearly coincide.

The analysis is refused unless the committee has five members and snapshots,
mhc and shallow-nll have four. ``--reference committee`` uses the full
committee, whatever its size, as a pipeline check: no verdict is given, and
none is given either while the ID test replicas are missing (rule 10).

Give no block length for ``shift_interface``: the film relaxes during the whole
run, so its time blocks are not repeated samples (ADR-0009, note of 2026-12-17)
and its interval covers the seed sets only. ``infer`` refuses one.

Usage
-----
    python -m mlpdft.uq_inference --runs seed1/ seed2/ seed3/ --out inference.json \
        --table inference.csv \
        --block-steps shift_fdoped=1000 --block-steps shift_li_metal=1000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from mlpdft import uq_evaluate as ue
from mlpdft import uq_metrics as um

COMMITTEE = "committee"
COMMITTEE_MEMBERS = 5
FAMILY_MEMBERS = 4  # the matched size of every ensemble in the primary family
REFERENCE_ARM = ue.variant_name(COMMITTEE, FAMILY_MEMBERS)
FAMILY_ENSEMBLES = ("snapshots", "mhc", "shallow-nll")
UNCERTAINTY_ARMS = (*FAMILY_ENSEMBLES, "llpr")
ACCURACY_CONTROLS = ("frozen-probe", "zero-shot")
PRIMARY_LABELS = 1000
SEED_SETS = 3
ACCURACY_MARGIN = 1.25
CONFORMAL_TARGET = 0.9
CONFORMAL_BAND = (0.85, 0.95)
MIN_UNITS = 3
DRIFTING_SETS = {"shift_interface"}


# --------------------------------------------------------------------------- intervals

def _no_interval(cells: np.ndarray) -> dict:
    nan = float("nan")
    return {"mean": float(cells.mean()), "low": nan, "high": nan, "se": nan, "df": nan, "p": nan,
            "units": int(cells.shape[0]), "seeds": int(cells.shape[1]),
            "per_seed": [float(v) for v in cells.mean(axis=0)], "conditional": cells.shape[0] == 1}


def two_way_interval(cells: np.ndarray, level: float = 0.95) -> dict:
    """Mean of an (a data units, b seed sets) grid and its ADR-0009 t interval.

    The variance of the mean is (MS_D + MS_S) / (a b), the conservative form of the
    two-way random-effects decomposition without replication. With a = 1 (or b = 1)
    it reduces to a t interval over the other factor.
    """
    cells = np.asarray(cells, dtype=float)
    if cells.ndim != 2 or not np.isfinite(cells).all():
        raise ValueError("cells must be a complete, finite (units, seeds) grid")
    a, b = cells.shape
    mean = float(cells.mean())
    terms = []  # (mean square, its degrees of freedom)
    if a > 1:
        terms.append((b * np.var(cells.mean(axis=1), ddof=1), a - 1))
    if b > 1:
        terms.append((a * np.var(cells.mean(axis=0), ddof=1), b - 1))
    if not terms:  # one cell: a value without an interval, which no verdict function can separate
        return _no_interval(cells)
    total = sum(ms for ms, _ in terms)
    se = float(np.sqrt(total / (a * b)))
    df = float(total ** 2 / sum(ms ** 2 / d for ms, d in terms)) if total > 0 else float(min(d for _, d in terms))
    half = float(stats.t.ppf(0.5 + level / 2, df) * se)
    t = mean / se if se > 0 else (np.inf if mean != 0 else 0.0)
    p = float(2 * stats.t.sf(abs(t), df)) if np.isfinite(t) else 0.0
    per_seed = cells.mean(axis=0)
    return {"mean": mean, "low": mean - half, "high": mean + half, "se": se, "df": df, "p": p,
            "units": int(a), "seeds": int(b), "per_seed": [float(v) for v in per_seed],
            "conditional": a == 1}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down adjustment; returns the adjusted p and the rejection per key."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out, still = len(order), 0.0, {}, True
    for rank, key in enumerate(order):
        adjusted = min(1.0, max(running, (m - rank) * pvalues[key]))
        running = adjusted
        still = still and pvalues[key] <= alpha / (m - rank)
        out[key] = {"p": pvalues[key], "p_holm": adjusted, "reject": bool(still)}
    return out


# --------------------------------------------------------------------------- verdicts

def compare_verdict(iv: dict, higher_is_better: bool) -> str:
    """Rule 3/4 verdict on a paired difference (arm minus reference)."""
    sign = 1 if higher_is_better else -1
    lo, hi = sorted((sign * iv["low"], sign * iv["high"]))
    seeds = [sign * v for v in iv["per_seed"]]
    if lo > 0:
        return "better" if all(v > 0 for v in seeds) else "inconsistent across seeds"
    if hi < 0:
        return "worse" if all(v < 0 for v in seeds) else "inconsistent across seeds"
    return "not separated"


def accuracy_verdict(iv: dict, margin: float = ACCURACY_MARGIN) -> str:
    """Rule 2 verdict on the log ratio of force RMSE (arm over reference)."""
    cut = np.log(margin)
    if iv["high"] <= cut:
        return "comparable" if all(v <= cut for v in iv["per_seed"]) else "inconsistent across seeds"
    if iv["low"] > cut:
        return "worse" if all(v > cut for v in iv["per_seed"]) else "inconsistent across seeds"
    return "inconclusive"


def above_verdict(iv: dict, threshold: float, yes: str, no: str) -> str:
    """Single-arm check that the whole interval lies above a threshold (rules 3 and 5)."""
    if iv["low"] > threshold:
        return yes if all(v > threshold for v in iv["per_seed"]) else "inconsistent across seeds"
    return no


# --------------------------------------------------------------------------- data

def evaluation_dirs(run: Path) -> list[Path]:
    """``<run>/evaluation``, or the one of every arm group of the run (``run_shift_ladder.sh``)."""
    own = Path(run) / "evaluation"
    if (own / "metrics.json").is_file():
        return [own]
    groups = sorted(p.parent for p in Path(run).glob("*/evaluation/metrics.json"))
    if not groups:
        raise ValueError(f"{run}: no evaluation/metrics.json, in the run or in its arm groups")
    return groups


def load_runs(run_dirs: list[Path]) -> tuple[dict, dict]:
    """Set roles (identical in every run) and {arm: {set: [per-seed arrays]}}."""
    roles = None
    data: dict[str, dict[str, list[dict]]] = {}
    frames: dict[str, tuple] = {}  # the frames of each set, identical for every arm and seed set (rule 1)
    for run in run_dirs:
        run_roles: dict[str, str] = {}
        arms: dict[str, Path] = {}
        for ev in evaluation_dirs(run):
            report = json.loads((ev / "metrics.json").read_text())
            for arm, entry in report["arms"].items():
                for name, row in entry["sets"].items():
                    if run_roles.setdefault(name, row["role"]) != row["role"]:
                        raise ValueError(f"{run}: set {name} has two roles")
                if "variant_of" in entry:  # subsets are rebuilt here from member_err; the warm-up is not pooled
                    continue
                if arm in arms:
                    raise ValueError(f"{run}: arm {arm} appears in two arm groups")
                arms[arm] = ev / arm
        if roles is None:
            roles = run_roles
        elif run_roles != roles:
            raise ValueError(f"{run}: set roles differ from the first run")
        for arm, folder in arms.items():
            for name in run_roles:
                path = folder / f"{name}.npz"
                if not path.is_file():
                    continue
                with np.load(path, allow_pickle=False) as z:
                    keys = [k for k in ("err", "sigma", "frame", "run", "scf_step", "member_err") if k in z.files]
                    d = {k: z[k] for k in keys}
                seen = frames.setdefault(name, (d["run"], d["scf_step"], path))
                if not (np.array_equal(seen[0], d["run"]) and np.array_equal(seen[1], d["scf_step"])):
                    raise ValueError(f"{path}: not the frames of {seen[2]} (ADR-0009 rule 1)")
                data.setdefault(arm, {}).setdefault(name, []).append(d)
    n = len(run_dirs)
    for arm, sets in data.items():
        for name, seeds in sets.items():
            if len(seeds) != n:
                raise ValueError(f"{arm}/{name}: found in {len(seeds)} of {n} runs")
    return roles or {}, data


def member_count(arm: str, arm_sets: dict) -> int | None:
    """Members of an ensemble, the same in every set and seed set; None for an arm without members."""
    counts = {len(d["member_err"]) if "member_err" in d else None for seeds in arm_sets.values() for d in seeds}
    if len(counts) != 1:
        raise ValueError(f"{arm}: the number of members differs between sets or seed sets ({counts})")
    return counts.pop()


def check_family(data: dict, primary: bool) -> None:
    """Refuse a family that is not the one ADR-0009 registered (note of 2026-12-11).

    The sizes are checked always. ``primary`` (ID test replicas at the primary
    rung) also needs every arm of the family and the three seed sets of rule 7.
    """
    problems = []
    sizes = {COMMITTEE: COMMITTEE_MEMBERS, **{arm: FAMILY_MEMBERS for arm in FAMILY_ENSEMBLES}}
    for arm, want in sizes.items():
        if arm not in data:
            if primary or arm == COMMITTEE:
                problems.append(f"{arm} is missing")
            continue
        got = member_count(arm, data[arm])
        if got != want:
            problems.append(f"{arm} has {got or 'no saved'} members, not {want}")
    if primary:
        if "llpr" not in data:
            problems.append("llpr is missing")
        seeds = len(next(iter(next(iter(data.values())).values())))
        if seeds != SEED_SETS:
            problems.append(f"{seeds} seed sets, not {SEED_SETS}")
    if problems:
        raise ValueError("the analysis of ADR-0009 (2026-12-11) is refused: " + "; ".join(problems)
                         + f". Pass --reference {COMMITTEE} for a pipeline check without verdicts.")


def time_blocks(scf_step: np.ndarray, block_steps: int) -> np.ndarray:
    """Block number of each frame, counted from the first frame; no block is shorter than ``block_steps``.

    ADR-0009 asks for blocks of at least the force-envelope lag, so the steps
    left over after the last full block join it.
    """
    step = np.asarray(scf_step) - np.min(scf_step)
    distinct = np.unique(step)
    span = distinct[-1] + (np.diff(distinct).min() if len(distinct) > 1 else 0)
    return np.minimum(step // block_steps, max(span // block_steps - 1, 0)).astype(int)


def data_units(d: dict, block_steps: int | None) -> np.ndarray:
    """Per-frame data-unit labels: replicas if the set has several runs, else time blocks."""
    runs = d["run"].astype(str)
    if len(set(runs)) > 1:
        return np.unique(runs, return_inverse=True)[1]
    if block_steps:
        return time_blocks(d["scf_step"], block_steps)
    return np.zeros(len(runs), dtype=int)


def data_unit_groups(d: dict, block_steps: int | None) -> list[np.ndarray]:
    """Frame indices of each data unit; one unit of all frames when there are fewer than ``MIN_UNITS``."""
    units = data_units(d, block_steps)
    labels = np.unique(units)
    if len(labels) < MIN_UNITS:
        return [np.arange(len(units))]
    return [np.flatnonzero(units == u) for u in labels]


def atoms_of(frame: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the atoms of some frames, and their frame numbers counted from 0."""
    number = np.full(int(frame.max()) + 1, -1)
    number[frames] = np.arange(len(frames))
    keep = np.flatnonzero(number[frame] >= 0)
    return keep, number[frame[keep]]


def cell_metrics(e: np.ndarray, s: np.ndarray, f: np.ndarray, alpha: float, q: float, rmse_cal: float) -> dict:
    """The metrics of one cell.

    Two members can agree to the last float32 digit on a component, which makes
    its sigma 0. The metrics in ``uq_metrics`` floor sigma at
    ``uq_metrics.SIGMA_FLOOR`` wherever they divide by it, so such a component
    gives a large but finite NLL and alpha. NaN and inf still pass through the
    floor, and a non-finite alpha still makes the metrics that rest on it NaN.
    """
    row = {"force_rmse": float(np.sqrt(np.mean(e ** 2)))}
    if np.isnan(s).all():
        return row
    if not np.isfinite(alpha):
        alpha = np.nan
    fe, fs = um.per_frame(e, s, f)
    ae, an = um.per_atom(e, s)
    row.update({"rho_frame": um.spearman(fe, fs), "rho_atom": um.spearman(ae, an),
                "miscal_cal": um.miscalibration_area(e, alpha * s) if np.isfinite(alpha) else np.nan,
                "nll_cal": um.gaussian_nll(e, alpha * s),
                "nll_cal_minus_const": um.gaussian_nll(e, alpha * s) - um.gaussian_nll(e, np.full_like(s, rmse_cal)),
                "coverage_1sigma_cal": um.coverage(e, alpha * s, 1.0) if np.isfinite(alpha) else np.nan,
                "coverage_2sigma_cal": um.coverage(e, alpha * s, 2.0) if np.isfinite(alpha) else np.nan,
                "conformal_coverage": um.coverage(e, s, q)})
    return row


def calibration_constants(e: np.ndarray, s: np.ndarray) -> tuple[float, float, float]:
    """alpha, the conformal multiplier and the force RMSE of one prediction of the calibration set."""
    rmse = float(np.sqrt(np.mean(e ** 2)))
    if np.isnan(s).all():
        return 1.0, 1.0, rmse
    return um.nll_scale(e, s), um.conformal_multiplier(e, s, CONFORMAL_TARGET), rmse


def trajectories(d: dict, where: str) -> list[np.ndarray]:
    """Frame indices of each trajectory, in time order; refuses frames that are not evenly spaced."""
    runs, steps = d["run"].astype(str), np.asarray(d["scf_step"])
    out = []
    for run in np.unique(runs):
        idx = np.flatnonzero(runs == run)
        idx = idx[np.argsort(steps[idx], kind="stable")]
        gaps = np.unique(np.diff(steps[idx]))
        if len(gaps) > 1 or (len(gaps) == 1 and gaps[0] <= 0):
            raise ValueError(f"{where}, run {run!r}: frames are not evenly spaced in scf_step (gaps "
                             f"{gaps[:5].tolist()}), so their autocorrelation time is not defined")
        out.append(idx)
    return out


def score_arm(arm: str, arm_sets: dict, eval_sets: list[str], cal: str | None, block_steps: dict[str, int],
              k: int | None = None) -> dict:
    """Cells of one arm, or of its k-member subsets, on every evaluation set it covers.

    Returns ``{set: {"cells", "sigma", "diagnostics"}}``: ``cells[metric]`` has
    shape (data units, seed sets); ``sigma[seed][subset]`` is the per-frame RMS
    sigma (None without an uncertainty); ``diagnostics[key]`` has shape
    (trajectories, seed sets). With ``k``, each subset is predicted,
    calibrated (per seed set) and scored on its own, and every value is the
    mean over the subsets (``log_rmse`` is the log of their mean force RMSE).
    """
    if cal is not None and cal not in arm_sets:
        raise ValueError(f"{arm} was not evaluated on the calibration set {cal}")
    names = [n for n in eval_sets if n in arm_sets]
    combos = [None] if k is None else ue.member_subsets(member_count(arm, arm_sets), k)
    n_seeds = len(next(iter(arm_sets.values())))

    def predict(name: str, seed: int, combo) -> tuple[np.ndarray, np.ndarray]:
        d = arm_sets[name][seed]
        if combo is None:
            return d["err"], d["sigma"]
        return ue.subset_prediction(d["member_err"], combo)

    out, plan = {}, {}
    for name in names:
        first = arm_sets[name][0]
        groups = data_unit_groups(first, block_steps.get(name))
        runs = trajectories(first, name)
        plan[name] = ([atoms_of(first["frame"], g) for g in groups], runs)
        out[name] = {"cells": {}, "sigma": [[] for _ in range(n_seeds)], "diagnostics": {}}

    def put(table: dict, key: str, rows: int, i: int, seed: int, c: int, value: float) -> None:
        table.setdefault(key, np.full((rows, n_seeds, len(combos)), np.nan))[i, seed, c] = value

    def constants_of(seed: int, combo) -> tuple[float, float, float]:
        if cal is None:
            return 1.0, 1.0, np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            return calibration_constants(*predict(cal, seed, combo))

    for seed in range(n_seeds):
        for c, combo in enumerate(combos):
            constants = constants_of(seed, combo)
            for name in names:
                e, s = predict(name, seed, combo)
                frame, (units, runs), res = arm_sets[name][seed]["frame"], plan[name], out[name]
                for i, (atoms, renumbered) in enumerate(units):
                    with np.errstate(divide="ignore", invalid="ignore"):  # a zero sigma: see cell_metrics
                        row = cell_metrics(e[atoms], s[atoms], renumbered, *constants)
                    for key, v in row.items():
                        put(res["cells"], key, len(units), i, seed, c, v)
                frame_rmse, frame_sigma = um.per_frame(e, s, frame)
                has_sigma = not np.isnan(s).all()
                res["sigma"][seed].append(frame_sigma if has_sigma else None)
                for i, idx in enumerate(runs):
                    row = {**um.error_spread(frame_rmse[idx]), "n_eff": um.effective_frames(frame_rmse[idx])}
                    if has_sigma:
                        row["n_eff_sigma"] = um.effective_frames(frame_sigma[idx])
                    for key, v in row.items():
                        put(res["diagnostics"], key, len(runs), i, seed, c, v)
    for res in out.values():
        for table in ("cells", "diagnostics"):
            res[table] = {key: v.mean(axis=2) for key, v in res[table].items()}
        res["cells"]["log_rmse"] = np.log(res["cells"].pop("force_rmse"))  # the mean RMSE of the subsets, as uq_evaluate
    return out


def auroc_cells(id_sigma: list, out_sigma: list, id_groups: list[np.ndarray],
                out_groups: list[np.ndarray]) -> np.ndarray:
    """(ID groups x shift groups, seed sets) grid of the AUROC of per-frame sigma, mean over the subsets."""
    return np.array([[np.mean([um.auroc(a[i], b[o]) for a, b in zip(seed_id, seed_out)])
                      for seed_id, seed_out in zip(id_sigma, out_sigma)]
                     for i in id_groups for o in out_groups])


# --------------------------------------------------------------------------- report

def infer(roles: dict, data: dict, block_steps: dict[str, int] | None = None, *,
          reference: str = REFERENCE_ARM, labels: int = PRIMARY_LABELS) -> dict:
    """The ADR-0009 report of one label rung. ``reference=COMMITTEE`` is a pipeline check, without verdicts."""
    if reference not in (REFERENCE_ARM, COMMITTEE):
        raise ValueError(f"the reference is {REFERENCE_ARM!r}, or {COMMITTEE!r} for a pipeline check")
    if COMMITTEE not in data:
        raise ValueError(f"reference arm {COMMITTEE!r} is missing")
    block_steps = block_steps or {}
    if DRIFTING_SETS & set(block_steps):
        raise ValueError(f"{sorted(DRIFTING_SETS & set(block_steps))} drifts: its time blocks are not data units "
                         "(ADR-0009, note of 2026-12-17)")
    cal = next((n for n, r in roles.items() if r == "calibration"), None)
    id_test = next((n for n, r in roles.items() if r == "test"), None)
    has_test, note = id_test is not None, "replica test set"
    if id_test is None and "test_timeblock" in roles:
        id_test, note = "test_timeblock", "time-block holdout: pipeline check only (ADR-0009 rule 10)"
    pipeline_check = reference == COMMITTEE or not has_test
    primary = not pipeline_check and labels == PRIMARY_LABELS
    if reference == REFERENCE_ARM:
        check_family(data, primary)
    eval_sets = [n for n, r in roles.items() if r not in ("calibration", "train", "monitor")]

    scored, exploratory = {}, {}
    for arm, sets in data.items():
        members = member_count(arm, sets) or 1
        for k in (None, *ue.subset_sizes(members)):
            name = arm if k is None else ue.variant_name(arm, k)
            scored[name] = score_arm(arm, sets, eval_sets, cal, block_steps, k)
            exploratory[name] = name != reference and name not in (*UNCERTAINTY_ARMS, *ACCURACY_CONTROLS)
    scored = {reference: scored.pop(reference), **scored}  # the reference comes first in the report

    def judged(arm: str, name: str) -> bool:
        """Whether this arm gets verdicts on this set: none on test_timeblock (rule 10)."""
        return not (pipeline_check or exploratory[arm] or roles[name] == "test_timeblock")

    def pooled(arm: str, name: str, key: str, cells: np.ndarray) -> dict:
        """The interval; a metric undefined in some cell has none, and is an error where a verdict is due."""
        if np.isfinite(cells).all():
            return two_way_interval(cells)
        if judged(arm, name):
            raise ValueError(f"{arm} on {name}: {key} is not finite in every cell")
        return {**_no_interval(np.full_like(cells, np.nan)), "undefined_cells": int((~np.isfinite(cells)).sum())}

    report: dict = {"calibration_set": cal, "id_test": id_test, "id_test_note": note,
                    "rules": "assets/research/decisions/ADR-0009-design-c-decision-rules.md",
                    "calibrated": cal is not None, "reference_arm": reference, "pipeline_check": pipeline_check,
                    "labels": labels,
                    "cost_note": f"rule 6 is not computed here; its reference is {reference} too"
                                 + (f": the GPU-hours of {FAMILY_MEMBERS} of the {COMMITTEE_MEMBERS} committee "
                                    "members, and the accuracy and ranking verdicts of this report"
                                    if reference == REFERENCE_ARM else " (pipeline check)"),
                    "sets": {}, "primary": {}, "leakage": {}}
    primary_p = {}
    for name in eval_sets:
        if name not in scored[reference]:
            continue
        ref = scored[reference][name]["cells"]
        first = data[COMMITTEE][name][0]
        set_out = {"units": len(ref["log_rmse"]), "role": roles[name],
                   "exploratory": not primary or name != id_test, "arms": {}}
        for arm, results in scored.items():
            if name not in results:
                continue
            g = results[name]["cells"]
            row: dict = {"exploratory": exploratory[arm], "force_rmse": float(np.exp(g["log_rmse"]).mean())}
            if arm != reference:
                iv = two_way_interval(g["log_rmse"] - ref["log_rmse"])
                row["rmse_ratio"] = {"mean": float(np.exp(iv["mean"])), "low": float(np.exp(iv["low"])),
                                     "high": float(np.exp(iv["high"]))}
                if judged(arm, name):
                    row["rmse_ratio"]["verdict"] = accuracy_verdict(iv)
            if "rho_frame" in g:
                for key in ("rho_frame", "rho_atom", "miscal_cal", "nll_cal", "conformal_coverage",
                            "coverage_1sigma_cal", "coverage_2sigma_cal"):
                    row[key] = pooled(arm, name, key, g[key])
                if judged(arm, name):
                    row["rho_frame"]["verdict"] = above_verdict(row["rho_frame"], 0.0, "ranks errors", "not shown")
                if cal is not None:
                    gap = pooled(arm, name, "nll_cal_minus_const", g["nll_cal_minus_const"])
                    in_band = CONFORMAL_BAND[0] <= row["conformal_coverage"]["mean"] <= CONFORMAL_BAND[1]
                    if judged(arm, name) and name == id_test:  # rule 4 gives calibration no verdict under shift
                        row["usable_error_bar"] = bool(gap["high"] < 0 and in_band)
                    row["nll_minus_constant_sigma"] = gap
                if arm != reference:
                    for key, better_high in (("rho_frame", True), ("rho_atom", True), ("miscal_cal", False)):
                        iv = pooled(arm, name, f"delta_{key}", g[key] - ref[key])
                        if judged(arm, name) and (key != "miscal_cal" or name == id_test):
                            iv["verdict"] = compare_verdict(iv, better_high)
                        row[f"delta_{key}"] = iv
                        if primary and name == id_test and arm in UNCERTAINTY_ARMS \
                                and key in ("rho_frame", "miscal_cal"):
                            primary_p[f"{arm}:{key}"] = iv["p"]
            row["diagnostics"] = {
                "exploratory": True, "trajectories": len(trajectories(first, name)),
                **{key: {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
                   for key, v in results[name]["diagnostics"].items()}}
            set_out["arms"][arm] = row
        report["sets"][name] = set_out
    # Rule 5: AUROC of per-frame sigma, ID test replica (cell) against the whole shift set.
    if id_test is not None and id_test in data[COMMITTEE]:
        units0 = data_units(data[COMMITTEE][id_test][0], None)
        id_groups = [np.flatnonzero(units0 == u) for u in np.unique(units0)]
        for arm, results in scored.items():
            if id_test not in results or results[id_test]["sigma"][0][0] is None:
                continue
            id_sigma = results[id_test]["sigma"]
            for name in report["sets"]:
                if name == id_test or name not in results or roles[name] == "test_timeblock":
                    continue
                first, out_sigma = data[arm.split("@")[0]][name][0], results[name]["sigma"]
                row = report["sets"][name]["arms"][arm]
                iv = two_way_interval(auroc_cells(id_sigma, out_sigma, id_groups, [np.arange(len(first["run"]))]))
                if judged(arm, name):
                    iv["verdict"] = above_verdict(iv, 0.5, "detects the shift", "not shown")
                iv["conditional_on_shift_trajectory"] = True
                row["auroc_vs_id"] = iv
                shift_units = data_units(first, None)
                if shift_units.max() > 0:  # several shift replicas: also one cell per shift replica, no verdict
                    groups = [np.flatnonzero(shift_units == u) for u in np.unique(shift_units)]
                    row["auroc_vs_id_by_shift_replica"] = two_way_interval(
                        auroc_cells(id_sigma, out_sigma, [np.arange(len(units0))], groups))
    # Rule 10: leakage, the same metric on test_timeblock minus the ID test, per seed set.
    if has_test and "test_timeblock" in roles:
        for arm, results in scored.items():
            if id_test not in results or "test_timeblock" not in results:
                continue
            g_id, g_tb = results[id_test]["cells"], results["test_timeblock"]["cells"]
            report["leakage"][arm] = {
                key: pooled(arm, "test_timeblock", key, (g_tb[key].mean(axis=0) - g_id[key].mean(axis=0))[None, :])
                for key in ("log_rmse", "rho_frame", "miscal_cal") if key in g_id and key in g_tb}
    # Rule 9: Holm on the primary family; a primary better/worse verdict also needs Holm.
    if primary and len(primary_p) != 2 * len(UNCERTAINTY_ARMS):
        raise ValueError(f"the primary family has {sorted(primary_p)}, not its {2 * len(UNCERTAINTY_ARMS)} "
                         "comparisons: an arm was not evaluated on the ID test")
    if primary_p:
        adjusted = holm(primary_p)
        for key, res in adjusted.items():
            arm, metric = key.split(":")
            iv = report["sets"][id_test]["arms"][arm][f"delta_{metric}"]
            iv["p_holm"] = res["p_holm"]
            if not res["reject"] and iv["verdict"] in ("better", "worse"):
                iv["verdict"] = "not separated after Holm"
            report["primary"][key] = {"verdict": iv["verdict"], "p": res["p"], "p_holm": res["p_holm"]}
    return report


TABLE_INTERVALS = ("rmse_ratio", "rho_frame", "miscal_cal")
TABLE_COLUMNS = ("set", "role", "arm", "reference_arm", "force_rmse_meV_per_A",
                 *(f"{key}{end}" for key in TABLE_INTERVALS for end in ("", "_low", "_high")),
                 "conformal_coverage", "err_cv", "n_eff", "verdict_accuracy", "verdict_ranks_errors",
                 "verdict_rho_vs_reference", "verdict_miscal_vs_reference", "usable_error_bar",
                 "exploratory", "pipeline_check")


def table_rows(report: dict) -> list[dict]:
    """One row per (set, arm): accuracy beside uncertainty quality. Empty where a value does not exist.

    The miscalibration area and the conformal coverage are left empty without a
    calibration set. ``exploratory`` is true for every row outside the ID test
    and for every exploratory arm.
    """
    rows = []
    for name, entry in report["sets"].items():
        for arm, r in entry["arms"].items():
            row = {"set": name, "role": entry["role"], "arm": arm, "reference_arm": report["reference_arm"],
                   "force_rmse_meV_per_A": 1000 * r["force_rmse"],
                   "err_cv": r["diagnostics"]["err_cv"]["mean"], "n_eff": r["diagnostics"]["n_eff"]["mean"],
                   "verdict_accuracy": r.get("rmse_ratio", {}).get("verdict"),
                   "verdict_ranks_errors": r.get("rho_frame", {}).get("verdict"),
                   "verdict_rho_vs_reference": r.get("delta_rho_frame", {}).get("verdict"),
                   "verdict_miscal_vs_reference": r.get("delta_miscal_cal", {}).get("verdict"),
                   "usable_error_bar": r.get("usable_error_bar"),
                   "exploratory": entry["exploratory"] or r["exploratory"],
                   "pipeline_check": report["pipeline_check"]}
            for key in TABLE_INTERVALS:
                if key in r and (key != "miscal_cal" or report["calibrated"]):
                    row.update({key: r[key]["mean"], f"{key}_low": r[key]["low"], f"{key}_high": r[key]["high"]})
            if "conformal_coverage" in r and report["calibrated"]:
                row["conformal_coverage"] = r["conformal_coverage"]["mean"]
            rows.append(row)
    return rows


def write_table(report: dict, path: Path) -> None:
    def cell(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        return f"{v:.6g}" if isinstance(v, float) else v

    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows({k: cell(row.get(k)) for k in TABLE_COLUMNS} for row in table_rows(report))


def json_ready(value):
    """The report with non-finite numbers as null, so the file is valid JSON."""
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", type=Path, required=True, help="one run directory per seed set")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, help="also write one CSV row per set and arm")
    ap.add_argument("--reference", choices=(REFERENCE_ARM, COMMITTEE), default=REFERENCE_ARM,
                    help=f"{COMMITTEE}: the full committee of any size, as a pipeline check without verdicts")
    ap.add_argument("--labels", type=int, default=PRIMARY_LABELS,
                    help=f"label rung of the runs; the primary family exists only at {PRIMARY_LABELS}")
    ap.add_argument("--block-steps", action="append", default=[], metavar="SET=STEPS",
                    help="time-block length for a single-trajectory set (at least its force-envelope lag)")
    args = ap.parse_args()
    blocks = {k: int(v) for k, v in (item.split("=", 1) for item in args.block_steps)}
    roles, data = load_runs(args.runs)
    try:
        report = infer(roles, data, blocks, reference=args.reference, labels=args.labels)
    except ValueError as exc:
        raise SystemExit(f"uq_inference: {exc}") from exc
    args.out.write_text(json.dumps(json_ready(report), indent=2, allow_nan=False))
    if args.table:
        write_table(report, args.table)
    if report["pipeline_check"]:
        print(f"pipeline check (reference {report['reference_arm']}; {report['id_test_note']}): no verdicts")
    for key, res in report["primary"].items():
        print(f"{key:28s} {res['verdict']:28s} p={res['p']:.3g} Holm p={res['p_holm']:.3g}")


if __name__ == "__main__":
    main()
