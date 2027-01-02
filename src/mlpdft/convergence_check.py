"""Convergence check of design-C training runs (ADR-0009, rule 1).

Every arm trains a fixed budget under a cosine learning-rate decay, and the
last epoch is the model (ADR-0004). The check asks whether that budget, rather
than the method, limits an arm. It reads only what a run already writes, so it
runs after training, on the GPU host or on a downloaded run directory:

* MACE trainings (committee members, from-scratch members of committee-scratch,
  MHC, probe, snapshot run):
  ``<model>/results/*_train.txt``, one JSON line per optimiser step (mode
  ``opt``), averaged here per epoch;
* the shallow ensemble: ``shallow_nll_train.jsonl``, one line per epoch;
* the snapshot members' force RMSE on the in-distribution reference set, from
  ``evaluation/metrics.json`` when the evaluation has run.

A training loss can keep falling because the model memorises the training
frames, so a falling loss is only a screen. In the exp-02 snapshot run (cosine
cycles of 50 epochs) the loss fell 14 % and 30 % over the last quarter of a
cycle. The rules, fixed before any design-C result:

1. **Screen, every trained model** (for the snapshot run, its last cycle).
   With E epochs and q = max(1, E // 4), the mean training loss of the third quarter (epochs E - 2q .. E - q - 1) may
   exceed that of the last quarter by at most 10 % of the latter. For the
   shallow ensemble, on its NLL phase, the mean NLL may fall by at most 0.05
   nats per force component: for a calibrated model, half the log of the same
   10 % ratio of mean squares. Its MSE warm-up gets the 10 % rule as well
   (added 2026-12-03, after the follow-up node's heads were still improving
   by ~19 % over the last 10 warm-up epochs while the NLL phase passed).
   With ``--shallow-warmup-trainer mace`` the warm-up is its own MACE run
   (``shallow_nll_warmup``) and gets the same 10 % screen as any MACE
   fine-tune.
2. **Snapshot members, on held-out frames** (amended 2026-12-19, ADR-0009
   note of that date). A least-squares line is fitted to the kept members'
   force RMSE on the in-distribution reference set against their cycle index;
   its slope, relative to the members' mean RMSE, may fall by at most 3 % per
   cycle. A steeper fall means the convergence trend of exp-02 survived the
   burn-in, and the run is repeated with one more burn-in cycle. The rule
   first compared only the last two members, with a 5 % limit; two runs of
   the same node and seed then showed that one member's RMSE varies by up to
   5.6 % between identical runs on the GPU, so that test sat at noise level.
   The fall between the last two members is still reported.
3. **Control, for an arm that fails the screen.** One control per arm and
   rung, in seed set 1: the arm is retrained with twice the epochs (for the
   committee, only its first member). It fails only if the control's force
   RMSE on the in-distribution reference set is more than 5 % below the
   original's (for the committee, that member's). The doubled budget then
   replaces the original for that arm and rung in every seed set, and the
   paper reports it. exp-02's committee members fell 11-44 % over their last
   quarter, so the committee is expected to need this control.

4. **Training error, every full fine-tune** (added 2027-01-01, before any
   node trained with the corrected recipe; ADR-0009 note of that date). Until
   then a weight penalty that outweighed the loss had raised the training error
   of every full fine-tune, and rules 1 to 3 passed it. Two conditions, both on
   the mean training loss per epoch: the last epoch may lie at most 10 % above
   the lowest one; and, where the run sets ``uq_compare --train-rmse-limit``,
   the training force RMSE at the end, sqrt(2 loss / force weight), must not
   exceed that limit. The nodes set it 5 % above the error of the frozen body
   with a solved last layer on the same frames. With ``--enforce`` a failure
   gives exit status 3.

``screen_passed`` false therefore means "run the control", not "invalid";
``training_passed`` false means that the recipe does not fit its own data.
The numbers count the checks of this module, all of them part of rule 1 of
ADR-0009; the record calls the fourth the training check.

The rule-3 verdict (``--control``) compares the control's member with the
original's first member on the in-distribution reference set that
``mlpdft.uq_evaluate`` names in ``metrics.json`` (``id_reference_set``, the set
rule 2 uses: the calibration replicas, never the test replicas, or
``test_timeblock`` until the replicas exist; ADR-0009 note 2026-12-19), reading each from ``diversity.member_rmse[0]``. A committee's control is
trained with ``uq_compare --first-member-only``, so its one member is the
original's first (the same seed, bootstrap draw and name); the two runs must
name the same reference set and, where their ``arms_manifest.json`` is found,
the same member. The control fails when its RMSE is more than 5 % below the
original's: relative change (control - original) / original < -0.05.

Usage
-----
    python -m mlpdft.convergence_check --run-dir <uq_compare run or its parent> [--json out.json]
    python -m mlpdft.convergence_check --control <control run dir or metrics.json> \\
        --original <original run dir or metrics.json> --arm <arm> [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LOSS_FALL_MAX = 0.10       # rule 1, squared-error losses: relative fall, third to last quarter
NLL_FALL_MAX = 0.05        # rule 1, shallow ensemble: nats per force component
MEMBER_SLOPE_MAX = 0.03    # rule 2 (amended 2026-12-19): fitted fall of the kept members' held-out
                           # force RMSE per cycle, relative to their mean
CONTROL_GAIN_MAX = 0.05    # rule 3: held-out gain allowed from doubling the budget
LOSS_RISE_MAX = 0.10       # rule 4: last epoch's training loss above the lowest epoch's
TRAINING_FAILED = 3        # exit status with --enforce when a full fine-tune fails rule 4
SNAPSHOT_ARM = "snapshots"  # arm name in metrics.json; its model directory is warm_snapshots


def mace_epoch_losses(path: Path) -> np.ndarray:
    """Mean training loss of each epoch, from a MACE ``*_train.txt`` metrics log."""
    losses: dict[int, list[float]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("mode") == "opt" and record.get("loss") is not None:
            losses[int(record["epoch"])].append(float(record["loss"]))
    if not losses:
        raise ValueError(f"no training-loss entries in {path}")
    epochs = sorted(losses)
    return np.array([np.mean(losses[e]) for e in epochs])


def shallow_epoch_losses(path: Path, phase: str = "nll") -> np.ndarray:
    """Training loss of each epoch of one phase of the shallow ensemble ("mse" warm-up or "nll")."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    losses = [float(r["train_loss"]) for r in records if r.get("phase") == phase]
    if not losses and phase == "nll":
        raise ValueError(f"no NLL-phase epochs in {path}")
    return np.array(losses)


def quarter_fall(losses: np.ndarray, relative: bool = True) -> dict:
    """Fall of the mean loss from the third to the last quarter of the epochs."""
    losses = np.asarray(losses, dtype=float)
    n = len(losses)
    if n < 2:
        return {"epochs": n, "quarter": 0, "third": None, "last": None, "fall": None}
    q = max(1, n // 4)
    third, last = float(losses[n - 2 * q:n - q].mean()), float(losses[n - q:].mean())
    fall = (third - last) / abs(last) if relative else third - last
    return {"epochs": n, "quarter": q, "third": third, "last": last, "fall": float(fall)}


def training_check(losses: np.ndarray, forces_weight: float = 1.0, rmse_limit: float | None = None) -> dict:
    """Rule 4 on the epoch means of MACE's training loss; ``rmse_limit`` in eV/A.

    At errors below the Huber threshold (10 meV/A) the loss is half the mean
    squared force error plus a small energy term, so the RMSE given here is an
    upper bound, about 1 % above the directly evaluated one.
    """
    losses = np.asarray(losses, dtype=float)
    rise = float(losses[-1] / losses.min() - 1.0)
    rmse = float(np.sqrt(2.0 * losses[-1] / forces_weight))
    passed = rise <= LOSS_RISE_MAX and (rmse_limit is None or rmse <= rmse_limit)
    return {"loss_rise": rise, "loss_rise_limit": LOSS_RISE_MAX, "train_force_rmse": rmse,
            "train_force_rmse_limit": rmse_limit, "passed": bool(passed)}


def training_check_text(check: dict) -> str:
    """One line for the log."""
    limit = check["train_force_rmse_limit"]
    return (f"training force RMSE {1000 * check['train_force_rmse']:.3f} meV/A "
            + (f"(limit {1000 * limit:.3f}), " if limit is not None else "(no limit set), ")
            + f"last epoch {100 * check['loss_rise']:+.1f} % above the lowest loss "
            f"(limit {100 * check['loss_rise_limit']:.0f} %): {'pass' if check['passed'] else 'FAIL'}")


def snapshot_member_trend(metrics: dict) -> dict | None:
    """Rule 2: trend of the snapshot members' held-out force RMSE, or None if not evaluated.

    ``fall_per_cycle`` is minus the least-squares slope of member RMSE against
    cycle index, divided by the members' mean RMSE; positive means later
    members are better. ``last_pair_fall`` is the old two-member measure,
    (previous - last) / last, kept as a description only.
    """
    reference = metrics.get("id_reference_set")
    arm = metrics.get("arms", {}).get(SNAPSHOT_ARM)
    if reference is None or arm is None:
        return None
    member_rmse = arm.get("sets", {}).get(reference, {}).get("diversity", {}).get("member_rmse")
    if not member_rmse or len(member_rmse) < 2:
        return None
    rmse = np.asarray(member_rmse, dtype=float)
    slope = float(np.polyfit(np.arange(rmse.size), rmse, 1)[0])
    fall_per_cycle = -slope / float(rmse.mean())
    last_pair_fall = float((rmse[-2] - rmse[-1]) / rmse[-1])
    return {"set": reference, "member_rmse": rmse.tolist(),
            "fall_per_cycle": fall_per_cycle, "limit": MEMBER_SLOPE_MAX,
            "last_pair_fall": last_pair_fall, "passed": fall_per_cycle <= MEMBER_SLOPE_MAX}


def check_run(run_root: Path) -> dict:
    """Apply rules 1, 2 and 4 to one ``uq_compare`` run directory."""
    manifest = json.loads((run_root / "experiment_manifest.json").read_text(encoding="utf-8"))
    rmse_limit = manifest.get("train_rmse_limit_eV_per_A")
    cycles = {r["name"]: int(r["cycle_epochs"]) for r in manifest.get("runs", [])
              if r.get("arm") == "snapshots" and r.get("cycle_epochs")}
    models: dict[str, dict] = {}
    for log in sorted(run_root.glob("*/results/*_train.txt")):
        name = log.parent.parent.name
        losses = all_losses = mace_epoch_losses(log)
        if name in cycles:  # cosine restarts: screen the last cycle only
            losses = losses[-cycles[name]:]
        result = quarter_fall(losses)
        result.update({"log": str(log.relative_to(run_root)), "loss": "MACE training loss",
                       "limit": LOSS_FALL_MAX})
        if name in cycles:
            result["note"] = f"last cycle of {cycles[name]} epochs"
        result["screen_passed"] = result["fall"] is not None and result["fall"] <= LOSS_FALL_MAX
        config_path = log.parent.parent / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else None
        if config is not None and config.get("freeze") is None:  # the whole model was trained: rule 4
            result["training"] = training_check(all_losses, config.get("forces_weight") or 1.0, rmse_limit)
        models[name] = result
    for log in sorted(run_root.glob("*/shallow_nll_train.jsonl")):
        name = log.parent.name
        result = quarter_fall(shallow_epoch_losses(log), relative=False)
        result.update({"log": str(log.relative_to(run_root)), "loss": "Gaussian NLL per component",
                       "limit": NLL_FALL_MAX})
        result["screen_passed"] = result["fall"] is not None and result["fall"] <= NLL_FALL_MAX
        warmup = shallow_epoch_losses(log, "mse")
        if len(warmup):
            w = quarter_fall(warmup)
            w.update({"loss": "per-head force MSE", "limit": LOSS_FALL_MAX,
                      "screen_passed": w["fall"] is not None and w["fall"] <= LOSS_FALL_MAX})
            result["warmup"] = w
            result["screen_passed"] = result["screen_passed"] and w["screen_passed"]
        models[name] = result
    out: dict = {"run": str(run_root), "models": models,
                 "screen_passed": all(m["screen_passed"] for m in models.values()),
                 "training_passed": all(m["training"]["passed"] for m in models.values() if "training" in m)}
    if manifest.get("first_member_only"):  # this run is a rule-3 control: its verdict is --control's
        out["rule3_control"] = True
    metrics_path = run_root / "evaluation" / "metrics.json"
    if metrics_path.exists():
        trend = snapshot_member_trend(json.loads(metrics_path.read_text(encoding="utf-8")))
        if trend is not None:
            out["snapshot_members"] = trend
    return out


def _load_metrics(path: Path) -> tuple[dict, Path | None]:
    """``metrics.json`` of a run (its directory, or the file itself) and the run directory if known.

    A directory is read at ``evaluation/metrics.json``, else ``metrics_all.json``
    (the runner's merged file in the ``train`` folder).
    """
    path = Path(path)
    if path.is_dir():
        for candidate in (path / "evaluation" / "metrics.json", path / "metrics_all.json"):
            if candidate.is_file():
                return _load_metrics(candidate)
        raise SystemExit(f"no evaluation/metrics.json or metrics_all.json in {path}")
    if not path.is_file():
        raise SystemExit(f"no such file: {path}")
    run_dir = path.parent.parent if path.parent.name == "evaluation" else None
    return json.loads(path.read_text(encoding="utf-8")), run_dir


def _first_member_name(run_dir: Path | None, arm: str) -> str | None:
    """Name of the arm's first member in ``arms_manifest.json`` of ``run_dir``, if there is one."""
    if run_dir is None or not (run_dir / "arms_manifest.json").is_file():
        return None
    arms = json.loads((run_dir / "arms_manifest.json").read_text(encoding="utf-8")).get("arms", {})
    members = arms.get(arm, {}).get("members") or []
    return members[0].get("name") if members else None


def first_member_rmse(metrics: dict, arm: str) -> tuple[float, str]:
    """Force RMSE of the arm's first member on the in-distribution reference set, and that set's name."""
    reference = metrics.get("id_reference_set")
    if reference is None:
        raise SystemExit("metrics.json names no in-distribution reference set (id_reference_set)")
    if arm not in metrics.get("arms", {}):
        raise SystemExit(f"arm {arm} is not in metrics.json (arms: {', '.join(metrics.get('arms', {})) or 'none'})")
    row = metrics["arms"][arm].get("sets", {}).get(reference, {})
    member_rmse = row.get("diversity", {}).get("member_rmse")
    if not member_rmse:
        raise SystemExit(f"arm {arm} has no diversity.member_rmse on {reference}")
    return float(member_rmse[0]), reference


def control_verdict(control: dict, original: dict, arm: str, *, control_member: str | None = None,
                    original_member: str | None = None) -> dict:
    """Rule 3: the control fails if its member's held-out force RMSE is more than 5 % below the original's."""
    control_rmse, control_set = first_member_rmse(control, arm)
    original_rmse, original_set = first_member_rmse(original, arm)
    if control_set != original_set:
        raise SystemExit(f"the runs use different reference sets: control {control_set}, original {original_set}")
    if control_member and original_member and control_member != original_member:
        raise SystemExit(f"different members: control {control_member}, original's first {original_member}")
    change = (control_rmse - original_rmse) / original_rmse
    passed = change >= -CONTROL_GAIN_MAX
    record = control.get("arms", {}).get(arm, {}).get("control") or {}
    return {
        "rule": 3,
        "arm": arm,
        "set": control_set,
        "member": control_member or original_member or record.get("member"),
        "member_checked": bool(control_member and original_member),
        "control_epochs": record.get("epochs"),
        "control_rmse": control_rmse,
        "original_rmse": original_rmse,
        "relative_change": change,
        "limit": -CONTROL_GAIN_MAX,
        "passed": passed,
        "verdict": "control passed" if passed else "control failed: the doubled budget replaces the original",
    }


def check_control(control: Path, original: Path, arm: str) -> dict:
    """Rule-3 verdict from the control's and the original's run directories (or metrics files)."""
    control_metrics, control_dir = _load_metrics(control)
    original_metrics, original_dir = _load_metrics(original)
    result = control_verdict(control_metrics, original_metrics, arm,
                             control_member=_first_member_name(control_dir, arm),
                             original_member=_first_member_name(original_dir, arm))
    result.update({"control": str(control), "original": str(original)})
    return result


def check(run_dir: Path) -> list[dict]:
    """Every run directory at or below ``run_dir`` (one per arm group)."""
    roots = [run_dir] if (run_dir / "experiment_manifest.json").exists() else \
        sorted(p.parent for p in run_dir.glob("*/experiment_manifest.json"))
    if not roots:
        raise SystemExit(f"no experiment_manifest.json at or below {run_dir}")
    return [check_run(root) for root in roots]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, help="rules 1 and 2: a uq_compare run or its parent")
    ap.add_argument("--control", type=Path,
                    help="rule 3: the control's run directory (or its metrics.json); needs --original and --arm")
    ap.add_argument("--original", type=Path, help="rule 3: the original run's directory or metrics.json")
    ap.add_argument("--arm", help="rule 3: the arm controlled, e.g. committee-scratch")
    ap.add_argument("--json", type=Path, help="write the results here")
    ap.add_argument("--enforce", action="store_true",
                    help=f"exit with status {TRAINING_FAILED} if a full fine-tune fails the training check (rule 4)")
    args = ap.parse_args()
    if args.control is not None or args.original is not None:
        if args.run_dir is not None or args.control is None or args.original is None or not args.arm:
            ap.error("rule 3 takes --control, --original and --arm (and no --run-dir)")
        verdict = check_control(args.control, args.original, args.arm)
        member = verdict["member"] or "first member"
        epochs = f", {verdict['control_epochs']} epochs" if verdict["control_epochs"] else ""
        print(f"rule 3, {verdict['arm']} ({member}) on {verdict['set']}:")
        print(f"  original force RMSE {1000 * verdict['original_rmse']:.3f} meV/A")
        print(f"  control  force RMSE {1000 * verdict['control_rmse']:.3f} meV/A{epochs}")
        print(f"  relative change {100 * verdict['relative_change']:+.1f} % (limit {100 * verdict['limit']:.0f} %)"
              + ("" if verdict["member_checked"] else "; member names not checked (no arms_manifest.json)"))
        print(f"  {verdict['verdict']}")
        if args.json:
            args.json.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        return
    if args.run_dir is None:
        ap.error("pass --run-dir (rules 1 and 2) or --control, --original and --arm (rule 3)")
    results = check(args.run_dir)
    for result in results:
        print(f"{result['run']}:")
        for name, m in result["models"].items():
            fall = "n/a" if m["fall"] is None else (f"{100 * m['fall']:+.1f} %" if m["limit"] == LOSS_FALL_MAX
                                                   else f"{m['fall']:+.3f} nats")
            verdict = "pass" if m["screen_passed"] else (
                "still falling; this run is the rule-3 control (verdict: --control)"
                if result.get("rule3_control") else "run the control (rule 3)")
            print(f"  {name:32s} {m['epochs']:4d} epochs  third-to-last-quarter fall {fall:>12s}  {verdict}")
            if "warmup" in m:
                w = m["warmup"]
                wfall = "n/a" if w["fall"] is None else f"{100 * w['fall']:+.1f} %"
                print(f"  {'  its MSE warm-up':32s} {w['epochs']:4d} epochs  third-to-last-quarter fall {wfall:>12s}  "
                      f"{'pass' if w['screen_passed'] else 'still falling'}")
            if "training" in m:
                print(f"  {'':32s} {training_check_text(m['training'])}")
        if "snapshot_members" in result:
            s = result["snapshot_members"]
            print(f"  snapshot members on {s['set']}: fitted fall {100 * s['fall_per_cycle']:+.1f} % per cycle "
                  f"(limit {100 * s['limit']:.0f} %; last two {100 * s['last_pair_fall']:+.1f} %)  "
                  f"{'pass' if s['passed'] else 'fail: add a burn-in cycle (rule 2)'}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.enforce and not all(result["training_passed"] for result in results):
        raise SystemExit(TRAINING_FAILED)


if __name__ == "__main__":
    main()
