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
2. **Snapshot members, on held-out frames.** The last member's force RMSE on
   the in-distribution reference set may be at most 5 % below the previous
   member's. A larger fall means the convergence trend of exp-02 survived the
   burn-in, and the run is repeated with one more burn-in cycle.
3. **Control, for an arm that fails the screen.** One control per arm and
   rung, in seed set 1: the arm is retrained with twice the epochs (for the
   committee, only its first member). It fails only if the control's force
   RMSE on the in-distribution reference set is more than 5 % below the
   original's (for the committee, that member's). The doubled budget then
   replaces the original for that arm and rung in every seed set, and the
   paper reports it. exp-02's committee members fell 11-44 % over their last
   quarter, so the committee is expected to need this control.

``screen_passed`` false therefore means "run the control", not "invalid".

Usage
-----
    python -m mlpdft.convergence_check --run-dir <uq_compare run or its parent> [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LOSS_FALL_MAX = 0.10       # rule 1, squared-error losses: relative fall, third to last quarter
NLL_FALL_MAX = 0.05        # rule 1, shallow ensemble: nats per force component
MEMBER_FALL_MAX = 0.05     # rule 2: last snapshot member versus the previous one, held out
CONTROL_GAIN_MAX = 0.05    # rule 3: held-out gain allowed from doubling the budget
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


def snapshot_member_trend(metrics: dict) -> dict | None:
    """Held-out force RMSE of the last two snapshot members (rule 2), or None if not evaluated."""
    reference = metrics.get("id_reference_set")
    arm = metrics.get("arms", {}).get(SNAPSHOT_ARM)
    if reference is None or arm is None:
        return None
    member_rmse = arm.get("sets", {}).get(reference, {}).get("diversity", {}).get("member_rmse")
    if not member_rmse or len(member_rmse) < 2:
        return None
    previous, last = float(member_rmse[-2]), float(member_rmse[-1])
    fall = (previous - last) / last
    return {"set": reference, "member_rmse": [float(v) for v in member_rmse],
            "fall": fall, "passed": fall <= MEMBER_FALL_MAX}


def check_run(run_root: Path) -> dict:
    """Apply rules 1 and 2 to one ``uq_compare`` run directory."""
    manifest = json.loads((run_root / "experiment_manifest.json").read_text(encoding="utf-8"))
    cycles = {r["name"]: int(r["cycle_epochs"]) for r in manifest.get("runs", [])
              if r.get("arm") == "snapshots" and r.get("cycle_epochs")}
    models: dict[str, dict] = {}
    for log in sorted(run_root.glob("*/results/*_train.txt")):
        name = log.parent.parent.name
        losses = mace_epoch_losses(log)
        if name in cycles:  # cosine restarts: screen the last cycle only
            losses = losses[-cycles[name]:]
        result = quarter_fall(losses)
        result.update({"log": str(log.relative_to(run_root)), "loss": "MACE training loss",
                       "limit": LOSS_FALL_MAX})
        if name in cycles:
            result["note"] = f"last cycle of {cycles[name]} epochs"
        result["screen_passed"] = result["fall"] is not None and result["fall"] <= LOSS_FALL_MAX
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
                 "screen_passed": all(m["screen_passed"] for m in models.values())}
    metrics_path = run_root / "evaluation" / "metrics.json"
    if metrics_path.exists():
        trend = snapshot_member_trend(json.loads(metrics_path.read_text(encoding="utf-8")))
        if trend is not None:
            out["snapshot_members"] = trend
    return out


def check(run_dir: Path) -> list[dict]:
    """Every run directory at or below ``run_dir`` (one per arm group)."""
    roots = [run_dir] if (run_dir / "experiment_manifest.json").exists() else \
        sorted(p.parent for p in run_dir.glob("*/experiment_manifest.json"))
    if not roots:
        raise SystemExit(f"no experiment_manifest.json at or below {run_dir}")
    return [check_run(root) for root in roots]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--json", type=Path, help="write the results here")
    args = ap.parse_args()
    results = check(args.run_dir)
    for result in results:
        print(f"{result['run']}:")
        for name, m in result["models"].items():
            fall = "n/a" if m["fall"] is None else (f"{100 * m['fall']:+.1f} %" if m["limit"] == LOSS_FALL_MAX
                                                   else f"{m['fall']:+.3f} nats")
            verdict = "pass" if m["screen_passed"] else "run the control (rule 3)"
            print(f"  {name:32s} {m['epochs']:4d} epochs  third-to-last-quarter fall {fall:>12s}  {verdict}")
            if "warmup" in m:
                w = m["warmup"]
                wfall = "n/a" if w["fall"] is None else f"{100 * w['fall']:+.1f} %"
                print(f"  {'  its MSE warm-up':32s} {w['epochs']:4d} epochs  third-to-last-quarter fall {wfall:>12s}  "
                      f"{'pass' if w['screen_passed'] else 'still falling'}")
        if "snapshot_members" in result:
            s = result["snapshot_members"]
            print(f"  snapshot members on {s['set']}: last two fall {100 * s['fall']:+.1f} %  "
                  f"{'pass' if s['passed'] else 'fail: add a burn-in cycle (rule 2)'}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
