#!/usr/bin/env python3
"""Build the 300 K temperature-shift set from the six SVR replicas of bulk LiF.

The training frames sample LiF at about 142 K (the Quantum ESPRESSO Andersen
bug halves the configurational temperature; result note 2026-12-16); the six
velocity-rescaling (SVR) replicas of the 2026-11 campaign are the only 300 K
data. This set takes the frames of the paper's distance figure
(``mlpdft-paper/figs/figdata.py``: SCF steps 1000 to 2990 every 10, 200 per
replica, 1,200 in all) with the extractor and the conventions of
``build_shift_ladder_dataset.py``: ``REF_energy`` is the ``!`` total energy
(eV), ``REF_forces`` eV/A, and each frame keeps ``run`` (the replica, the
bootstrap block of ``uq_evaluate``), ``scf_step``, ``config_type`` and
``split``. Every log must be a 40/320 Ry run with the campaign's
pseudopotentials: the repository's copies of the PSLibrary 1.0.0 files, not
byte-identical to the copies the training run read (other QE MD5 sums), which
the campaign's preflight showed reproduce the training run's 40 Ry labels
(``assets/quantum_expresso/campaign-2026-11/README.md``).

The file is private research data: write it outside the repository or under
the git-ignored ``staged/``. ``scripts/run_shift_ladder.sh`` adds it to the
dataset with ``EXTRA_SET_FILE``/``EXTRA_SET_NAME``/``EXTRA_SET_ROLE``/
``EXTRA_SET_SHA256``.

Usage
-----
    PYTHONPATH=src python3 src/mlpdft/utils/build_temperature_shift_set.py \
        --dataset-root /home/jorge/project/mlpdft/dataset \
        --output staged/shift_temperature_300K/shift_temperature_300K.extxyz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import write

from build_shift_ladder_dataset import log_header, sha256
from extract_qe_trajectory import extract

REPLICAS_300K = ["LIF64_KJPAW_PILOT_SVR_S101"] + [f"LIF64_KJPAW_REP_S{i}" for i in range(103, 108)]
BURN_IN, STOP, STRIDE = 1000, 3000, 10  # as figdata.py: steps 1000 to 2990, 200 frames per replica
NAME = "shift_temperature_300K"
ENV = "bulk_LiF_300K"
# Pseudopotential MD5 sums (Li, F) the campaign's checksum guard pins (make_qe_campaign.QE_MD5).
CAMPAIGN_PP_MD5 = ["4191b14a59696d8f3147dc7708df3c20", "f73bf51f2e812fc84686424137293589"]


def build(dataset_root: Path, runs: list[str] = REPLICAS_300K, name: str = NAME, env: str = ENV,
          burn_in: int = BURN_IN, stop: int = STOP, stride: int = STRIDE) -> tuple[list, dict]:
    """Frames of every replica and the header facts shared by their logs."""
    frames, headers = [], {}
    for run in runs:
        log = dataset_root / run / f"{run}.out"
        header = log_header(log)
        if header.get("ecutwfc_Ry") != 40.0 or header.get("ecutrho_Ry") != 320.0:
            raise SystemExit(f"{run}: not a 40/320 Ry run ({header})")
        if header["md5"] != CAMPAIGN_PP_MD5:
            raise SystemExit(f"{run}: pseudopotentials {header['md5']} are not the campaign's {CAMPAIGN_PP_MD5}")
        part = extract(log, env=env, run=run, burn_in=burn_in, stride=stride, stop=stop)
        expected = len(range(burn_in, stop, stride))
        if len(part) != expected:
            raise SystemExit(f"{run}: {len(part)} frames, {expected} expected")
        for atoms in part:
            atoms.info["split"] = name
        frames += part
        headers[run] = header
    return frames, headers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    frames, headers = build(args.dataset_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, frames, format="extxyz")
    forces = np.concatenate([a.arrays["REF_forces"] for a in frames])
    steps = [a.info["scf_step"] for a in frames]
    print(json.dumps({
        "output": str(args.output), "frames": len(frames), "runs": sorted(headers),
        "atoms_per_frame": len(frames[0]), "scf_steps": [min(steps), max(steps)], "stride": STRIDE,
        "pseudopotential_md5": CAMPAIGN_PP_MD5, "force_rms_eV_per_A": float(np.sqrt(np.mean(forces ** 2))), "sha256": sha256(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
