"""Write the stage 6 QE inputs: the bound Schottky pair in 64-atom LiF.

Two jobs in ``assets/quantum_expresso/campaign-2026-11/stage6_schottky_64``:

* ``pristine_64``: SCF of the perfect 2x2x2 cell (64 atoms, n = 32 LiF);
* ``schottky_bound_64``: the same cell without the Li nearest the centre and
  its nearest-neighbour F (62 atoms), positions relaxed with BFGS at fixed
  cell until every force component is below 0.01 eV/A.

The cells come from ``mlpdft.utils.defect_check.build_cells`` with a = 4.08 A,
the cell of the training data (8.16 A), so the models can be compared with
DFT on exactly the same starting geometry (``defect_check --repeat 2
--a 4.08``). Settings are those of the 40 Ry labels (QE 7.4, PBE, PSlibrary
PAW, 40/320 Ry, 3x3x3 k-points, no symmetry), so

    E_S = E[schottky_bound_64] - (31/32) E[pristine_64]

uses the same reference energies as the labels; they cancel in E_S anyway.

Usage: python scripts/make_qe_stage6_schottky.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# src/mlpdft/utils.py shadows the utils/ script folder, so load the script by path.
_spec = importlib.util.spec_from_file_location(
    "defect_check", ROOT / "src/mlpdft/utils/defect_check.py")
_defect_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_defect_check)
build_cells = _defect_check.build_cells

A = 4.08
REPEAT = 2
STAGE = ROOT / "assets/quantum_expresso/campaign-2026-11/stage6_schottky_64"
MD5 = "4191b14a59696d8f3147dc7708df3c20 f73bf51f2e812fc84686424137293589"
RY_PER_BOHR_PER_EV_PER_A = 1.0 / 25.71104309541616  # 1 eV/A in Ry/bohr

CONTROL = {
    "pristine_64": dict(calculation="scf", hours=2, extra=""),
    "schottky_bound_64": dict(
        calculation="relax",
        hours=12,
        extra=(
            f"    forc_conv_thr = {0.01 * RY_PER_BOHR_PER_EV_PER_A:.3e},\n"
            "    etot_conv_thr = 1.0d-5,\n"
            "    nstep = 200,\n"
        ),
    ),
}


def pw_in(name: str, atoms, calculation: str, hours: int, extra: str) -> str:
    ions = " &ions\n    ion_dynamics = 'bfgs'\n /\n" if calculation == "relax" else ""
    cell = "\n".join("    " + "  ".join(f"{x:14.9f}" for x in row) for row in atoms.cell[:])
    pos = "\n".join(
        f"{s:<3}{x:16.9f}{y:16.9f}{z:16.9f}"
        for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)
    )
    return (
        " &control\n"
        f"    calculation = '{calculation}',\n"
        "    restart_mode = 'from_scratch',\n"
        f"    prefix = '{name}',\n"
        "    tprnfor = .true.,\n"
        "    tstress = .true.,\n"
        f"{extra}"
        "    disk_io = 'low',\n"
        f"    max_seconds = {hours * 3600 - 3600}\n"
        " /\n"
        " &system\n"
        "    ibrav = 0,\n"
        f"    nat = {len(atoms)},\n"
        "    ntyp = 2,\n"
        "    ecutwfc = 40,\n"
        "    ecutrho = 320,\n"
        "    nosym = .true.\n"
        " /\n"
        " &electrons\n"
        "    conv_thr = 1.0d-9,\n"
        "    mixing_beta = 0.7,\n"
        "    electron_maxstep = 500\n"
        " /\n"
        f"{ions}"
        "ATOMIC_SPECIES\n"
        " Li 6.941 Li.pbe-sl-kjpaw_psl.1.0.0.UPF\n"
        " F 18.998 F.pbe-n-kjpaw_psl.1.0.0.UPF\n"
        "CELL_PARAMETERS angstrom\n"
        f"{cell}\n"
        "ATOMIC_POSITIONS angstrom\n"
        f"{pos}\n"
        "K_POINTS {automatic}\n"
        " 3 3 3 0 0 0\n"
    )


def job_sbatch(name: str, hours: int) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --time={hours:02d}:00:00
#SBATCH --ntasks=48
#SBATCH --ntasks-per-node=48
#SBATCH --mem=300000M
#SBATCH -o slurm.o%j
#SBATCH -e slurm.e%j
# The account is passed by ../../submit.sh (sbatch --account); it is not stored here.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../../config.env
source ../../common.sh
load_qe
# A second attempt writes pw.restart<N>.out, so pw.out is never overwritten.
out=pw.out
if [ -s pw.out ]; then n=1; while [ -e "pw.restart$n.out" ]; do n=$((n + 1)); done; out="pw.restart$n.out"; fi
run_pw pw.in "$out" "{MD5}"
"""


def main() -> None:
    cells, meta = build_cells(A, REPEAT)
    chosen = {"pristine_64": cells["pristine"], "schottky_bound_64": cells["schottky_bound"]}
    assert len(chosen["pristine_64"]) == 64 and len(chosen["schottky_bound_64"]) == 62
    for name, atoms in chosen.items():
        c = CONTROL[name]
        d = STAGE / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "pw.in").write_text(pw_in(name, atoms, c["calculation"], c["hours"], c["extra"]))
        (d / "job.sbatch").write_text(job_sbatch(name, c["hours"]))
        (d / "job.sbatch").chmod(0o755)
    meta = {k: v for k, v in meta.items() if "interstitial" not in k and "frenkel" not in k}
    meta.update(n_atoms={k: len(v) for k, v in chosen.items()},
                formula="E_S = E[schottky_bound_64] - (31/32) E[pristine_64]")
    (STAGE / "cells.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
