"""Tier-0 physical anchor: neutral point-defect pair energies in bulk LiF.

Builds rock-salt LiF supercells (``--repeat`` conventional 8-atom cells per
side), relaxes atomic positions at fixed cell with FIRE (Fast Inertial
Relaxation Engine) for every MACE model given, and prints energies and
defect-pair energies.  Everything is neutral and fixed-cell.

Cells (``p`` is the Li lattice site nearest the cell centre, ``a`` the
lattice constant):

* ``pristine``      perfect crystal, ``N`` LiF formula units;
* ``v_li``          Li removed at ``p``;
* ``v_f``           F removed at ``p + (a/2, 0, 0)`` (nearest neighbour of ``p``);
* ``li_i``          extra Li at the tetrahedral interstitial site
                    ``p + (a/4, a/4, a/4)``: the centre of the small cube of
                    4 Li + 4 F around it (the "tetrahedral metastable site" of
                    the npj Comput. Mater. 2026 LiF paper);
* ``schottky_bound``  Li at ``p`` and its nearest-neighbour F removed
                    (neutral bound Schottky pair, Yildirim et al. 2015 "V_LiF^x");
* ``frenkel_bound`` Li at ``p`` moved to the tetrahedral site
                    ``p + (a/4, a/4, 3a/4)``, sqrt(11)/4 a from the vacancy.
                    It can recombine during relaxation; ``recombined`` flags it.

Pair energies need no chemical potential and no Fermi level:

* ``E_schottky_bound   = E[schottky_bound] - E0 * (N - 1) / N``
* ``E_schottky_isolated = E[v_li] + E[v_f] - 2 E0 + E0 / N``
* ``E_frenkel_isolated = E[v_li] + E[li_i] - 2 E0``
* ``E_frenkel_bound    = E[frenkel_bound] - E0``

Single-defect energies need a Li chemical potential.  They are printed only
with ``--mu-li`` (eV/atom) or ``--li-metal`` (bcc Li relaxed with the same
model, unreliable for models fine-tuned on LiF only):

* ``Ef_v_li = E[v_li] - E0 + mu_Li``;  ``Ef_li_i = E[li_i] - E0 - mu_Li``.

These are neutral-defect energies.  Published LiF values of 0.76 eV (V_Li')
and ~1.73 eV (Li_i^.) are charged-defect energies at a self-consistent Fermi
level with image-charge corrections; they are not comparable (see the scope
memo, decisions/tier0-defect-check-scope.md).

Usage::

    python src/mlpdft/utils/defect_check.py --model m1.model --model m2.model \\
        --repeat 3 --device cuda --json out.json
    # multi-head model: --model path::head
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.optimize import FIRE

CELL_NAMES = ("pristine", "v_li", "v_f", "li_i", "schottky_bound", "frenkel_bound")


def _site_index(atoms: Atoms, target: np.ndarray, symbol: str) -> int:
    """Index of the ``symbol`` atom nearest ``target`` under periodic boundaries."""
    cell = atoms.cell
    best, best_d = -1, np.inf
    for i, atom in enumerate(atoms):
        if atom.symbol != symbol:
            continue
        diff = atom.position - target
        frac = np.linalg.solve(cell.T, diff)
        frac -= np.round(frac)
        d = np.linalg.norm(cell.T @ frac)
        if d < best_d:
            best, best_d = i, d
    if best < 0 or best_d > 1e-3:
        raise ValueError(f"no {symbol} site at {target} (nearest {best_d:.3f} A)")
    return best


def build_cells(a: float, repeat: int) -> tuple[dict[str, Atoms], dict]:
    """Return the six cells and the site metadata (all positions in Angstrom)."""
    unit = bulk("LiF", "rocksalt", a=a, cubic=True)  # Li at fcc sites, F offset a/2
    pristine = unit.repeat((repeat, repeat, repeat))
    centre = pristine.cell.sum(axis=0) / 2.0
    li_indices = [i for i, s in enumerate(pristine.get_chemical_symbols()) if s == "Li"]
    li_pos = pristine.positions[li_indices]
    p_index = li_indices[int(np.argmin(np.linalg.norm(li_pos - centre, axis=1)))]
    p = pristine.positions[p_index].copy()
    f_site = p + np.array([a / 2, 0.0, 0.0])
    f_index = _site_index(pristine, f_site, "F")
    tet_isolated = p + a * np.array([0.25, 0.25, 0.25])
    tet_bound = p + a * np.array([0.25, 0.25, 0.75])

    cells: dict[str, Atoms] = {"pristine": pristine.copy()}
    v_li = pristine.copy()
    del v_li[p_index]
    cells["v_li"] = v_li
    v_f = pristine.copy()
    del v_f[f_index]
    cells["v_f"] = v_f
    li_i = pristine.copy()
    li_i.append("Li")
    li_i.positions[-1] = tet_isolated
    cells["li_i"] = li_i
    schottky = pristine.copy()
    del schottky[[p_index, f_index]]
    cells["schottky_bound"] = schottky
    frenkel = pristine.copy()
    frenkel.positions[p_index] = tet_bound
    cells["frenkel_bound"] = frenkel
    for atoms in cells.values():
        atoms.wrap()
    meta = {
        "a_angstrom": a,
        "repeat": repeat,
        "n_formula_units": len(pristine) // 2,
        "vacancy_site": p.tolist(),
        "f_vacancy_site": f_site.tolist(),
        "interstitial_site_isolated": tet_isolated.tolist(),
        "interstitial_site_bound": tet_bound.tolist(),
        "frenkel_separation_angstrom": float(np.linalg.norm(tet_bound - p)),
        "frenkel_moved_index": p_index,
    }
    return cells, meta


def _mic_distance(atoms: Atoms, point: np.ndarray, index: int) -> float:
    diff = atoms.positions[index] - point
    frac = np.linalg.solve(atoms.cell.T, diff)
    frac -= np.round(frac)
    return float(np.linalg.norm(atoms.cell.T @ frac))


def relax(atoms: Atoms, calc, fmax: float, steps: int) -> dict:
    """Fixed-cell FIRE relaxation; returns energy, residual force and step count."""
    atoms.calc = calc
    opt = FIRE(atoms, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    forces = atoms.get_forces()
    return {
        "energy": float(atoms.get_potential_energy()),
        "fmax": float(np.linalg.norm(forces, axis=1).max()),
        "steps": int(opt.get_number_of_steps()),
        "converged": converged,
        "n_atoms": len(atoms),
    }


def pair_energies(e: dict[str, float], n_fu: int) -> dict[str, float]:
    e0 = e["pristine"]
    return {
        "E_schottky_bound": e["schottky_bound"] - e0 * (n_fu - 1) / n_fu,
        "E_schottky_isolated": e["v_li"] + e["v_f"] - 2 * e0 + e0 / n_fu,
        "E_frenkel_isolated": e["v_li"] + e["li_i"] - 2 * e0,
        "E_frenkel_bound": e["frenkel_bound"] - e0,
    }


def li_metal_mu(calc) -> float:
    """Lowest energy per atom of bcc Li over a lattice-constant scan with ``calc``."""
    best = None
    for a in np.linspace(3.30, 3.60, 7):
        li = bulk("Li", "bcc", a=a, cubic=True).repeat((3, 3, 3))
        li.calc = calc
        e = li.get_potential_energy() / len(li)
        best = e if best is None or e < best else best
    return float(best)


def equilibrium_a(calc, a0: float = 4.07, span: float = 0.04, n: int = 9) -> float:
    """Lattice constant from a quadratic fit to E(a) of the 8-atom conventional cell."""
    grid = np.linspace(a0 * (1 - span), a0 * (1 + span), n)
    energies = []
    for a in grid:
        atoms = bulk("LiF", "rocksalt", a=a, cubic=True)
        atoms.calc = calc
        energies.append(atoms.get_potential_energy())
    c2, c1, _ = np.polyfit(grid, energies, 2)
    if c2 <= 0:
        return float(grid[int(np.argmin(energies))])
    a_min = -c1 / (2 * c2)
    return float(np.clip(a_min, grid[0], grid[-1]))


def make_calculator(spec: str, device: str, dtype: str):
    from mace.calculators.mace import MACECalculator

    path, _, head = spec.partition("::")
    kwargs = {"model_paths": [path], "device": device, "default_dtype": dtype}
    if head:
        kwargs["head"] = head
    return MACECalculator(**kwargs)


def run_model(spec: str, args: argparse.Namespace) -> dict:
    calc = make_calculator(spec, args.device, args.dtype)
    t0 = time.perf_counter()
    a = args.a if args.a is not None else equilibrium_a(calc)
    cells, meta = build_cells(a, args.repeat)
    results = {}
    for name in CELL_NAMES:
        results[name] = relax(cells[name], calc, args.fmax, args.steps)
    energies = {k: v["energy"] for k, v in results.items()}
    out = {
        "model": spec,
        "meta": meta,
        "cells": results,
        "pairs": pair_energies(energies, meta["n_formula_units"]),
    }
    frenkel = cells["frenkel_bound"]
    vac = np.asarray(meta["vacancy_site"])
    nearest = min(
        _mic_distance(frenkel, vac, i)
        for i, s in enumerate(frenkel.get_chemical_symbols())
        if s == "Li"
    )
    out["frenkel_bound_recombined"] = bool(nearest < 0.6)
    out["frenkel_bound_nearest_li_to_vacancy"] = nearest
    mu = args.mu_li
    if mu is None and args.li_metal:
        mu = li_metal_mu(calc)
    if mu is not None:
        e0 = energies["pristine"]
        out["mu_li"] = mu
        out["single"] = {
            "Ef_v_li": energies["v_li"] - e0 + mu,
            "Ef_li_i": energies["li_i"] - e0 - mu,
        }
    out["seconds"] = time.perf_counter() - t0
    return out


def summarise(per_model: list[dict]) -> dict:
    keys = per_model[0]["pairs"].keys()
    summary = {}
    for k in keys:
        vals = np.array([m["pairs"][k] for m in per_model])
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0)), "values": vals.tolist()}
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True,
                        help="MACE model path, or path::head for a multi-head model; repeat for a committee")
    parser.add_argument("--repeat", type=int, default=3, help="conventional cells per side (3 -> 216 atoms)")
    parser.add_argument("--a", type=float, default=None,
                        help="lattice constant in Angstrom; default: each model's own E(a) minimum")
    parser.add_argument("--fmax", type=float, default=0.01, help="FIRE force threshold (eV/A)")
    parser.add_argument("--steps", type=int, default=1000, help="FIRE step cap per cell")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--mu-li", type=float, default=None, help="Li chemical potential (eV/atom)")
    parser.add_argument("--li-metal", action="store_true",
                        help="take mu_Li from bcc Li evaluated with each model (out of domain for LiF-only models)")
    parser.add_argument("--json", type=Path, default=None, help="write all results to this JSON file")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    per_model = []
    for spec in args.model:
        res = run_model(spec, args)
        per_model.append(res)
        print(f"# model {spec}  a={res['meta']['a_angstrom']:.4f} A  repeat={args.repeat}  ({res['seconds']:.1f} s)")
        for name, r in res["cells"].items():
            flag = "" if r["converged"] else "  NOT CONVERGED"
            print(f"  {name:15s} N={r['n_atoms']:4d}  E={r['energy']:.6f} eV  fmax={r['fmax']:.4f}  steps={r['steps']}{flag}")
        for k, v in res["pairs"].items():
            print(f"  {k:22s} {v:8.4f} eV")
        if res["frenkel_bound_recombined"]:
            print("  frenkel_bound recombined (nearest Li within 0.6 A of the vacancy)")
        for k, v in res.get("single", {}).items():
            print(f"  {k:22s} {v:8.4f} eV  (mu_Li={res['mu_li']:.4f})")
    out = {"per_model": per_model, "summary": summarise(per_model)}
    if len(per_model) > 1:
        print("# committee mean +- std")
        for k, v in out["summary"].items():
            print(f"  {k:22s} {v['mean']:8.4f} +- {v['std']:.4f} eV")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
