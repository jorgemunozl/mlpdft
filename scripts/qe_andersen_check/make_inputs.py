"""Write the pw.x inputs of the Andersen thermostat check.

An 8-atom cubic Si cell (LDA, Si.pz-vbc.UPF, 12 Ry, one shifted k-point)
starts at the ideal diamond positions, so the first SCF of every run is the
energy minimum E0. Each MD case differs from the others only in the
integrator, the target temperature and nraise. The two "regression" cases
run constant-energy MD (no thermostat) from displaced positions, one per
integrator. pw.x seeds its random numbers from the clock whenever a
thermostat is on, so only runs without one are deterministic; these must be
identical between the stock and patched builds.

Usage: python3 make_inputs.py OUTDIR PSEUDO_DIR NSTEP MAX_SECONDS
"""

import sys
from pathlib import Path

POSITIONS = """ATOMIC_POSITIONS crystal
Si 0.00 0.00 0.00
Si 0.50 0.50 0.00
Si 0.50 0.00 0.50
Si 0.00 0.50 0.50
Si 0.25 0.25 0.25
Si 0.75 0.75 0.25
Si 0.75 0.25 0.75
Si 0.25 0.75 0.75
"""

# name: (integrator, thermostat, tempw [K], nraise, nstep override or None)
MD_CASES = {
    "verlet_n1_300K": ("verlet", "andersen", 300.0, 1, None),
    "verlet_n1_600K": ("verlet", "andersen", 600.0, 1, None),
    "verlet_n2_300K": ("verlet", "andersen", 300.0, 2, None),
    "vv_n1_300K": ("velocity-verlet", "andersen", 300.0, 1, None),
}
REGRESSION_CASES = {
    "reg_verlet_nve": ("verlet", "not_controlled", 0.0, 1, 60),
    "reg_vv_nve": ("velocity-verlet", "not_controlled", 0.0, 1, 60),
}
DISPLACED = POSITIONS.replace("Si 0.00 0.00 0.00", "Si 0.02 0.01 0.00").replace(
    "Si 0.25 0.25 0.25", "Si 0.24 0.25 0.26")


def pw_input(prefix, integrator, thermostat, tempw, nraise, nstep, max_seconds, pseudo_dir):
    positions = DISPLACED if thermostat == "not_controlled" else POSITIONS
    ions = [f"  ion_dynamics = '{integrator}'"]
    if thermostat == "not_controlled":
        # NVE from displaced positions at rest: no random numbers are drawn
        ions += ["  ion_temperature = 'not_controlled'"]
    else:
        ions += [f"  ion_temperature = '{thermostat}'", f"  tempw = {tempw}", f"  nraise = {nraise}"]
    return f"""&control
  calculation = 'md'
  dt = 40
  nstep = {nstep}
  max_seconds = {max_seconds}
  prefix = '{prefix}'
  outdir = './tmp_{prefix}'
  pseudo_dir = '{pseudo_dir}'
/
&system
  ibrav = 1, celldm(1) = 10.20, nat = 8, ntyp = 1
  ecutwfc = 12.0, nosym = .true.
/
&electrons
  conv_thr = 1.0d-9
  mixing_beta = 0.7
/
&ions
{chr(10).join(ions)}
/
ATOMIC_SPECIES
Si 28.086 Si.pz-vbc.UPF
{positions}K_POINTS automatic
1 1 1 1 1 1
"""


def main():
    out, pseudo_dir, nstep, max_seconds = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    for cases in (MD_CASES, REGRESSION_CASES):
        for name, (integ, thermo, tempw, nraise, n_override) in cases.items():
            text = pw_input(name, integ, thermo, tempw, nraise, n_override or nstep, max_seconds, pseudo_dir)
            (out / f"{name}.in").write_text(text)
    print(" ".join(list(MD_CASES) + list(REGRESSION_CASES)))


if __name__ == "__main__":
    main()
