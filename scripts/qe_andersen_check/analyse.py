"""Configurational temperature of the Andersen check runs.

For a crystal near its minimum E0, equipartition over the 3N - 3 vibrational
modes (pw.x removes the centre-of-mass drift) gives

    T_U = 2 (<E> - E0) / ((3N - 3) k_B),

exactly in the harmonic limit and to a few per cent for Si at 300-600 K. The
first SCF of every run is at the ideal positions, so it is E0. The kinetic
temperature that pw.x prints is read from the same output. Standard errors
use 20 batch means after the burn-in.

Predictions written before the runs (source reading and harmonic replay,
T_conf / tempw = 1 - 1/(2 nraise)):
  stock nraise=1: 0.50 (both integrators); stock nraise=2: 0.75;
  patched: 1.00 for every case; stock at 600 K matches patched at 300 K;
  printed kinetic temperature = tempw everywhere;
  no-thermostat regression runs (deterministic NVE): stock and patched identical.

Usage: python3 analyse.py RUN_DIR OUT_JSON
RUN_DIR holds {build}/{case}.out for build in stock, patched.
"""

import json
import math
import re
import sys
from pathlib import Path

RY_TO_KELVIN = 157887.51  # QE constants: ry_to_kelvin
NAT = 8
BURN_FRACTION = 0.2
MIN_BURN = 500
CASES = {  # name: (tempw, nraise)
    "verlet_n1_300K": (300.0, 1),
    "verlet_n1_600K": (600.0, 1),
    "verlet_n2_300K": (300.0, 2),
    "vv_n1_300K": (300.0, 1),
}

ENERGY = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry")
FORCE = re.compile(r"^\s+Total force =\s+(\d+\.\d+)")
TEMP = re.compile(r"^\s+temperature\s+=\s+(\d+\.\d+)\s+K")


def parse(path):
    energies, forces, temps = [], [], []
    for line in path.read_text(errors="replace").splitlines():
        if m := ENERGY.match(line):
            energies.append(float(m.group(1)))
        elif m := FORCE.match(line):
            forces.append(float(m.group(1)))
        elif m := TEMP.match(line):
            temps.append(float(m.group(1)))
    return energies, forces, temps


def batch_mean(x, batches=20):
    n = len(x) // batches * batches
    if n < batches * 2:
        return float("nan"), float("nan")
    size = n // batches
    means = [sum(x[i * size:(i + 1) * size]) / size for i in range(batches)]
    mu = sum(means) / batches
    var = sum((m - mu) ** 2 for m in means) / (batches - 1)
    return mu, math.sqrt(var / batches)


def analyse_case(path, tempw, nraise):
    energies, forces, temps = parse(path)
    if len(energies) < 2 * MIN_BURN:
        return {"error": f"only {len(energies)} SCF energies", "steps": max(len(energies) - 1, 0)}
    e0 = energies[0]
    traj = energies[1:]
    burn = max(MIN_BURN, int(BURN_FRACTION * len(traj)))
    dof = 3 * NAT - 3
    t_u = [2.0 * (e - e0) * RY_TO_KELVIN / dof for e in traj[burn:]]
    mu, se = batch_mean(t_u)
    f_sq = [f * f / NAT for f in forces[1:][burn:]]  # mean |F|^2 per atom, (Ry/bohr)^2
    f_mu, f_se = batch_mean(f_sq)
    t_kin = temps[burn:]
    k_mu, k_se = batch_mean(t_kin)
    return {
        "steps": len(traj), "burn_in": burn, "tempw": tempw, "nraise": nraise,
        "E0_Ry": e0,
        "T_U_K": mu, "T_U_se_K": se, "T_U_over_tempw": mu / tempw, "T_U_over_tempw_se": se / tempw,
        "predicted_stock_ratio": 1.0 - 1.0 / (2.0 * nraise),
        "force_sq_per_atom": f_mu, "force_sq_per_atom_se": f_se,
        "T_kinetic_printed_K": k_mu, "T_kinetic_printed_se_K": k_se,
    }


def regression(run_dir, case):
    a, b = (parse(run_dir / build / f"{case}.out") for build in ("stock", "patched"))
    diff = max((abs(x - y) for x, y in zip(a[0], b[0])), default=float("nan"))
    # pw.x prints energies to 1e-8 Ry: equal to print precision counts as unchanged
    same = len(a[0]) == len(b[0]) > 1 and diff <= 2e-8
    return {"identical": same, "scf_energies": [len(a[0]), len(b[0])], "max_abs_energy_diff_Ry": diff}


def main():
    run_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2])
    result = {"cases": {}, "regression": {}}
    for build in ("stock", "patched"):
        for case, (tempw, nraise) in CASES.items():
            path = run_dir / build / f"{case}.out"
            result["cases"][f"{build}/{case}"] = analyse_case(path, tempw, nraise) if path.exists() else {"error": "missing"}
    for case in ("reg_verlet_nve", "reg_vv_nve"):
        try:
            result["regression"][case] = regression(run_dir, case)
        except FileNotFoundError as exc:
            result["regression"][case] = {"error": str(exc)}

    c = result["cases"]
    def ratio(key):
        return c.get(key, {}).get("T_U_over_tempw", float("nan"))
    def t_u(key):
        return c.get(key, {}).get("T_U_K", float("nan")), c.get(key, {}).get("T_U_se_K", float("nan"))

    # Verdicts, fixed before the runs. Anharmonicity of Si at 300-600 K is a
    # few per cent, hence the +-10 % bands on absolute ratios; the stock/patched
    # comparisons cancel most of it.
    s1, p1 = ratio("stock/verlet_n1_300K"), ratio("patched/verlet_n1_300K")
    sv, pv = ratio("stock/vv_n1_300K"), ratio("patched/vv_n1_300K")
    s2 = ratio("stock/verlet_n2_300K")
    (s600, s600_se), (p300, p300_se) = t_u("stock/verlet_n1_600K"), t_u("patched/verlet_n1_300K")
    z_600 = (s600 - p300) / math.hypot(s600_se, p300_se) if s600_se and p300_se else float("nan")
    verdict = {
        "bug_verlet": 0.40 <= s1 / p1 <= 0.60,
        "bug_velocity_verlet": 0.40 <= sv / pv <= 0.60,
        "stock_nraise2_ratio_to_patched": s2 / p1,
        "bug_nraise2": 0.65 <= s2 / p1 <= 0.85,
        "fix_verlet": 0.90 <= p1 <= 1.10,
        "fix_velocity_verlet": 0.90 <= pv <= 1.10,
        "stock_600K_vs_patched_300K_z": z_600,
        "stock_600K_matches_patched_300K": abs(z_600) < 3.0,
        "regression_unchanged": all(r.get("identical") for r in result["regression"].values()),
    }
    verdict["all_pass"] = all(v for k, v in verdict.items() if isinstance(v, bool))
    result["verdict"] = verdict
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True))

    print(f"{'case':32s} {'steps':>6s} {'T_U/tempw':>14s} {'T_kin printed':>14s} {'<F^2>/atom':>12s}")
    for key, r in c.items():
        if "error" in r:
            print(f"{key:32s} ERROR {r['error']}")
            continue
        print(f"{key:32s} {r['steps']:6d} {r['T_U_over_tempw']:8.3f}±{r['T_U_over_tempw_se']:.3f}"
              f" {r['T_kinetic_printed_K']:8.1f}±{r['T_kinetic_printed_se_K']:4.1f} {r['force_sq_per_atom']:12.5f}")
        print("::orx:: " + json.dumps({"row": "cases", "m": {
            "case": key, "T_U_over_tempw": round(r["T_U_over_tempw"], 4),
            "se": round(r["T_U_over_tempw_se"], 4), "predicted": r["predicted_stock_ratio"] if key.startswith("stock") else 1.0,
            "T_kinetic_printed_K": round(r["T_kinetic_printed_K"], 1), "steps": r["steps"]}}), flush=True)
    for case, r in result["regression"].items():
        print(f"regression {case}: {r}")
    for k, v in verdict.items():
        print(f"verdict {k}: {v}")
    print("FINAL_ANDERSEN_CHECK_JSON", json.dumps({"verdict": verdict, "ratios": {k: r.get("T_U_over_tempw") for k, r in c.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
