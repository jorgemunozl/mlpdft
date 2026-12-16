"""Pool independent replicas of the patched nraise=1 runs at 300 K.

Each replica gives T_U / tempw = 2 (<E> - E0) / ((3N - 3) k_B tempw) after a
1000-step burn-in (E0 = first SCF, at the ideal positions). Replica means are
independent, so the pooled standard error is their spread / sqrt(R); the
per-replica error from the integrated autocorrelation time is printed too.

Predictions fixed before the run: both integrators give 1.00 (Si
anharmonicity at 300 K may shift both by a few per cent, the same way).
Pass: each pooled ratio in [0.92, 1.08], and the velocity-Verlet minus Verlet
difference below 3 pooled standard errors.

Usage: python3 analyse_replicas.py PATCHED_DIR REPLICAS OUT_JSON (stdlib only)
"""

import json
import math
import re
import sys
from pathlib import Path

RY_TO_KELVIN = 157887.51
DOF = 3 * 8 - 3
TEMPW = 300.0
BURN = 1000
ENERGY = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry")


def energies(path):
    return [float(m.group(1)) for line in path.read_text(errors="replace").splitlines() if (m := ENERGY.match(line))]


def tau_int(x):
    n = len(x)
    mu = sum(x) / n
    d = [v - mu for v in x]
    c0 = sum(v * v for v in d) / n
    tau = 0.5
    for k in range(1, n // 2):
        tau += sum(d[i] * d[i + k] for i in range(n - k)) / (n - k) / c0
        if k >= 5 * tau:  # Sokal's automatic window
            break
    return tau, math.sqrt(c0)


def main():
    pdir, replicas, out_json = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    result = {"replicas": {}, "pooled": {}}
    starts = {}
    for base in ("vv_n1_300K", "verlet_n1_300K"):
        means = []
        for r in range(1, replicas + 1):
            name = f"{base}_r{r}"
            e = energies(pdir / f"{name}.out")
            if len(e) < BURN + 500:
                result["replicas"][name] = {"error": f"only {len(e)} SCF energies"}
                continue
            starts[name] = tuple(e[1:21])
            t_u = [2.0 * (v - e[0]) * RY_TO_KELVIN / DOF for v in e[1:][BURN:]]
            mean = sum(t_u) / len(t_u) / TEMPW
            tau, sd = tau_int(t_u)
            se = sd * math.sqrt(2 * tau / len(t_u)) / TEMPW
            result["replicas"][name] = {"steps": len(e) - 1, "ratio": mean, "se_tau": se, "tau_steps": tau}
            means.append(mean)
            print(f"{name:22s} steps {len(e) - 1:6d}  T_U/tempw {mean:.3f} ± {se:.3f}  tau {tau:5.0f}")
            print("::orx:: " + json.dumps({"row": "replicas", "m": {"run": name, "ratio": round(mean, 4), "se": round(se, 4), "steps": len(e) - 1}}), flush=True)
        k = len(means)
        pooled = sum(means) / k if k else float("nan")
        se = math.sqrt(sum((m - pooled) ** 2 for m in means) / (k - 1) / k) if k > 1 else float("nan")
        result["pooled"][base] = {"ratio": pooled, "se": se, "replicas_used": k}
        print(f"POOLED {base}: {pooled:.4f} ± {se:.4f} ({k} replicas)")

    dupes = sorted({tuple(sorted((a, b))) for a in starts for b in starts if a != b and starts[a] == starts[b]})
    pv, pl = result["pooled"]["vv_n1_300K"], result["pooled"]["verlet_n1_300K"]
    diff = pv["ratio"] - pl["ratio"]
    diff_se = math.hypot(pv["se"], pl["se"])
    verdict = {
        "vv_in_band": 0.92 <= pv["ratio"] <= 1.08,
        "verlet_in_band": 0.92 <= pl["ratio"] <= 1.08,
        "vv_minus_verlet": diff, "vv_minus_verlet_se": diff_se,
        "integrators_agree": abs(diff) < 3 * diff_se,
        "duplicate_replicas": [list(p) for p in dupes],
        "replicas_independent": not dupes,
    }
    verdict["all_pass"] = all(v for v in verdict.values() if isinstance(v, bool))
    result["verdict"] = verdict
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True))
    for key, value in verdict.items():
        print(f"verdict {key}: {value}")
    print("FINAL_ANDERSEN_REPLICAS_JSON", json.dumps({"pooled": result["pooled"], "verdict": verdict}, sort_keys=True))


if __name__ == "__main__":
    main()
