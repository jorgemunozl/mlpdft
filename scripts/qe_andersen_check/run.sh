#!/usr/bin/env bash
# Andersen thermostat check: build pw.x at a pinned QE develop commit, stock
# and with andersen_fix.patch, then run short MD of an 8-atom Si cell with
# both builds and compare configurational temperatures (analyse.py).
# Needs a Debian/Ubuntu CPU machine with root (apt) and >= 16 vCPUs.
set -euo pipefail

QE_COMMIT=087cb6c75f59dff01b2fd4ed984cc2624105e689   # develop, 2026-12-15
PSEUDO_URL=https://pseudopotentials.quantum-espresso.org/upf_files/Si.pz-vbc.UPF
PSEUDO_SHA256=${PSEUDO_SHA256:-}
NSTEP=${NSTEP:-25000}
MD_SECONDS=${MD_SECONDS:-2700}      # pw.x max_seconds per MD run (all run at once)

here=$(cd "$(dirname "$0")" && pwd)
run_id=${ORX_RUN_ID:-manual}
out="${PWD}/run_outputs/${run_id}"
work="${QE_CHECK_ROOT:-${HOME}/qe_andersen_check}"
mkdir -p "$out" "$work"
report() { printf '::orx:: %s\n' "$1"; }
report '{"plan":[{"phase":"install"},{"phase":"build","of":2,"unit":"builds"},{"phase":"regression","of":4,"unit":"runs"},{"phase":"md","of":45,"unit":"min"},{"phase":"analyse"}]}'

report '{"phase":"install"}'
export DEBIAN_FRONTEND=noninteractive
if ! command -v mpif90 >/dev/null || ! command -v cmake >/dev/null; then
  apt-get update -q
  apt-get install -y -q --no-install-recommends gfortran gcc g++ make cmake git wget ca-certificates \
    libopenmpi-dev openmpi-bin libfftw3-dev libopenblas-dev liblapack-dev python3 pkg-config >/dev/null
fi
gfortran --version | head -1
mpirun --version | head -1
nproc

report '{"phase":"build","step":0}'
cd "$work"
if [[ ! -d q-e/.git ]]; then
  git clone -q --filter=blob:none --no-checkout https://gitlab.com/QEF/q-e.git q-e
fi
cd q-e
git checkout -q -f "$QE_COMMIT"
git checkout -q -- PW/src/dynamics_module.f90
git log -1 --format='QE commit %H %cd %s'
jobs=$(nproc)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQE_ENABLE_MPI=ON -DQE_ENABLE_OPENMP=OFF \
  -DQE_ENABLE_SCALAPACK=OFF -DCMAKE_Fortran_COMPILER=mpif90 -DCMAKE_C_COMPILER=mpicc > "$out/cmake.log" 2>&1 \
  || { tail -40 "$out/cmake.log"; exit 1; }
cmake --build build -j "$jobs" --target pw > "$out/build_stock.log" 2>&1 || { tail -60 "$out/build_stock.log"; exit 1; }
cp build/bin/pw.x "$work/pw_stock.x"
report '{"step":1}'
git apply --check "$here/andersen_fix.patch"
git apply "$here/andersen_fix.patch"
git diff --stat
cmake --build build -j "$jobs" --target pw > "$out/build_patched.log" 2>&1 || { tail -60 "$out/build_patched.log"; exit 1; }
cp build/bin/pw.x "$work/pw_patched.x"
git diff > "$out/applied.patch"
git checkout -q -- PW/src/dynamics_module.f90
report '{"step":2}'
sha256sum "$work"/pw_stock.x "$work"/pw_patched.x

mkdir -p "$work/pseudo"
[[ -s "$work/pseudo/Si.pz-vbc.UPF" ]] || wget -q -O "$work/pseudo/Si.pz-vbc.UPF" "$PSEUDO_URL"
sha256sum "$work/pseudo/Si.pz-vbc.UPF"
[[ -z "$PSEUDO_SHA256" ]] || printf '%s  %s\n' "$PSEUDO_SHA256" "$work/pseudo/Si.pz-vbc.UPF" | sha256sum --check

ncpu=$(nproc)   # before OMP_NUM_THREADS=1, which nproc obeys
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMP_NUM_THREADS=1
mpi=(mpirun --bind-to none --mca btl_vader_single_copy_mechanism none --oversubscribe)
runs="$work/runs/$run_id"
rm -rf "$runs"
mkdir -p "$runs"/{stock,patched}
cases=$(python3 "$here/make_inputs.py" "$runs/inputs" "$work/pseudo" "$NSTEP" "$MD_SECONDS")
echo "cases: $cases"

report '{"phase":"regression","step":0}'
n=0
for build in stock patched; do
  for c in reg_verlet_nve reg_vv_nve; do
    (cd "$runs/$build" && "${mpi[@]}" -np 4 "$work/pw_$build.x" -in "../inputs/$c.in" > "$c.out" 2>&1) \
      || { echo "regression $build/$c failed:"; tail -20 "$runs/$build/$c.out"; }
    n=$((n + 1)); report "{\"step\":$n}"
  done
done

# Replicas: REPLICAS independent copies each of the patched nraise=1 runs at
# 300 K, one MPI rank each. pw.x seeds randy from the clock, so launches are
# staggered and the analysis checks that no two replicas share a trajectory.
REPLICAS=${REPLICAS:-8}
md_runs=()
for r in $(seq 1 "$REPLICAS"); do
  for base in vv_n1_300K verlet_n1_300K; do
    sed "s/${base}/${base}_r${r}/g" "$runs/inputs/${base}.in" > "$runs/inputs/${base}_r${r}.in"
    md_runs+=("${base}_r${r}")
  done
done
echo "MD: ${#md_runs[@]} patched runs on $ncpu vCPUs, 1 MPI rank each, nstep $NSTEP, max_seconds $MD_SECONDS"
report '{"phase":"md","step":0}'
pids=()
for c in "${md_runs[@]}"; do
  (cd "$runs/patched" && "${mpi[@]}" -np 1 "$work/pw_patched.x" -in "../inputs/$c.in" > "$c.out" 2>&1) &
  pids+=($!)
  sleep 1.37
done
start=$SECONDS
while true; do
  alive=0
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  done_steps=$(grep -c '^!' "$runs/patched/vv_n1_300K_r1.out" 2>/dev/null || true)
  report "{\"step\":$(( (SECONDS - start) / 60 )),\"m\":{\"steps_patched_vv_r1\":${done_steps:-0},\"running\":$alive}}"
  (( alive == 0 )) && break
  sleep 60
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "MD runs finished, $fail with a non-zero exit (max_seconds stops exit 0)"
for f in "$runs"/*/*.out; do printf '%s: %s SCF, last: %s\n' "$f" "$(grep -c '^!' "$f")" "$(grep -E 'JOB DONE|Maximum CPU time exceeded|Error' "$f" | tail -1)"; done

report '{"phase":"analyse"}'
python3 "$here/analyse_replicas.py" "$runs/patched" "$REPLICAS" "$out/andersen_replicas.json"
tar -czf "$out/pw_outputs.tar.gz" -C "$runs" inputs stock patched
echo "Outputs: $out"
