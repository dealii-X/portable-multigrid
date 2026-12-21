#!/bin/bash -l
#SBATCH --job-name=periodic-elasticity
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
#SBATCH --output=periodic-elasticity-alex-%j.out

# Periodic boundary conditions of the elasticity operator, the p-multigrid, the
# AMG and the Newton driver on 1, 2 and 4 A100s, built here from COMMIT:
#   1. ctest -R REGEX
#   2. the driver against stresses computed on the CPU, 1 rank: a frame with
#      exact mirror symmetry, periodic and with symmetry conditions (the same
#      solution), a full H, and alveolar_hex_small.msh
#   3. times and device memory on alveolar_hex_small.msh and alveolar_hex.msh;
#      both are mirror symmetric: periodic and symmetric stresses agree. Their
#      periodic faces are rotated against each other, unlike those of 2.
# The last line is "failed: 0" if all runs finished and the stresses agree.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has COMMIT
#   COMMIT=origin/periodic-boundary-conditions
#   TEST_DIR=$HOME/codes/periodic-elasticity-test-$SLURM_JOB_ID   source and
#     builds; must not exist yet, nothing is deleted. Not called WORK: the
#     login profile on Alex sets that to the work directory.
#   MESHES=$SRC/performance_tests/elasticity_residual/meshes
#   RANKS="1 2 4"
#   RUN_TIMEOUT=1200   seconds per program run
#   ENV=$HOME/sw/env-alex-a100.sh

SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-origin/periodic-boundary-conditions}
TEST_DIR=${TEST_DIR:-$HOME/codes/periodic-elasticity-test-${SLURM_JOB_ID:-$$}}
MESHES=${MESHES:-$SRC/performance_tests/elasticity_residual/meshes}
REGEX=${REGEX:-"periodicity_constraints|elasticity_operator|transfer|tangent_pmg"}
RANKS=${RANKS:-"1 2 4"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}
JOBS=${SLURM_CPUS_PER_TASK:-16}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
for mesh in alveolar_hex_small alveolar_hex; do
  [ -f "$MESHES/$mesh.msh" ] || { echo "no mesh $MESHES/$mesh.msh" >&2; exit 1; }
done

commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1

failed=0

# the driver is one file: compile it next to the tests
cmake -S "$TEST_DIR/src/source/newton_elasticity" -B "$TEST_DIR/newton" \
  -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release > "$TEST_DIR/newton.log" 2>&1 \
  || { cat "$TEST_DIR/newton.log"; exit 1; }
(time cmake --build "$TEST_DIR/newton" --target program) >> "$TEST_DIR/newton.log" 2>&1 &
newton_build=$!

echo; echo "=============== ctest -R $REGEX"
cmake -S "$TEST_DIR/src/tests" -B "$TEST_DIR/tests" -DDEAL_II_DIR="$DX_DEALII" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=1800 -DTESTSUITE_MPIEXEC=mpiexec \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--oversubscribe;--bind-to;none" > "$TEST_DIR/tests.log" 2>&1 \
  || { cat "$TEST_DIR/tests.log"; exit 1; }
n_periodic=$(ctest --test-dir "$TEST_DIR/tests" -N -R "periodicity_constraints|elasticity_operator_1[45]|pmg_vector_transfer_03|/tangent_pmg_01" |
  grep -c "mpirun=")
echo "periodic tests registered: $n_periodic"
[ "$n_periodic" -ge 10 ] || { echo "expected 10"; failed=$((failed + 1)); }
ctest --test-dir "$TEST_DIR/tests" -j $((JOBS / 2)) --output-on-failure -R "$REGEX" \
  || failed=$((failed + 1))

wait $newton_build || { cat "$TEST_DIR/newton.log"; echo "the driver does not compile"; exit 1; }
grep real "$TEST_DIR/newton.log"
cd "$TEST_DIR/run" || exit 1

# 4^3 cells without the 2^3 in the middle, mirror symmetric in every direction
awk 'BEGIN {
  split("0 0.2 0.5 0.8 1", x, " ")
  for (k = 0; k < 5; ++k) for (j = 0; j < 5; ++j) for (i = 0; i < 5; ++i)
    if (!(i == 2 && j == 2 && k == 2)) {
      id[i, j, k] = ++n
      nodes = nodes n " " x[i + 1] " " x[j + 1] " " x[k + 1] "\n"
    }
  for (k = 0; k < 4; ++k) for (j = 0; j < 4; ++j) for (i = 0; i < 4; ++i)
    if (!((i == 1 || i == 2) && (j == 1 || j == 2) && (k == 1 || k == 2))) {
      cells = cells (++m) " 5 2 1 1"
      for (c = 0; c < 2; ++c)
        cells = cells " " id[i, j, k + c] " " id[i + 1, j, k + c] " " id[i + 1, j + 1, k + c] " " id[i, j + 1, k + c]
      cells = cells "\n"
    }
  printf "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n%s$EndNodes\n", n, nodes
  printf "$Elements\n%d\n%s$EndElements\n", m, cells
}' > frame.msh

# run name ranks arguments...: output to name.log
run() {
  local name=$1 ranks=$2; shift 2
  timeout $RUN_TIMEOUT mpiexec --oversubscribe --bind-to none -np $ranks "$TEST_DIR/newton/program" "$@" \
    --material=ogden --pmg --coarse=amg --macroscopic > $name.log 2>&1
  local status=$?
  if [ $status -ne 0 ]; then
    echo "$name: exit $status"; tail -n 40 $name.log
    failed=$((failed + 1))
  fi
  return $status
}

# check name tolerance P11 P22 P33: of the last load step
check() {
  grep "macroscopic: load" $1.log | tail -n 1 | awk -v name=$1 -v tol=$2 -v a=$3 -v b=$4 -v c=$5 '
    function rel(p, q) { return (p > q ? p - q : q - p) / q }
    { for (i = 1; i <= NF; ++i) if ($i == "P") {
        e = rel($(i + 1), a); if (rel($(i + 5), b) > e) e = rel($(i + 5), b)
        if (rel($(i + 9), c) > e) e = rel($(i + 9), c)
        found = 1
        printf "%-32s relative difference of P %.1e  %s\n", name, e, (e < tol ? "OK" : "FAILED") } }
    END { exit !(found && e < tol) }' || { echo "$1: check failed"; failed=$((failed + 1)); }
}

echo; echo "=============== against the CPU"
SOLVER="2 0 1e-10 0 --newton-rel=1e-12"
DIAG="--stretch=0.1,0.03,-0.05"
for ranks in $RANKS; do
  for bc in symmetric periodic; do
    flag=; [ $bc = periodic ] && flag=--periodic
    run frame-p2-$bc-$ranks $ranks 2 1 $SOLVER --mesh=frame.msh $DIAG $flag &&
      check frame-p2-$bc-$ranks 1e-9 5.8869547878e+02 3.7767759354e+02 1.6968232322e+02
    run frame-p3-$bc-$ranks $ranks 3 1 $SOLVER --mesh=frame.msh $DIAG $flag &&
      check frame-p3-$bc-$ranks 1e-9 5.8208951196e+02 3.7101933447e+02 1.6280526565e+02
  done
  run frame-p2-full-H-$ranks $ranks 2 1 $SOLVER --mesh=frame.msh --periodic \
    --gradient=0.1,0.2,0,0.05,-0.05,0.1,0,0,0.05 &&
    check frame-p2-full-H-$ranks 1e-9 6.7674382658e+02 2.7183031483e+02 4.8985704344e+02
  run small-p1-periodic-$ranks $ranks 1 0 2 0 1e-8 0 --newton-rel=1e-9 \
    --mesh="$MESHES/alveolar_hex_small.msh" --stretch=0.1,0,0 --periodic &&
    check small-p1-periodic-$ranks 1e-8 3.0378735422e+01 1.5867316719e+01 1.5868220525e+01
done

echo; echo "=============== times"
for mesh in "alveolar_hex_small 2" "alveolar_hex 2" "alveolar_hex 4"; do
  set -- $mesh
  for ranks in $RANKS; do
    stresses=
    for bc in symmetric periodic; do
      flag=; [ $bc = periodic ] && flag=--periodic
      name=$1-p$2-$bc-$ranks
      echo; echo "--------------- $name"
      run $name $ranks $2 0 2 0 1e-6 0 --newton-rel=1e-6 --mesh="$MESHES/$1.msh" \
        --stretch=0.1,0,0 --device-memory $flag &&
        grep -E "^Newton:|periodic:|macroscopic: load|max \|u\||^time:|setup|update:|  CG|device memory, rank 0" $name.log
      # against the symmetric run; Newton stops at 1e-6
      if [ $bc = symmetric ]; then
        stresses=$(grep "macroscopic: load" $name.log | tail -n 1 |
          awk '{ for (i = 1; i <= NF; ++i) if ($i == "P") print $(i + 1), $(i + 5), $(i + 9) }')
      elif [ -n "$stresses" ]; then
        check $name 1e-5 $stresses
      else
        echo "$name: no symmetric run to compare with"; failed=$((failed + 1))
      fi
    done
  done
done

echo; echo "failed: $failed"
[ $failed -eq 0 ]
