#!/bin/bash -l
#SBATCH --job-name=periodic-tet
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
#SBATCH --output=periodic-tet-alex-%j.out

# Periodic boundary conditions on tetrahedra (newton_elasticity_tet) on 1, 2
# and 4 A100s, built here from COMMIT:
#   1. ctest -R REGEX
#   2. the driver against stresses computed on the CPU: a frame of 336
#      tetrahedra with a full H, everything in double
#   3. alveolar_tet_small.msh, p = 1, 2, 3, best configuration (levels, AMG,
#      linearization data and tangent in float). The mesh is only roughly mirror
#      symmetric: the stresses with periodicity agree with those with symmetry
#      conditions for p = 2, 3, for p = 1 they are compared with the CPU
# The last line is "failed: 0" if all runs finished and the stresses agree.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has COMMIT
#   COMMIT=origin/tet-periodicity
#   MESHES=$HOME/codes/lung_application/meshes
#   RANKS="1 2 4"
#   RUN_TIMEOUT=900   seconds per program run
#   ENV=$HOME/sw/env-alex-a100-float.sh   deal.II and Trilinos with float
#   TEST_DIR=$HOME/codes/periodic-tet-test-<job id> (fixed): source and builds;
#     must not exist yet, nothing is deleted

SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-origin/tet-periodicity}
TEST_DIR=$HOME/codes/periodic-tet-test-${SLURM_JOB_ID:-$$}
MESHES=${MESHES:-$HOME/codes/lung_application/meshes}
REGEX=${REGEX:-"tet_|periodicity_constraints"}
RANKS=${RANKS:-"1 2 4"}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
ENV=${ENV:-$HOME/sw/env-alex-a100-float.sh}
JOBS=${SLURM_CPUS_PER_TASK:-16}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
MESH=$MESHES/alveolar_tet_small.msh
[ -f "$MESH" ] || { echo "no mesh $MESH" >&2; exit 1; }
[ -n "$NUMDIFF_DIR" ] || { echo "NUMDIFF_DIR is not set, the tests would be dropped" >&2; exit 1; }
echo "deal.II $DX_DEALII"
grep -q "define DEAL_II_TRILINOS_WITH_TPETRA_INST_FLOAT" "$DX_DEALII/include/deal.II/base/config.h" \
  || { echo "this deal.II has no Tpetra with float" >&2; exit 1; }

commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1

failed=0

# the driver in double and in float, next to the tests; configured one after
# the other, both link compile_commands.json into the source directory
pids=()
for number in double float; do
  linearization=OFF; [ $number = float ] && linearization=ON
  cmake -S "$TEST_DIR/src/source/newton_elasticity_tet" -B "$TEST_DIR/$number" \
    -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
    -DNEWTON_ELASTICITY_PMG_NUMBER=$number -DNEWTON_ELASTICITY_AMG_NUMBER=$number \
    -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=$linearization > "$TEST_DIR/$number.log" 2>&1 \
    || { cat "$TEST_DIR/$number.log"; echo "cmake failed: $number"; exit 1; }
done
for number in double float; do
  { time cmake --build "$TEST_DIR/$number" --target program; } >> "$TEST_DIR/$number.log" 2>&1 &
  pids+=($!)
done

echo; echo "=============== ctest -R $REGEX"
cmake -S "$TEST_DIR/src/tests" -B "$TEST_DIR/tests" -DDEAL_II_DIR="$DX_DEALII" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=1800 -DTESTSUITE_MPIEXEC=mpiexec \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--oversubscribe;--bind-to;none" > "$TEST_DIR/tests.log" 2>&1 \
  || { cat "$TEST_DIR/tests.log"; exit 1; }
n_periodic=$(ctest --test-dir "$TEST_DIR/tests" -N \
  -R "periodicity_constraints_02|tet_elasticity_operator_08|tet_polynomial_transfer_02|tet_tangent_pmg_0[34]" |
  grep -c "mpirun=")
echo "periodic tests of tetrahedra registered: $n_periodic"
[ "$n_periodic" -ge 14 ] || { echo "expected 14"; failed=$((failed + 1)); }
ctest --test-dir "$TEST_DIR/tests" -j $((JOBS / 4)) --output-on-failure -R "$REGEX" \
  || failed=$((failed + 1))

for pid in "${pids[@]}"; do
  wait $pid || { tail -n 60 "$TEST_DIR"/{double,float}.log; echo "the driver does not compile"; exit 1; }
done
grep real "$TEST_DIR"/{double,float}.log
cd "$TEST_DIR/run" || exit 1

# 4^3 cells without the 2^3 in the middle, mirror symmetric in every direction,
# each cell cut into 6 tetrahedra along a diagonal that is mirrored with it
awk 'BEGIN {
  split("0 0.2 0.5 0.8 1", x, " ")
  for (k = 0; k < 5; ++k) for (j = 0; j < 5; ++j) for (i = 0; i < 5; ++i)
    if (!(i == 2 && j == 2 && k == 2)) {
      id[i, j, k] = ++n
      nodes = nodes n " " x[i + 1] " " x[j + 1] " " x[k + 1] "\n"
    }
  # the paths from corner 0 to corner 7 along the edges: the order of the axes
  split("0 1 2 1 2 0 2 0 1 0 2 1 2 1 0 1 0 2", axis, " ")
  for (k = 0; k < 4; ++k) for (j = 0; j < 4; ++j) for (i = 0; i < 4; ++i)
    if (!((i == 1 || i == 2) && (j == 1 || j == 2) && (k == 1 || k == 2)))
      for (t = 0; t < 6; ++t) {
        # start at the corner towards the middle of the box
        c[0] = (i < 2); c[1] = (j < 2); c[2] = (k < 2)
        mirrored = (c[0] + c[1] + c[2]) % 2
        v[0] = id[i + c[0], j + c[1], k + c[2]]
        for (s = 0; s < 3; ++s) {
          a = axis[3 * t + s + 1]
          c[a] = 1 - c[a]
          v[s + 1] = id[i + c[0], j + c[1], k + c[2]]
        }
        # positive volume
        if ((t < 3) == (mirrored == 1)) { h = v[2]; v[2] = v[3]; v[3] = h }
        cells = cells (++m) " 4 2 1 1 " v[0] " " v[1] " " v[2] " " v[3] "\n"
      }
  printf "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n%s$EndNodes\n", n, nodes
  printf "$Elements\n%d\n%s$EndElements\n", m, cells
}' > frame_tet.msh

# run name number ranks arguments...: output to name.log
run() {
  local name=$1 number=$2 ranks=$3; shift 3
  timeout $RUN_TIMEOUT mpiexec --oversubscribe --bind-to none -np $ranks \
    "$TEST_DIR/$number/program" "$@" --material=ogden --pmg --coarse=amg --macroscopic \
    > $name.log 2>&1
  local status=$?
  if [ $status -ne 0 ]; then
    echo "$name: exit $status"; tail -n 40 $name.log
    failed=$((failed + 1))
  fi
  return $status
}

# P11 P22 P33 of the last load step
stresses() {
  grep "macroscopic: load" $1.log | tail -n 1 |
    awk '{ for (i = 1; i <= NF; ++i) if ($i == "P") print $(i + 1), $(i + 5), $(i + 9) }'
}

# check name tolerance P11 P22 P33
check() {
  echo "$(stresses $1) $3 $4 $5" | awk -v name=$1 -v tol=$2 '
    function rel(p, q) { return (p > q ? p - q : q - p) / (q > 0 ? q : -q) }
    NF == 6 { e = rel($1, $4); if (rel($2, $5) > e) e = rel($2, $5); if (rel($3, $6) > e) e = rel($3, $6)
      found = 1
      printf "%-32s relative difference of P %.1e  %s\n", name, e, (e < tol ? "OK" : "FAILED") }
    END { exit !(found && e < tol) }' || { echo "$1: check failed"; failed=$((failed + 1)); }
}

echo; echo "=============== against the CPU"
H="--periodic --gradient=0.05,0.04,0,0.01,-0.02,0.03,0,0,0.02"
for ranks in $RANKS; do
  for degree in 1 2 3; do
    case $degree in
      1) reference="5.6532591868e+02 3.7317663921e+02 4.7800068811e+02" ;;
      2) reference="3.6987942065e+02 1.6921016379e+02 2.7970720934e+02" ;;
      3) reference="3.5607873100e+02 1.5596255758e+02 2.6626572861e+02" ;;
    esac
    run frame-p$degree-$ranks double $ranks $degree 0 1 0 1e-10 --newton-rel=1e-12 \
      --mesh=frame_tet.msh $H && check frame-p$degree-$ranks 1e-9 $reference
  done
done

echo; echo "=============== periodic against symmetric, times"
BEST="--tangent=float --outer=cg --amg-adaptive=3 --smoothing-degree=5"
for degree in 1 2 3; do
  reference=
  for ranks in $RANKS; do
    for bc in symmetric periodic; do
      flag=; [ $bc = periodic ] && flag=--periodic
      name=alveolar-p$degree-$bc-$ranks
      echo; echo "--------------- $name"
      run $name float $ranks $degree 0 2 0 1e-6 --newton-rel=1e-8 --mesh="$MESH" \
        --stretch=0.1,0.03,-0.05 $BEST $flag &&
        grep -E "^Newton:|periodic:|macroscopic: load|max \|u\||^time:|setup|update:|  CG" $name.log
      if [ $bc = symmetric ]; then
        # of the first run that finished
        reference=${reference:-$(stresses $name)}
      elif [ $degree = 1 ]; then
        check $name 1e-8 2.7913583633e+01 1.7117154801e+01 6.9012202233e+00
      elif [ -n "$reference" ]; then
        check $name 1e-5 $reference
      else
        echo "$name: no symmetric run to compare with"; failed=$((failed + 1))
      fi
    done
  done
done

echo; echo "failed: $failed"
[ $failed -eq 0 ]
