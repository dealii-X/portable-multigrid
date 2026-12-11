#!/bin/bash -l
#SBATCH --job-name=laplace-batch-sweep
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=laplace-batch-sweep-alex-%j.out

# The vmult variants of performance_tests/abstracted_batched_laplace (BK3 and
# the batched FEEvaluation ones) on the deformed doubling mesh of one size per
# degree, timed for every cells_per_batch in BATCHES (0 = the current rule) on
# the same mesh and operator, on one A100 (40 GB) of Alex: the data for a
# batch-size rule. The size is the one mesh in [MIN_DOFS, 2 MIN_DOFS), MIN_DOFS
# per degree: the deformed mesh stores the inverse Jacobian per quadrature
# point, 72 (p+1)^3/p^3 bytes per DoF and MatrixFree object (p = 1: 576 B), so
# p = 1 and 2 need smaller meshes. Builds the program first (on the compute
# node). Submit from the source directory or set SRC.
#
#   SRC=$SLURM_SUBMIT_DIR   BUILD=$SRC/build-a100
#   DEGREES="1 2 3 4 5 6"   BATCHES="0,1,2,3,4,5,6,7,8,12,14,16,24,32"
#   MIN_DOFS_1=5000000   MIN_DOFS_2=10000000   MIN_DOFS=20000000 (p >= 3)
#   RUN_TIMEOUT=3600
#   ENV=$HOME/sw/env-alex-a100.sh

SRC=${SRC:-$SLURM_SUBMIT_DIR}
BUILD=${BUILD:-$SRC/build-a100}
DEGREES=${DEGREES:-"1 2 3 4 5 6"}
BATCHES=${BATCHES:-"0,1,2,3,4,5,6,7,8,12,14,16,24,32"}
MIN_DOFS_1=${MIN_DOFS_1:-5000000}
MIN_DOFS_2=${MIN_DOFS_2:-10000000}
MIN_DOFS=${MIN_DOFS:-20000000}
RUN_TIMEOUT=${RUN_TIMEOUT:-3600}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
echo "host $(hostname), OMPI_CXX=$OMPI_CXX"
git -C "$SRC" log -1 --format='commit %H (%D)'

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR="$DX_DEALII" \
    -DPORTABLE_MULTIGRID_DRIVERS=OFF || exit 1
fi
cmake --build "$BUILD" --target performance_tests.abstracted_batched_laplace -j 16 || exit 1

PROGRAM=$BUILD/performance_tests/abstracted_batched_laplace/program
cuobjdump --list-elf "$PROGRAM" | grep -q sm_80 || { echo "no sm_80 code in $PROGRAM"; exit 1; }
ldd $PROGRAM | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

summary=""
for degree in $DEGREES; do
  case $degree in
    1) min_dofs=$MIN_DOFS_1 ;;
    2) min_dofs=$MIN_DOFS_2 ;;
    *) min_dofs=$MIN_DOFS ;;
  esac
  echo
  echo "=============== degree $degree, cells_per_batch $BATCHES"
  timeout $RUN_TIMEOUT $PROGRAM 3 $degree $min_dofs $((2 * min_dofs)) d d $BATCHES
  status=$?
  summary="$summary\ndegree $degree: exit $status"
done

echo
echo "=============== summary"
echo -e "$summary"
