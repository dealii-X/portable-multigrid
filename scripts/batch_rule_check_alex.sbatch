#!/bin/bash -l
#SBATCH --job-name=batch-rule-check
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=batch-rule-check-alex-%j.out

# The default batch size (cells_per_batch 0, batched::default_batch_size())
# against the old defaults on one A100 (40 GB) of Alex:
#  - performance_tests/abstracted_batched_laplace, p = 1..6, all variants for
#    LAPLACE_BATCHES on one mesh per degree; the batch-0 row should match the
#    row of the new default (16 14 4 5 3 2), old defaults 32 11 4 2 1 1;
#  - performance_tests/elasticity_residual, linear svk ogden, p = 1..4, one run
#    with batch 0 (new: 8 7 2 5) and one with the old default (22 6 2 1).
# Builds both programs first (on the compute node). Submit from the source
# directory or set SRC.
#
#   SRC=$SLURM_SUBMIT_DIR   BUILD=$SRC/build-a100
#   LAPLACE_DEGREES="1 2 3 4 5 6"   LAPLACE_BATCHES="0,1,2,3,4,5,11,14,16,32"
#   MIN_DOFS_1=5000000   MIN_DOFS_2=10000000   MIN_DOFS=20000000 (p >= 3)
#   MATERIALS="linear svk ogden"   DEGREES="1 2 3 4"   DOFS=2e7   REPS=20
#   RUN_TIMEOUT=1800
#   ENV=$HOME/sw/env-alex-a100.sh

SRC=${SRC:-$SLURM_SUBMIT_DIR}
BUILD=${BUILD:-$SRC/build-a100}
LAPLACE_DEGREES=${LAPLACE_DEGREES:-"1 2 3 4 5 6"}
LAPLACE_BATCHES=${LAPLACE_BATCHES:-"0,1,2,3,4,5,11,14,16,32"}
MIN_DOFS_1=${MIN_DOFS_1:-5000000}
MIN_DOFS_2=${MIN_DOFS_2:-10000000}
MIN_DOFS=${MIN_DOFS:-20000000}
MATERIALS=${MATERIALS:-"linear svk ogden"}
DEGREES=${DEGREES:-"1 2 3 4"}
DOFS=${DOFS:-2e7}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
echo "host $(hostname), OMPI_CXX=$OMPI_CXX"
git -C "$SRC" log -1 --format='commit %H (%D)'

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR="$DX_DEALII" \
    -DPORTABLE_MULTIGRID_DRIVERS=OFF || exit 1
fi
cmake --build "$BUILD" --target performance_tests.abstracted_batched_laplace \
  performance_tests.elasticity_residual -j 16 || exit 1

LAPLACE=$BUILD/performance_tests/abstracted_batched_laplace/program
ELASTICITY=$BUILD/performance_tests/elasticity_residual/program
for program in $LAPLACE $ELASTICITY; do
  cuobjdump --list-elf "$program" | grep -q sm_80 || { echo "no sm_80 code in $program"; exit 1; }
done
ldd $LAPLACE | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

summary=""
for degree in $LAPLACE_DEGREES; do
  case $degree in
    1) min_dofs=$MIN_DOFS_1 ;;
    2) min_dofs=$MIN_DOFS_2 ;;
    *) min_dofs=$MIN_DOFS ;;
  esac
  echo
  echo "=============== laplace, degree $degree, cells_per_batch $LAPLACE_BATCHES"
  timeout $RUN_TIMEOUT $LAPLACE 3 $degree $min_dofs $((2 * min_dofs)) d d $LAPLACE_BATCHES
  summary="$summary\nlaplace degree $degree: exit $?"
done

old_default=(0 22 6 2 1)
for material in $MATERIALS; do
  for degree in $DEGREES; do
    for batch in 0 ${old_default[$degree]}; do
      echo
      echo "=============== $material, degree $degree, cells_per_batch $batch, target $DOFS DoFs"
      timeout $RUN_TIMEOUT $ELASTICITY $degree $DOFS $REPS $batch $material
      summary="$summary\n$material degree $degree batch $batch: exit $?"
    done
  done
done

echo
echo "=============== summary"
echo -e "$summary"
