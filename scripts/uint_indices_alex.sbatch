#!/bin/bash -l
#SBATCH --job-name=uint-indices
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=uint-indices-alex-%j.out

# Before/after comparison of ElasticityOperator without Portable::MatrixFree
# and with 32 bit DoF indices: elasticity_residual of BEFORE and AFTER, built
# here, run in turn on the same A100. vmult_dealii is the same in both: the
# control. Then the largest sizes of AFTER, which BEFORE cannot hold.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has both commits
#   TEST_DIR=$HOME/codes/uint-indices-test-$SLURM_JOB_ID   sources and builds of
#     both; must not exist yet, nothing is deleted. Not called WORK: the login
#     profile on Alex sets that to the work directory.

BEFORE=${BEFORE:-429e049}
AFTER=${AFTER:-origin/elasticity-uint-indices}
SRC=${SRC:-$SLURM_SUBMIT_DIR}
TEST_DIR=${TEST_DIR:-$HOME/codes/uint-indices-test-${SLURM_JOB_ID:-$$}}
MATERIALS=${MATERIALS:-"linear svk ogden"}
DEGREES=${DEGREES:-"2 3"}
REPEATS=${REPEATS:-2}
REPS=${REPS:-20}

source "$HOME/sw/env-alex-a100.sh"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
grep "DEAL_II_WITH_64BIT_INDICES" "$DX_DEALII/include/deal.II/base/config.h"

mkdir "$TEST_DIR" || exit 1
for name in before after; do
  commit=$BEFORE; [ $name = after ] && commit=$AFTER
  mkdir "$TEST_DIR/$name" || exit 1
  git -C "$SRC" archive $commit | tar -x -C "$TEST_DIR/$name" || exit 1
  echo "$name: $(git -C "$SRC" log -1 --format='%H %s' $commit)"
  cmake -S "$TEST_DIR/$name/performance_tests/elasticity_residual" -B "$TEST_DIR/$name/build" \
    -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
    -DELASTICITY_RESIDUAL_MATERIALS="${MATERIALS// /;}" \
    -DELASTICITY_RESIDUAL_DEGREES="${DEGREES// /;}" || exit 1
  cmake --build "$TEST_DIR/$name/build" --target program -j 16 || exit 1
done

failed=0
EXTRA=()
# run material degree dofs names...
run() {
  local material=$1 degree=$2 dofs=$3 name; shift 3
  for name in "$@"; do
    echo; echo "=============== $name, $material, degree $degree, target $dofs DoFs"
    timeout 1200 "$TEST_DIR/$name/build/program" $degree $dofs $REPS 0 $material "${EXTRA[@]}"
    local status=$?
    echo "exit $status"
    [ $status -ne 0 ] && failed=1
  done
}

for degree in $DEGREES; do
  # 4.2e6 cells (degree 2), 1.0e6 cells (degree 3): all variants fit with the
  # stored linearization data
  sizes="1.6e7 1e8"; [ $degree = 3 ] && sizes="1.6e7 8.5e7"
  for material in $MATERIALS; do
    for dofs in $sizes; do
      for ((r = 0; r < REPEATS; ++r)); do
        # alternate the order
        if ((r % 2)); then run $material $degree $dofs after before
        else run $material $degree $dofs before after; fi
      done
    done
  done
done

# the largest sizes, the operator's own variants only
EXTRA=("" operator)
run linear 2 2e8 after
run linear 3 1.7e8 after
run linear 3 3.4e8 after
run svk 3 1.7e8 after

echo; echo "failed runs: $failed"
exit $failed
