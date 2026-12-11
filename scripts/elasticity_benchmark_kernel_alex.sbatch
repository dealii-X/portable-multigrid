#!/bin/bash -l
#SBATCH --job-name=elasticity-benchmark-kernel
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=elasticity-benchmark-kernel-alex-%j.out

# The linear elasticity kernel of the dealii-X benchmarks against its portable
# successor (performance_tests/elasticity_benchmark_kernel, kernel benchmark
# or portable) on one A100 (40 GB) of Alex: element-local data, double and
# float, n_q_points_1d = degree + 1 and degree + 2, on doubling numbers of
# elements until a run fails or MAX_ELEMENTS. Both kernels run on the same
# data one after the other, each with its own default number of teams.
# Builds the program first (on the compute node).
#
#   SRC=$SLURM_SUBMIT_DIR   the source directory (submit from there)
#   BUILD=$SRC/build-a100
#   DEGREES="1 2 3 4 5 6"
#   NUMBERS="double float"
#   START_ELEMENTS=4096
#   MAX_ELEMENTS=262144
#   REPS=20            repetitions per run (min and median printed)
#   RUN_TIMEOUT=600    seconds per program run
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

SRC=${SRC:-$SLURM_SUBMIT_DIR}
BUILD=${BUILD:-$SRC/build-a100}
DEGREES=${DEGREES:-"1 2 3 4 5 6"}
NUMBERS=${NUMBERS:-"double float"}
START_ELEMENTS=${START_ELEMENTS:-4096}
MAX_ELEMENTS=${MAX_ELEMENTS:-262144}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-600}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
echo "host $(hostname), OMPI_CXX=$OMPI_CXX"
git -C "$SRC" log -1 --format='commit %H (%D)'

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR="$DX_DEALII" \
    -DPORTABLE_MULTIGRID_DRIVERS=OFF || exit 1
fi
cmake --build "$BUILD" --target performance_tests.elasticity_benchmark_kernel -j 16 || exit 1

PROGRAM=$BUILD/performance_tests/elasticity_benchmark_kernel/program
cuobjdump --list-elf "$PROGRAM" | grep -q sm_80 || { echo "no sm_80 code in $PROGRAM"; exit 1; }
ldd "$PROGRAM" | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

summary=""
for number in $NUMBERS; do
  for degree in $DEGREES; do
    for n_q in $((degree + 1)) $((degree + 2)); do
      elements=$START_ELEMENTS
      while [ $elements -le $MAX_ELEMENTS ]; do
        failed=0
        for kernel in benchmark portable; do
          echo
          echo "=============== $kernel, $number, degree $degree, n_q_points_1d $n_q, $elements elements"
          timeout $RUN_TIMEOUT "$PROGRAM" $degree $n_q $elements $REPS 0 $kernel $number
          status=$?
          summary="$summary\n$kernel $number degree $degree n_q $n_q elements $elements: exit $status"
          [ $status -ne 0 ] && failed=1
        done
        if [ $failed -ne 0 ]; then
          echo "$number degree $degree n_q $n_q: a run failed at $elements elements, next one"
          break
        fi
        elements=$((2 * elements))
      done
    done
  done
done

echo
echo "=============== summary"
echo -e "$summary"
