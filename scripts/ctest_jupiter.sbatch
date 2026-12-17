#!/bin/bash
#SBATCH --job-name=ctest
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=ctest-jupiter-%j.out

# The testsuite (tests/) on one GH200 node of JUPITER, from a fresh build
# directory. The mpirun=N variants run as srun steps of this job; steps that
# do not fit next to the running ones wait. Submit from the checkout to test.
#
#   SRC=$SLURM_SUBMIT_DIR                  checkout
#   BUILD=$SRC/build-tests-jupiter         removed and configured anew, named build-tests*
#   DEAL_II_DIR=$WORK/dealii/dealii-master (scripts/jupiter/env.sh)
#   NUMDIFF_DIR=$WORK/sw                   numdiff is not on PATH
#   JOBS=32                                tests (and their compiles) at the same time
#   REGEX=""                               ctest -R, all tests if empty
#   TIME_LIMIT=1800                        seconds per test, compile included

SRC=${SRC:-$SLURM_SUBMIT_DIR}
BUILD=${BUILD:-$SRC/build-tests-jupiter}
NUMDIFF_DIR=${NUMDIFF_DIR:-$WORK/sw}
JOBS=${JOBS:-32}
REGEX=${REGEX:-}
TIME_LIMIT=${TIME_LIMIT:-1800}

source "$SRC/scripts/jupiter/env.sh" "${DEAL_II_DIR:-$WORK/dealii/dealii-master}"
export UCX_NUM_PPN=4
# mpicxx compiles through the nvcc_wrapper of deal.II's Kokkos
export OMPI_CC=gcc
if [ -n "$kokkos_lib" ]; then
  export OMPI_CXX=$(dirname "$kokkos_lib")/bin/nvcc_wrapper
fi

hostname
git -C "$SRC" log -1 --format='%H %s'
git -C "$SRC" status --short --untracked-files=no
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "OMPI_CXX=$OMPI_CXX"
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX is not an nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi

case "$(basename "$BUILD")" in
  build-tests*) ;;
  *) echo "not removing BUILD=$BUILD: the name has to match build-tests*" >&2; exit 1 ;;
esac
echo "removing $BUILD"
rm -rf "$BUILD"
cmake -S "$SRC/tests" -B "$BUILD" \
  -DDEAL_II_DIR="$DEAL_II_DIR" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" \
  -DTEST_TIME_LIMIT="$TIME_LIMIT" \
  -DTESTSUITE_MPIEXEC=srun \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--mpi=pspmix;--cpu-bind=cores;--gpu-bind=closest" || exit 1

# without numdiff deal.II drops every output test without an error
numdiff=$(sed -n 's/^NUMDIFF_EXECUTABLE:[A-Z]*=//p' "$BUILD/CMakeCache.txt")
echo "NUMDIFF_EXECUTABLE=$numdiff"
if [ ! -x "$numdiff" ]; then
  echo "no numdiff, the output tests would be dropped" >&2
  exit 1
fi
n_tests=$(ctest --test-dir "$BUILD" -N ${REGEX:+-R "$REGEX"} | sed -n 's/^Total Tests: //p')
echo "tests registered: $n_tests"
if [ "${n_tests:-0}" -eq 0 ]; then
  echo "no tests registered" >&2
  exit 1
fi

TIMEFORMAT="ctest wall time %R s"
time ctest --test-dir "$BUILD" -j "$JOBS" --output-on-failure ${REGEX:+-R "$REGEX"}
status=$?
echo "ctest exit $status"
exit $status
