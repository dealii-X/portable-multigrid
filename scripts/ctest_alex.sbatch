#!/bin/bash -l
#SBATCH --job-name=ctest
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --output=ctest-alex-%j.out

# The testsuite (tests/) on two A100s of Alex, from a fresh build directory:
# the mpirun=2 variants get one GPU per rank. Submit from the checkout to test.
#
#   SRC=$SLURM_SUBMIT_DIR          checkout
#   BUILD=$SRC/build-tests-a100    removed and configured anew, named build-tests*
#   JOBS=16                        tests (and their compiles) at the same time
#   REGEX=""                       ctest -R, all tests if empty
#   TIME_LIMIT=1800                seconds per test, compile included
#   ENV=$HOME/sw/env-alex-a100.sh  the modules and paths of the stack, sourced

SRC=${SRC:-$SLURM_SUBMIT_DIR}
BUILD=${BUILD:-$SRC/build-tests-a100}
JOBS=${JOBS:-16}
REGEX=${REGEX:-}
TIME_LIMIT=${TIME_LIMIT:-1800}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

hostname
git -C "$SRC" log -1 --format='%H %s'
git -C "$SRC" status --short --untracked-files=no
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi

case "$(basename "$BUILD")" in
  build-tests*) ;;
  *) echo "not removing BUILD=$BUILD: the name has to match build-tests*" >&2; exit 1 ;;
esac
echo "removing $BUILD"
rm -rf "$BUILD"
# several mpirun=2 tests at once share the slots and the cores
cmake -S "$SRC/tests" -B "$BUILD" \
  -DDEAL_II_DIR="$DX_DEALII" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" \
  -DTEST_TIME_LIMIT="$TIME_LIMIT" \
  -DTESTSUITE_MPIEXEC=mpiexec \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--oversubscribe;--bind-to;none" || exit 1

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
