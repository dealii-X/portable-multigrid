#!/bin/bash -l
#SBATCH --job-name=tet-tests
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=tet-tests-alex-%j.out

# The tests of the testsuite (tests/) for tetrahedra on one A100 of Alex:
# ctest builds the selected tests and runs them, the mpirun=N variants with
# N ranks on the one GPU.
#
#   TESTS=tet          regular expression of ctest -R
#                      (tet_polynomial_transfer: the p-transfer only)
#   JOBS=4             tests built and run at once
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
TESTS=${TESTS:-tet}
JOBS=${JOBS:-4}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

nvidia-smi --query-gpu=name,memory.total --format=csv

# picks up new tests
cmake "$BUILD" > /dev/null

ctest --test-dir "$BUILD" -R "$TESTS" -j "$JOBS" --output-on-failure
