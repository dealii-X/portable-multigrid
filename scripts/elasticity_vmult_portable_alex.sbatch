#!/bin/bash -l
#SBATCH --job-name=elasticity-vmult-portable
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=elasticity-vmult-portable-alex-%j.out

# vmult_portable (the portable benchmark kernel on the global vectors) next to
# all other vmult variants of performance_tests/elasticity_residual, on one
# A100 (40 GB) of Alex: builds the program from SRC first (on the compute
# node), then runs scripts/elasticity_residual_alex.sbatch with that build.
#
#   SRC=$SLURM_SUBMIT_DIR   the source directory (submit from there)
#   BUILD=$SRC/build-a100
#   MATERIALS="linear svk ogden"
#   DEGREES="1 2 3 4"
#   START_DOFS=1e7, MAX_DOFS=1.6e8, REPS=20, RUN_TIMEOUT=1200
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

SRC=${SRC:-$SLURM_SUBMIT_DIR}
export BUILD=${BUILD:-$SRC/build-a100}
export MATERIALS=${MATERIALS:-"linear svk ogden"}
export DEGREES=${DEGREES:-"1 2 3 4"}
export START_DOFS=${START_DOFS:-1e7}
export MAX_DOFS=${MAX_DOFS:-1.6e8}
export REPS=${REPS:-20}
export RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
export ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
echo "host $(hostname), OMPI_CXX=$OMPI_CXX"
git -C "$SRC" log -1 --format='commit %H (%D)'

cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR="$DX_DEALII" \
  -DPORTABLE_MULTIGRID_DRIVERS=OFF \
  -DELASTICITY_RESIDUAL_MATERIALS="${MATERIALS// /;}" \
  -DELASTICITY_RESIDUAL_DEGREES="${DEGREES// /;}" || exit 1
cmake --build "$BUILD" --target performance_tests.elasticity_residual -j 16 || exit 1

PROGRAM=$BUILD/performance_tests/elasticity_residual/program
cuobjdump --list-elf "$PROGRAM" | grep -q sm_80 || { echo "no sm_80 code in $PROGRAM"; exit 1; }

bash "$SRC/scripts/elasticity_residual_alex.sbatch"
