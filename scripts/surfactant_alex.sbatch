#!/bin/bash -l
#SBATCH --job-name=surfactant
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=surfactant-alex-%j.out

# Surface tension with the Wiechert surfactant (PR #119) on one A100 of
# Alex: the tests of the surface tension operator, then newton_elasticity on
# the small alveolar mesh (Ogden, stretch 0.1, p-multigrid + MueLu, CG) with
# one rank per run:
#   none       the material alone, the baseline of the cost
#   wiechert   10 load + 5 hold steps (pc02, 16 ranks, p = 1: 36 Newton / 873 CG)
#   cycle      wiechert + one cycle of the alveolar pressure, p0 = p1 = 300,
#              T = 4, 10 + 40 steps (pc02, p = 1: 113 Newton / 2425 CG)
# Builds the tests and the driver first; the peak of the GPU memory is
# printed per run.
#
#   SOURCE=$HOME/codes/dealiiX-surfactant   the checkout of the PR
#   BUILD=$SOURCE/build-a100
#   MESH=$HOME/codes/dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh
#   DEGREES="1 2"
#   CASES="none wiechert cycle"
#   TESTS="surface_tension_operator|surfactant"   regular expression of ctest -R
#   OPTIONS="--pmg --coarse=amg --outer=cg --amg-adaptive=1e9 --newton-rel=1e-6"
#   RUN_TIMEOUT=2400   seconds per program run
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

SOURCE=${SOURCE:-$HOME/codes/dealiiX-surfactant}
BUILD=${BUILD:-$SOURCE/build-a100}
MESH=${MESH:-$HOME/codes/dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh}
DEGREES=${DEGREES:-"1 2"}
CASES=${CASES:-"none wiechert cycle"}
TESTS=${TESTS:-"surface_tension_operator|surfactant"}
OPTIONS=${OPTIONS:-"--pmg --coarse=amg --outer=cg --amg-adaptive=1e9 --newton-rel=1e-6"}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

hostname
echo "OMPI_CXX=$OMPI_CXX"
git -C "$SOURCE" log -1 --format='%h %s'
md5sum "$MESH"
nvidia-smi --query-gpu=name,memory.total --format=csv

cmake -S "$SOURCE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -Ddeal.II_DIR="$DX_DEALII/lib/cmake/deal.II" \
  -DPORTABLE_MULTIGRID_BENCHMARKS=OFF > /dev/null || exit 1
make -C "$BUILD" -j 4 source.newton_elasticity || exit 1

PROGRAM=$BUILD/source/newton_elasticity/program
echo "sm_80 cubins in the driver: $(cuobjdump --list-elf "$PROGRAM" | grep -c sm_80)"

echo
echo "=============== tests"
ctest --test-dir "$BUILD" -R "$TESTS" -j 4 --output-on-failure

SAMPLES=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$SAMPLES" &
SAMPLER=$!

summary=""
run()
{
  local name=$1
  shift
  local start_line=$(wc -l < "$SAMPLES")
  echo
  echo "=============== $name"
  timeout $RUN_TIMEOUT "$@"
  local status=$?
  local peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
  echo "peak GPU memory during the run: $peak MiB (of 40960)"
  summary="$summary\n$name: exit $status, peak $peak MiB"
}

COMMON="--mesh=$MESH --stretch=0.1,0,0 --material=ogden --macroscopic"
AMG_PARAM="smoother: params>chebyshev: degree=4"
for degree in $DEGREES; do
  for case in $CASES; do
    case $case in
      none)
        run "$case degree $degree" $PROGRAM $degree 0 10 0 1e-8 0 $COMMON $OPTIONS \
          --amg-param="$AMG_PARAM" ;;
      wiechert)
        run "$case degree $degree" $PROGRAM $degree 0 10 0 1e-8 0 $COMMON $OPTIONS \
          --amg-param="$AMG_PARAM" --surface-tension=wiechert --time-step=0.1 \
          --equilibration-time=0.5 --hold-steps=5 ;;
      cycle)
        run "$case degree $degree" $PROGRAM $degree 0 10 0 1e-8 0 $COMMON $OPTIONS \
          --amg-param="$AMG_PARAM" --surface-tension=wiechert --time-step=0.1 \
          --equilibration-time=1 --hold-steps=40 --pressure-baseline=300 \
          --pressure-amplitude=300 --pressure-period=4 ;;
    esac
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"
