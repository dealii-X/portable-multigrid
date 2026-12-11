#!/bin/bash -l
#SBATCH --job-name=tet-ladder
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=tet-ladder-alex-%j.out

# Largest sizes of the tet elasticity operator (performance_tests/
# elasticity_residual_tet, parts = operator: residual, residual + store,
# linearized, diagonal) on one A100 80 GB of Alex: per number, degree,
# material and layout doubling meshes from START_ELEMENTS until a run fails
# (out of memory, index range) or times out. One size per program run; the
# GPU memory is sampled every 0.5 s and its peak printed per run. The job
# first builds the programs of NUMBERS in BUILD, one job at a time (a lock
# left by a killed build: rmdir BUILD/.elasticity_residual_tet.lock). One job
# per degree: sbatch --export=ALL,DEGREES=1 (p=1 is the slowest, host setup).
#
#   NUMBERS="double float"  (mixed: double, the linearization data in float)
#   MATERIALS="linear svk ogden5"
#   DEGREES="1 2 3"
#   LAYOUTS_1="element" LAYOUTS_2="element packed" LAYOUTS_3="packed"
#   START_ELEMENTS=250000   tetrahedra of the first size
#   MAX_ELEMENTS=2e9
#   REPS=20                 repetitions per timing
#   RUN_TIMEOUT=3600        seconds per program run
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
NUMBERS=${NUMBERS:-"double float"}
MATERIALS=${MATERIALS:-"linear svk ogden5"}
DEGREES=${DEGREES:-"1 2 3"}
LAYOUTS_1=${LAYOUTS_1:-"element"}
LAYOUTS_2=${LAYOUTS_2:-"element packed"}
LAYOUTS_3=${LAYOUTS_3:-"packed"}
START_ELEMENTS=${START_ELEMENTS:-250000}
MAX_ELEMENTS=${MAX_ELEMENTS:-2e9}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-3600}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

targets=""
for number in $NUMBERS; do
  case $number in
    double) targets="$targets performance_tests.elasticity_residual_tet" ;;
    float) targets="$targets performance_tests.elasticity_residual_tet_float" ;;
    mixed) targets="$targets performance_tests.elasticity_residual_tet_mixed" ;;
  esac
done
echo "commit $(git -C "$(dirname "$BUILD")" rev-parse --short HEAD)"
# one build at a time in BUILD (jobs of several degrees at once): a lock
# directory, created atomically also on NFS
LOCK=$BUILD/.elasticity_residual_tet.lock
until mkdir "$LOCK" 2> /dev/null; do sleep 30; done
trap 'rmdir "$LOCK" 2> /dev/null' EXIT
cmake "$BUILD" > /dev/null
make -C "$BUILD" -j ${SLURM_CPUS_PER_TASK:-16} $targets || exit 1
rmdir "$LOCK"

DIR=$BUILD/performance_tests/elasticity_residual_tet
ldd $DIR/program | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

SAMPLES=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$SAMPLES" &
SAMPLER=$!

summary=""
for degree in $DEGREES; do
  case $degree in
    1) nq=6; layouts=$LAYOUTS_1 ;;
    2) nq=14; layouts=$LAYOUTS_2 ;;
    3) nq=35; layouts=$LAYOUTS_3 ;;
  esac
  for number in $NUMBERS; do
    case $number in
      double) PROGRAM=$DIR/program ;;
      float) PROGRAM=$DIR/program_float ;;
      mixed) PROGRAM=$DIR/program_mixed ;;
    esac
    for material in $MATERIALS; do
      for layout in $layouts; do
        elements=$START_ELEMENTS
        while python3 -c "import sys; sys.exit(0 if $elements <= $MAX_ELEMENTS else 1)"; do
          start_line=$(wc -l < "$SAMPLES")
          echo
          echo "=============== $number, $material, degree $degree, n_q_points $nq, layout $layout, target $elements elements"
          start=$SECONDS
          timeout $RUN_TIMEOUT $PROGRAM $degree $elements $REPS $material $nq affine $layout operator
          status=$?
          peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
          echo "peak GPU memory during the run: $peak MiB (of $TOTAL), wall $((SECONDS - start)) s"
          summary="$summary\n$number $material degree $degree $layout target $elements: exit $status, peak $peak MiB"
          if [ $status -ne 0 ]; then
            echo "$number $material degree $degree $layout: failed or timed out at $elements elements, next one"
            break
          fi
          elements=$(python3 -c "print(int(2 * $elements))")
        done
      done
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"
