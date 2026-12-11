#!/bin/bash -l
#SBATCH --job-name=tet-levels
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=tet-levels-alex-%j.out

# Storage levels of the linearized elasticity operator on tetrahedra
# (performance_tests/elasticity_residual_tet) on one A100 (40 GB) of Alex:
# every material (= storage level) with every layout of the threads and
# degree, QGaussSimplex(degree + 1), in double (program), float
# (program_float) or double with the linearization data in float
# (program_mixed). One program run per combination; the GPU memory is sampled
# every 0.5 s and its peak printed per run. The job first builds the programs
# of NUMBERS in BUILD (cmake re-run: new targets of the checked-out commit).
#
#   NUMBERS="double float"
#   MATERIALS="linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5"
#   DEGREES="1 2 3"
#   LAYOUTS="element packed"
#   ELEMENTS=1000000   target number of tetrahedra
#   REPS=20            repetitions per timing
#   RUN_TIMEOUT=900    seconds per program run
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
NUMBERS=${NUMBERS:-"double float"}
MATERIALS=${MATERIALS:-"linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5"}
DEGREES=${DEGREES:-"1 2 3"}
LAYOUTS=${LAYOUTS:-"element packed"}
ELEMENTS=${ELEMENTS:-1000000}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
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
cmake "$BUILD" > /dev/null
make -C "$BUILD" -j ${SLURM_CPUS_PER_TASK:-16} $targets || exit 1

DIR=$BUILD/performance_tests/elasticity_residual_tet
ldd $DIR/program | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total --format=csv
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

SAMPLES=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$SAMPLES" &
SAMPLER=$!

summary=""
for number in $NUMBERS; do
  case $number in
    double) PROGRAM=$DIR/program ;;
    float) PROGRAM=$DIR/program_float ;;
    mixed) PROGRAM=$DIR/program_mixed ;;
  esac
  for degree in $DEGREES; do
    case $degree in
      1) nq=6 ;;
      2) nq=14 ;;
      3) nq=35 ;;
    esac
    for material in $MATERIALS; do
      for layout in $LAYOUTS; do
        start_line=$(wc -l < "$SAMPLES")
        echo
        echo "=============== $number, $material, degree $degree, n_q_points $nq, layout $layout"
        timeout $RUN_TIMEOUT $PROGRAM $degree $ELEMENTS $REPS $material $nq affine $layout
        status=$?
        peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
        echo "peak GPU memory during the run: $peak MiB (of $TOTAL)"
        summary="$summary\n$number $material degree $degree $layout: exit $status, peak $peak MiB"
      done
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"
