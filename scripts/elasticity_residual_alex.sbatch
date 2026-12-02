#!/bin/bash -l
#SBATCH --job-name=elasticity-residual
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=elasticity-residual-alex-%j.out

# Timings of the elasticity residual and its linearization, all vmult
# variants (performance_tests/elasticity_residual), on one A100 (40 GB) of
# Alex, one material after the other, on doubling meshes from START_DOFS until
# a run fails (out of memory) or times out. One size per program run; the GPU
# memory is sampled every 0.5 s and its peak printed per run.
#
#   MATERIALS="linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5"  as compiled
#                      (ELASTICITY_RESIDUAL_MATERIALS)
#   DEGREES="2"        degrees to run, as compiled (ELASTICITY_RESIDUAL_DEGREES)
#   START_DOFS=1e6     lower end of the ladder
#   MAX_DOFS=4e8       upper end of the ladder
#   RUN_TIMEOUT=1200   seconds per program run
#   REPS=20            repetitions per variant
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
MATERIALS=${MATERIALS:-"linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5"}
DEGREES=${DEGREES:-2}
START_DOFS=${START_DOFS:-1e6}
MAX_DOFS=${MAX_DOFS:-4e8}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
REPS=${REPS:-20}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

PROGRAM=$BUILD/performance_tests/elasticity_residual/program
ldd $PROGRAM | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

SAMPLES=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$SAMPLES" &
SAMPLER=$!

summary=""
for material in $MATERIALS; do
  for degree in $DEGREES; do
    dofs=$START_DOFS
    while python3 -c "import sys; sys.exit(0 if $dofs <= $MAX_DOFS else 1)"; do
      start_line=$(wc -l < "$SAMPLES")
      echo
      echo "=============== $material, degree $degree, target $dofs DoFs"
      timeout $RUN_TIMEOUT $PROGRAM $degree $dofs $REPS 0 $material
      status=$?
      peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
      echo "peak GPU memory during the run: $peak MiB (of 40960)"
      summary="$summary\n$material degree $degree target $dofs: exit $status, peak $peak MiB"
      if [ $status -ne 0 ]; then
        echo "$material degree $degree: run failed or timed out at $dofs DoFs, next one"
        break
      fi
      dofs=$(python3 -c "print(2 * $dofs)")
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"
