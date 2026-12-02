#!/bin/bash
#SBATCH --job-name=elasticity-levels
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=elasticity-levels-%j.out

# Timings of the elasticity residual and its linearization at all storage
# levels (performance_tests/elasticity_residual), 4 ranks with one H100 each
# per run; per degree and material:
#   1. the box on doubling meshes from START_DOFS until a run fails (out of
#      memory) or times out,
#   2. the Gmsh meshes MESHES as they are (no refinement), if given.
# One size per program run; the GPU memory is sampled every 2 s and its peak
# (over the 4 GPUs) printed per run. One job per degree runs overnight:
#   for d in 1 2 3 4; do DEGREES=$d sbatch scripts/elasticity_levels_jupiter.sbatch; done
#
#   DEGREES="1 2 3 4"   degrees to run, one after the other
#   MATERIALS="linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5"
#                       as compiled (ELASTICITY_RESIDUAL_MATERIALS)
#   MESHES=""           paths of Gmsh hex meshes (not in the repository), e.g.
#                       alveolar geometries
#   START_DOFS=4e6      lower end of the ladder (total DoFs)
#   MAX_DOFS=4e9        upper end of the ladder (total DoFs)
#   RUN_TIMEOUT=1800    seconds per program run (an OOM can hang the ranks)
#   REPS=20             repetitions per variant
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-elasticity-levels
# A run whose srun fails with a SLURM communication error ("Unable to confirm
# allocation", "Socket timed out") is retried up to 3 times, 60 s apart.

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-elasticity-levels}
DEGREES=${DEGREES:-"1 2 3 4"}
MATERIALS=${MATERIALS:-"linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5"}
START_DOFS=${START_DOFS:-4e6}
MAX_DOFS=${MAX_DOFS:-4e9}
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
REPS=${REPS:-20}

cd "$(dirname "$BUILD")"
source scripts/jupiter/env.sh "${DEAL_II_DIR:-$WORK/dealii/dealii-master}"
export UCX_NUM_PPN=4

PROGRAM=$BUILD/performance_tests/elasticity_residual/program
ldd $PROGRAM | grep -E 'libdeal_II|libkokkoscore'
for mesh in $MESHES; do
  [ -f "$mesh" ] || echo "missing mesh $mesh"
done

ERRORS=$(mktemp)
SAMPLES=$(mktemp)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > "$SAMPLES" &
SAMPLER=$!

# one program run on the 4 GPUs; sets status and peak
run_one() {
  local start_line=$(wc -l < "$SAMPLES")
  for attempt in 1 2 3; do
    timeout $RUN_TIMEOUT srun --mpi=pspmix --ntasks=4 --cpus-per-task=72 --cpu-bind=cores \
      --gpu-bind=closest $PROGRAM "$@" 2> "$ERRORS"
    status=$?
    cat "$ERRORS" >&2
    if [ $status -ne 0 ] && grep -q -e "Unable to confirm allocation" -e "Socket timed out" "$ERRORS"; then
      echo "SLURM communication error (attempt $attempt), retrying in 60 s"
      sleep 60
      continue
    fi
    break
  done
  peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk -F', ' '$2 > max { max = $2 } END { print max + 0 }')
  echo "peak GPU memory during the run: $peak MiB (of 97871, maximum over the GPUs)"
}

summary=""
for degree in $DEGREES; do
  for material in $MATERIALS; do
    dofs=$START_DOFS
    while python3 -c "import sys; sys.exit(0 if $dofs <= $MAX_DOFS else 1)"; do
      echo
      echo "=============== degree $degree, $material, box, target $dofs DoFs"
      run_one $degree $dofs $REPS 0 $material
      summary="$summary\ndegree $degree $material box $dofs: exit $status, peak $peak MiB"
      if [ $status -ne 0 ]; then
        echo "degree $degree $material: run failed or timed out at $dofs DoFs, next one"
        break
      fi
      dofs=$(python3 -c "print(2 * $dofs)")
    done
    for mesh in $MESHES; do
      echo
      echo "=============== degree $degree, $material, $(basename "$mesh")"
      run_one $degree 0 $REPS 0 $material "$mesh"
      summary="$summary\ndegree $degree $material $(basename "$mesh"): exit $status, peak $peak MiB"
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES" "$ERRORS"

echo
echo "=============== summary"
echo -e "$summary"
