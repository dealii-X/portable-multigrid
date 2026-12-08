#!/bin/bash -l
#SBATCH --job-name=newton-tet
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=newton-tet-alex-%j.out

# Newton's method on the beam with tetrahedra (source/newton_elasticity_tet)
# against hexahedra (source/newton_elasticity) on one A100 (40 GB) of Alex:
# the same grid of vertices (4 n x n x n cells with n = 2^r, 5 tetrahedra
# per cell), polynomial multigrid with one MueLu V-cycle on degree 1, CG.
# Newton to 1e-8 of the load: 1e-10 is below the round-off of the residual at
# these sizes. Builds the two drivers first; the peak of the GPU memory is
# printed per run.
#
#   MATERIALS="svk ogden"
#   DEGREES="2 3"
#   REFINEMENTS="4 5"  r of the hexahedra, n = 2^r of the tetrahedra
#   LOAD_STEPS=4
#   OPTIONS="--pmg --coarse=amg --outer=cg --newton-rel=1e-8"
#   RUN_TIMEOUT=1200   seconds per program run
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
MATERIALS=${MATERIALS:-"svk ogden"}
DEGREES=${DEGREES:-"2 3"}
REFINEMENTS=${REFINEMENTS:-"4 5"}
LOAD_STEPS=${LOAD_STEPS:-4}
OPTIONS=${OPTIONS:-"--pmg --coarse=amg --outer=cg --newton-rel=1e-8"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

cmake -DPORTABLE_MULTIGRID_DRIVERS=ON "$BUILD" > /dev/null
make -C "$BUILD" -j 2 source.newton_elasticity_tet source.newton_elasticity || exit 1

TET=$BUILD/source/newton_elasticity_tet/program
HEX=$BUILD/source/newton_elasticity/program
ldd $TET | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total --format=csv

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

for material in $MATERIALS; do
  # the body force for a deflection of about a quarter of the length
  case $material in
    svk) g=3e-3 ;;
    ogden) g=16 ;;
  esac
  for degree in $DEGREES; do
    for r in $REFINEMENTS; do
      n=$((2 ** r))
      run "tet $material degree $degree n $n" \
        $TET $degree $n $LOAD_STEPS $g 1e-10 --material=$material $OPTIONS
      run "hex $material degree $degree r $r" \
        $HEX $degree $r $LOAD_STEPS $g 1e-10 0 --material=$material $OPTIONS
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"
