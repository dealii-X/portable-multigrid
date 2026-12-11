#!/bin/bash -l
#SBATCH --job-name=newton-tet-mixed
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=newton-tet-mixed-alex-%j.out

# Newton's method on the beam with tetrahedra (source/newton_elasticity_tet)
# in mixed precision on one A100 80 GB of Alex, per case the variants one
# after the other:
#   double   all in double
#   flevels  p-multigrid levels in float, own float fine level (BUILD_FLEVELS)
#   var1     residual in double, linearization data stored once in float and
#            shared by the float fine level, outer CG in double (BUILD_MIXED)
#   var2     var1 with the outer CG in float (--tangent=float)
# CG to CG_TOL relative per Newton step: a float outer CG cannot go much
# below 1e-6. The build directories of the float variants are configured
# from BUILD's cache. The GPU memory is sampled every 0.5 s (one nvidia-smi
# call each), its peak printed per run.
#
#   VARIANTS="double var1 var2"   (flevels: also float levels without sharing)
#   MATERIALS="svk ogden"
#   DEGREES="2 3"
#   SIZES_2="32 48" SIZES_3="24 32"   n of the 4 n x n x n grid, 5 tets per cell
#   NEWTON_TOLS="1e-6 1e-8"
#   CG_TOL=1e-6
#   LOAD_STEPS=10
#   OPTIONS="--pmg --coarse=amg --outer=cg --amg-adaptive=3 --first-step=0.01 --extrapolate"
#   AMG_PARAM=""   one MueLu parameter, passed as one --amg-param (may contain
#                  spaces), e.g. "matrixmatrix: kernel params>cuda: algorithm=SPGEMM_KK"
#   RUN_TIMEOUT=2400   seconds per program run
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100
#   BUILD_MIXED=$BUILD-tet-mixed  BUILD_FLEVELS=$BUILD-tet-flevels
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
BUILD_MIXED=${BUILD_MIXED:-$BUILD-tet-mixed}
BUILD_FLEVELS=${BUILD_FLEVELS:-$BUILD-tet-flevels}
VARIANTS=${VARIANTS:-"double var1 var2"}
MATERIALS=${MATERIALS:-"svk ogden"}
DEGREES=${DEGREES:-"2 3"}
SIZES_2=${SIZES_2:-"32 48"}
SIZES_3=${SIZES_3:-"24 32"}
NEWTON_TOLS=${NEWTON_TOLS:-"1e-6 1e-8"}
CG_TOL=${CG_TOL:-1e-6}
LOAD_STEPS=${LOAD_STEPS:-10}
OPTIONS=${OPTIONS:-"--pmg --coarse=amg --outer=cg --amg-adaptive=3 --first-step=0.01 --extrapolate"}
AMG_PARAM=${AMG_PARAM:-}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"

SRC=$(dirname "$BUILD")
echo "commit $(git -C "$SRC" rev-parse --short HEAD)"
[ -n "$AMG_PARAM" ] && echo "--amg-param=$AMG_PARAM"

# configures dir from BUILD's cache with the given number options
configure()
{
  local dir=$1
  shift
  local args=() variable value
  for variable in DEAL_II_DIR CMAKE_BUILD_TYPE CMAKE_CXX_COMPILER; do
    value=$(grep "^$variable:" "$BUILD/CMakeCache.txt" | cut -d= -f2-)
    [ -n "$value" ] && args+=("-D$variable=$value")
  done
  cmake -S "$SRC" -B "$dir" "${args[@]}" -DPORTABLE_MULTIGRID_DRIVERS=ON "$@" > /dev/null || exit 1
}

cmake -DPORTABLE_MULTIGRID_DRIVERS=ON "$BUILD" > /dev/null
make -C "$BUILD" -j ${SLURM_CPUS_PER_TASK:-16} source.newton_elasticity_tet || exit 1
case " $VARIANTS " in
  *" var1 "* | *" var2 "*)
    configure "$BUILD_MIXED" -DNEWTON_ELASTICITY_PMG_NUMBER=float \
      -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=ON
    make -C "$BUILD_MIXED" -j ${SLURM_CPUS_PER_TASK:-16} source.newton_elasticity_tet || exit 1
    ;;
esac
case " $VARIANTS " in
  *" flevels "*)
    configure "$BUILD_FLEVELS" -DNEWTON_ELASTICITY_PMG_NUMBER=float \
      -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=OFF
    make -C "$BUILD_FLEVELS" -j ${SLURM_CPUS_PER_TASK:-16} source.newton_elasticity_tet || exit 1
    ;;
esac

PROGRAM=source/newton_elasticity_tet/program
ldd $BUILD/$PROGRAM | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total --format=csv
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

SAMPLES=$(mktemp)
# one call per sample: the output of nvidia-smi -lms is buffered, the line
# count of a run would lag
while :; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 0.5
done > "$SAMPLES" 2> /dev/null &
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
  echo "peak GPU memory during the run: $peak MiB (of $TOTAL)"
  summary="$summary\n$name: exit $status, peak $peak MiB"
}

for material in $MATERIALS; do
  # the body force for a deflection of about a quarter of the length
  case $material in
    svk) g=3e-3 ;;
    ogden) g=16 ;;
  esac
  for degree in $DEGREES; do
    case $degree in
      2) sizes=$SIZES_2 ;;
      3) sizes=$SIZES_3 ;;
      *) sizes=$SIZES_2 ;;
    esac
    for n in $sizes; do
      for tol in $NEWTON_TOLS; do
        for variant in $VARIANTS; do
          case $variant in
            double) program=$BUILD/$PROGRAM; extra="" ;;
            flevels) program=$BUILD_FLEVELS/$PROGRAM; extra="" ;;
            var1) program=$BUILD_MIXED/$PROGRAM; extra="" ;;
            var2) program=$BUILD_MIXED/$PROGRAM; extra="--tangent=float" ;;
            *) echo "unknown variant $variant"; continue ;;
          esac
          run "$variant $material degree $degree n $n newton $tol" \
            $program $degree $n $LOAD_STEPS $g $CG_TOL --material=$material \
            $OPTIONS --newton-rel=$tol $extra ${AMG_PARAM:+"--amg-param=$AMG_PARAM"}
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
