#!/bin/bash -l
#SBATCH --job-name=newton-tet-macroscopic
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=newton-tet-macroscopic-alex-%j.out

# The Newton driver (tet or hex) against Bugra's ExaDG results on
# alveolar_{tet,hex}_small.msh on one A100 of Alex: first the tests TESTS
# (ctest), then per material and degree the driver with --macroscopic and the
# settings of ExaDG's quasi-static runs (symmetry, F = 1.4938 I, LOAD_STEPS
# load steps behind a first one of 0.01, extrapolated guess, Newton and CG to
# 1e-6 absolute or relative, plain CG). Compare the "macroscopic:" lines with
# the reference files afterwards.
#
#   DRIVER=tet   hex: newton_elasticity (default Chebyshev degree 3, tet 5)
#   MESH=$HOME/codes/lung_application/meshes/alveolar_${DRIVER}_small.msh
#   MATERIALS="svk ogden"
#   DEGREES="1 2"
#   LOAD_STEPS=20
#   EXTRA=""   further driver options, e.g. "--amg-adaptive=3 --tangent=float"
#   MIXED=0   1: p-multigrid levels and linearization data in float
#   AMG_NUMBER=double   float: MueLu in float, built against FLOAT_DEAL_II,
#     with ENV the float stack's
#   FLOAT_DEAL_II=$HOME/sw/dealii/dealii-trilinos-float-a100
#   RANKS=1
#   TESTS=tet_elasticity_operator   regular expression of ctest -R, empty: none
#   RUN_TIMEOUT=2400   seconds per program run
#   BUILD=$HOME/codes/dealiiX-portable-multigrid/build-a100   MIXED or float
#     AMG: own build directories $BUILD-tet-mixed, -tet-famg, -tet-mixed-famg
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced
#
# Ogden p=2 on 1 A100 40 GB, LOAD_STEPS=10, --amg-adaptive=3 (2026-12-14),
# total time tet / hex: double 30.1 / 26.1 s, MIXED=1 22.9 / 19.1 s, + float
# AMG 23.3 / 19.6 s, + --tangent=float 22.0 / 17.8 s.

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-multigrid/build-a100}
DRIVER=${DRIVER:-tet}
case $DRIVER in
  tet) TARGET=newton_elasticity_tet; POSITIONAL_TAIL="" ;;
  hex) TARGET=newton_elasticity; POSITIONAL_TAIL="0" ;; # no output files
  *) echo "unknown DRIVER $DRIVER"; exit 1 ;;
esac
MESH=${MESH:-$HOME/codes/lung_application/meshes/alveolar_${DRIVER}_small.msh}
MATERIALS=${MATERIALS:-"svk ogden"}
DEGREES=${DEGREES:-"1 2"}
RANKS=${RANKS:-1}
TESTS=${TESTS-tet_elasticity_operator}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}
EXTRA=${EXTRA:-}
LOAD_STEPS=${LOAD_STEPS:-20}
AMG_NUMBER=${AMG_NUMBER:-double}
MIXED=${MIXED:-0}
FLOAT_DEAL_II=${FLOAT_DEAL_II:-$HOME/sw/dealii/dealii-trilinos-float-a100}

source "$ENV"

SRC=$(dirname "$BUILD")
echo "commit $(git -C "$SRC" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -f "$MESH" ] || { echo "no mesh $MESH"; exit 1; }

[ "$MIXED" = 1 ] || [ "$AMG_NUMBER" = float ] || cmake -DPORTABLE_MULTIGRID_DRIVERS=ON "$BUILD" > /dev/null
if [ -n "$TESTS" ]; then
  echo
  echo "=============== ctest -R $TESTS"
  ctest --test-dir "$BUILD" -R "$TESTS" -j 4 --output-on-failure
fi

# variant builds in own directories, compiler and build type from BUILD's
# cache: MIXED=1 p-multigrid levels + linearization data in float (outer CG
# double unless --tangent=float), AMG_NUMBER=float MueLu in float (deal.II
# FLOAT_DEAL_II, Trilinos with float)
if [ "$MIXED" = 1 ] || [ "$AMG_NUMBER" = float ]; then
  VBUILD=$BUILD-tet
  args=()
  for variable in CMAKE_BUILD_TYPE CMAKE_CXX_COMPILER; do
    value=$(grep "^$variable:" "$BUILD/CMakeCache.txt" | cut -d= -f2-)
    [ -n "$value" ] && args+=("-D$variable=$value")
  done
  if [ "$MIXED" = 1 ]; then
    VBUILD=$VBUILD-mixed
    args+=(-DNEWTON_ELASTICITY_PMG_NUMBER=float -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=ON)
  fi
  if [ "$AMG_NUMBER" = float ]; then
    VBUILD=$VBUILD-famg
    args+=(-DDEAL_II_DIR="$FLOAT_DEAL_II" -DNEWTON_ELASTICITY_AMG_NUMBER=float)
  else
    args+=(-DDEAL_II_DIR="$(grep "^DEAL_II_DIR:" "$BUILD/CMakeCache.txt" | cut -d= -f2-)")
  fi
  cmake -S "$SRC" -B "$VBUILD" "${args[@]}" -DPORTABLE_MULTIGRID_DRIVERS=ON > /dev/null || exit 1
  BUILD=$VBUILD
fi
make -C "$BUILD" -j ${SLURM_CPUS_PER_TASK:-16} source.$TARGET || exit 1
PROGRAM=$BUILD/source/$TARGET/program

summary=""
for material in $MATERIALS; do
  case $material in
    svk) model="--youngs=5.46e3" ;;
    ogden) model="--material=ogden" ;;
    *) echo "unknown material $material"; continue ;;
  esac
  for degree in $DEGREES; do
    echo
    echo "=============== $DRIVER $material degree $degree"
    timeout $RUN_TIMEOUT mpirun -np $RANKS $PROGRAM $degree 0 $LOAD_STEPS 0 1e-6 $POSITIONAL_TAIL --mesh="$MESH" \
      --stretch=0.4938015821857216 $model --first-step=0.01 --cg-abs=1e-6 --newton-abs=1e-6 \
      --newton-rel=1e-6 --no-predictor --extrapolate --outer=cg --pmg --coarse=amg --macroscopic $EXTRA
    summary="$summary\n$material degree $degree: exit $?"
  done
done

echo
echo "=============== summary"
echo -e "$summary"
