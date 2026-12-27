#!/bin/bash -l
#SBATCH --job-name=tet-exadg-surfactant
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:30:00
#SBATCH --output=tet-exadg-surfactant-alex-%j.out

# newton_elasticity_tet on ExaDG's 32 periodic runs with the Wiechert
# surfactant (tkd_campaign, stage 2, alveolar_tet_small.msh) on one A100:
# equilibration at the operating point, then the deformation path of the run.
# Builds the driver (levels and AMG in NUMBER) from COMMIT.
# The last line is "failed: 0" if all runs finished; the results are compared
# with ExaDG afterwards, from the logs (P, alveolar area, mean gamma per step).
#
#   COMMIT=<hash>   required
#   SRC=$SLURM_SUBMIT_DIR   clone or worktree that has COMMIT
#   INPUTS=$HOME/codes/dealiiX-portable-multigrid/scripts/stage2-inputs
#     <run>.path, .dt, .teq
#   RUNS=all   all inputs but the 3 Hz ones, or a list of runs
#   MESHES=$HOME/codes/lung_application/meshes
#   RUN_TIMEOUT=1200   seconds per run
#   DEGREES="1"
#   NUMBER=float   number type of the levels and of the AMG, or double
#   EXTRA=   further options of the driver, e.g. --time-step-halvings=10
#   LINEAR_TOL=1e-6   relative tolerance of the linear solver (ExaDG: 1e-3)
#   TEST_DIR=$HOME/codes/tet-exadg-surfactant-<job id> (fixed): source, build
#     and logs (run/); must not exist yet, nothing is deleted

ENV=${ENV:-$HOME/sw/env-alex-a100-float.sh}
SRC=${SRC:-$SLURM_SUBMIT_DIR}
INPUTS=${INPUTS:-$HOME/codes/dealiiX-portable-multigrid/scripts/stage2-inputs}
RUNS=${RUNS:-all}
MESHES=${MESHES:-$HOME/codes/lung_application/meshes}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
DEGREES=${DEGREES:-"1"}
NUMBER=${NUMBER:-float}
LINEAR_TOL=${LINEAR_TOL:-1e-6}
TEST_DIR=$HOME/codes/tet-exadg-surfactant-${SLURM_JOB_ID:-$$}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
[ "$NUMBER" = float ] || [ "$NUMBER" = double ] || { echo "NUMBER=$NUMBER is not float or double" >&2; exit 1; }
echo "levels and AMG in $NUMBER, linear tolerance $LINEAR_TOL, further options: $EXTRA"
[ -x "$OMPI_CXX" ] || { echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper" >&2; exit 1; }
MESH=$MESHES/alveolar_tet_small.msh
[ -f "$MESH" ] || { echo "no mesh $MESH" >&2; exit 1; }
[ -d "$INPUTS" ] || { echo "no inputs $INPUTS" >&2; exit 1; }
if [ "$RUNS" = all ]; then
  RUNS=$(cd "$INPUTS" && ls *.path | sed 's/\.path$//' | grep -v '_f3$' | tr '\n' ' ')
fi
for run in $RUNS; do
  for e in path dt teq; do
    [ -s "$INPUTS/$run.$e" ] || { echo "no $INPUTS/$run.$e" >&2; exit 1; }
  done
done
[ -n "$COMMIT" ] || { echo "COMMIT=<hash> is needed" >&2; exit 1; }
commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1

{ cmake -S "$TEST_DIR/src/source/newton_elasticity_tet" -B "$TEST_DIR/build" \
    -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
    -DNEWTON_ELASTICITY_PMG_NUMBER=$NUMBER -DNEWTON_ELASTICITY_AMG_NUMBER=$NUMBER &&
  cmake --build "$TEST_DIR/build" --target program; } > "$TEST_DIR/build.log" 2>&1 \
  || { tail -n 60 "$TEST_DIR/build.log"; echo "the driver does not compile"; exit 1; }
echo "driver built after $SECONDS s"
cd "$TEST_DIR/run" || exit 1

failed=0
for degree in $DEGREES; do
  for run in $RUNS; do
    name=$run-p$degree
    timeout -k 20 $RUN_TIMEOUT mpiexec --bind-to none -np 1 "$TEST_DIR/build/program" $degree 0 10 0 $LINEAR_TOL \
      --newton-rel=1e-6 --newton-abs=1e-6 --cg-abs=1e-6 --cg-max=1000 --material=ogden --mesh="$MESH" \
      --periodic --surface-tension=wiechert --time-step=$(cat "$INPUTS/$run.dt") \
      --equilibration-time=$(cat "$INPUTS/$run.teq") \
      "--deformation-path=$(cat "$INPUTS/$run.path")" --extrapolate \
      --pmg --coarse=amg --outer=gmres --macroscopic --amg-every=1000 --smoothing-degree=5 $EXTRA \
      > $name.log 2>&1 < /dev/null
    status=$?
    echo "$name: exit $status, load steps $(grep -c '^load step' $name.log), $(grep 'time: total' $name.log)"
    [ $status -eq 0 ] || { tail -n 30 $name.log | cut -c1-300; failed=$((failed + 1)); }
  done
done
echo "failed: $failed"
[ $failed -eq 0 ]
