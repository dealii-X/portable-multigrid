#!/bin/bash -l
#SBATCH --job-name=tet-exadg-surface
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=tet-exadg-surface-alex-%j.out

# newton_elasticity_tet on ExaDG's 28 periodic runs with constant surface
# tension (tkd_campaign, stage 1, alveolar_tet_small.msh) on one A100: 7 load
# cases, p = 1, 2, two bulk moduli, time step 0.05 as there. The surface
# tension is ramped up at F = I over [0, 1], then the deformation path.
# Builds the driver (levels and AMG in float) from COMMIT.
# The last line is "failed: 0" if all runs finished; the results are compared
# with ExaDG afterwards, from the logs: compare_exadg_periodic_tet.py.
#
#   COMMIT=<hash>   required
#   SRC=$SLURM_SUBMIT_DIR   clone or worktree that has COMMIT
#   MESHES=$HOME/codes/lung_application/meshes
#   RUN_TIMEOUT=600   seconds per run
#   DEGREES="1 2"
#   TEST_DIR=$HOME/codes/tet-exadg-surface-<job id> (fixed): source, build and
#     logs (run/); must not exist yet, nothing is deleted

ENV=${ENV:-$HOME/sw/env-alex-a100-float.sh}
SRC=${SRC:-$SLURM_SUBMIT_DIR}
MESHES=${MESHES:-$HOME/codes/lung_application/meshes}
RUN_TIMEOUT=${RUN_TIMEOUT:-600}
DEGREES=${DEGREES:-"1 2"}
TEST_DIR=$HOME/codes/tet-exadg-surface-${SLURM_JOB_ID:-$$}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -x "$OMPI_CXX" ] || { echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper" >&2; exit 1; }
MESH=$MESHES/alveolar_tet_small.msh
[ -f "$MESH" ] || { echo "no mesh $MESH" >&2; exit 1; }
[ -n "$COMMIT" ] || { echo "COMMIT=<hash> is needed" >&2; exit 1; }
commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1

{ cmake -S "$TEST_DIR/src/source/newton_elasticity_tet" -B "$TEST_DIR/build" \
    -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
    -DNEWTON_ELASTICITY_PMG_NUMBER=float -DNEWTON_ELASTICITY_AMG_NUMBER=float &&
  cmake --build "$TEST_DIR/build" --target program; } > "$TEST_DIR/build.log" 2>&1 \
  || { tail -n 60 "$TEST_DIR/build.log"; echo "the driver does not compile"; exit 1; }
echo "driver built after $SECONDS s"
cd "$TEST_DIR/run" || exit 1

# load case, surface tension, deformation path
CASES="
anisotropic_r0.80 70 0:1,1,1;1:1,1,1;2:1.4938015821857216,1.4938015821857216,1.1950412657485774
anisotropic_r0.90 70 0:1,1,1;1:1,1,1;2:1.436289793354589,1.436289793354589,1.2926608140191302
anisotropic_r1.25 70 0:1,1,1;1:1,1,1;2:1.287319179474173,1.287319179474173,1.609148974342716
pureshear100_frc 70 0:1,1,1;1:1,1,1;2:1.1856311014966876,1.1856311014966876,1.1856311014966876;2.302540612617573:1.244912656571522,1.129172477615893,1.1856311014966876;2.59100436896577:1.3041942116463565,1.0778464559060796,1.1856311014966876;3:1.393116544258608,1.0090477459546277,1.1856311014966876
pureshear111_frc 70 0:1,0,0,0,1,0,0,0,1;1:1,0,0,0,1,0,0,0,1;2:1.1856311014966876,0,0,0,1.1856311014966876,0,0,0,1.1856311014966876;2.302540612617573:1.1771623079145683,0.04798983029867584,0.01976051835827819,0.04798983029867584,1.1771623079145683,0.01976051835827819,0.01976051835827819,0.01976051835827819,1.2053916198549661;2.59100436896577:1.17125981541794,0.09341335951186047,0.03952103671655625,0.09341335951186047,1.17125981541794,0.03952103671655625,0.03952103671655625,0.03952103671655625,1.2251521382132442;3:1.1665012379796313,0.1574534920250036,0.06916181425397346,0.1574534920250036,1.1665012379796313,0.06916181425397346,0.06916181425397346,0.06916181425397346,1.2547929157506614
volumetric 70 0:1,1,1;1:1,1,1;2:1.4938015821857216,1.4938015821857216,1.4938015821857216
volumetric_g22 22 0:1,1,1;1:1,1,1;2:1.4938015821857216,1.4938015821857216,1.4938015821857216
"

failed=0
for degree in $DEGREES; do
  for nu in 0.45 0.47; do
    kappa=2.1e4; [ $nu = 0.47 ] && kappa=3.4877e4
    while read -r load_case gamma path; do
      [ -n "$load_case" ] || continue
      name=tet_p${degree}_nu$nu@s1_$load_case
      timeout $RUN_TIMEOUT mpiexec --bind-to none -np 1 "$TEST_DIR/build/program" $degree 0 1 0 1e-6 \
        --newton-rel=1e-8 --material=ogden --ogden=6.24,16.714,935,4.456,$kappa --mesh="$MESH" \
        --periodic --surface-tension=constant --surface-tension-value=$gamma \
        --equilibration-time=1 --time-step=0.05 --deformation-path="$path" --extrapolate \
        --pmg --coarse=amg --outer=gmres --macroscopic --amg-adaptive=3 --smoothing-degree=5 \
        > $name.log 2>&1 < /dev/null
      status=$?
      echo "$name: exit $status, $(grep 'time: total' $name.log)"
      [ $status -eq 0 ] || { tail -n 30 $name.log; failed=$((failed + 1)); }
    done <<< "$CASES"
  done
done
echo "failed: $failed"
[ $failed -eq 0 ]
