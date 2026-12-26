#!/bin/bash -l
#SBATCH --job-name=tet-exadg
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --output=tet-exadg-alex-%j.out

# newton_elasticity_tet on ExaDG's 24 periodic runs without surface tension
# (tkd_campaign, stage 0, alveolar_tet_small.msh) on one A100: 6 load cases,
# p = 1, 2, two bulk moduli, best configuration (float). No build.
# The last line is "failed: 0" if all runs finished; the stresses are compared
# with ExaDG afterwards, from the logs: compare_exadg_periodic_tet.py.
#
#   PROGRAM=<build>/float/program   built with ENV
#   MESHES=$HOME/codes/lung_application/meshes
#   LOAD_STEPS=20  as ExaDG; with 10 the first tangent is indefinite for the larger
#     bulk modulus: kappa / 2 (J^2 - 1) > 2 mu before the walls relax.
#     --extrapolate for the same reason, as ExaDG: the later steps start from
#     relaxed walls
#   RUN_TIMEOUT=240 (seconds per run)
#   TEST_DIR=$HOME/codes/tet-exadg-<job id> (fixed): logs; must not exist yet,
#     nothing is deleted

ENV=${ENV:-$HOME/sw/env-alex-a100-float.sh}
MESHES=${MESHES:-$HOME/codes/lung_application/meshes}
LOAD_STEPS=${LOAD_STEPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-240}
TEST_DIR=$HOME/codes/tet-exadg-${SLURM_JOB_ID:-$$}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
MESH=$MESHES/alveolar_tet_small.msh
[ -f "$MESH" ] || { echo "no mesh $MESH" >&2; exit 1; }
[ -x "$PROGRAM" ] || { echo "no program PROGRAM=$PROGRAM" >&2; exit 1; }
ls -l "$PROGRAM"
mkdir "$TEST_DIR" || exit 1
cd "$TEST_DIR" || exit 1

# load case and H = F - I at the end
CASES="
anisotropic_r0.80 0.49380158218572157,0.0,0.0,0.0,0.49380158218572157,0.0,0.0,0.0,0.19504126574857739
anisotropic_r0.90 0.43628979335458906,0.0,0.0,0.0,0.43628979335458906,0.0,0.0,0.0,0.29266081401913024
anisotropic_r1.25 0.28731917947417296,0.0,0.0,0.0,0.28731917947417296,0.0,0.0,0.0,0.6091489743427161
pureshear100_frc 0.393116544258608,0.0,0.0,0.0,0.00904774595462765,0.0,0.0,0.0,0.1856311014966876
pureshear111_frc 0.16650123797963134,0.1574534920250036,0.06916181425397346,0.1574534920250036,0.16650123797963134,0.06916181425397346,0.06916181425397346,0.06916181425397346,0.25479291575066143
volumetric 0.49380158218572157,0.0,0.0,0.0,0.49380158218572157,0.0,0.0,0.0,0.49380158218572157
"

failed=0
for degree in 1 2; do
  for nu in 0.45 0.47; do
    kappa=2.1e4; [ $nu = 0.47 ] && kappa=3.4877e4
    while read -r mode H; do
      [ -n "$mode" ] || continue
      name=tet_p${degree}_nu$nu@$mode
      timeout $RUN_TIMEOUT mpiexec --bind-to none -np 1 "$PROGRAM" $degree 0 $LOAD_STEPS 0 1e-6 \
        --newton-rel=1e-8 --material=ogden --ogden=6.24,16.714,935,4.456,$kappa --mesh="$MESH" \
        --periodic --gradient=$H --pmg --coarse=amg --macroscopic --tangent=float --outer=cg \
        --amg-adaptive=3 --smoothing-degree=5 --extrapolate > $name.log 2>&1 < /dev/null
      status=$?
      echo "$name: exit $status, $(grep 'time: total' $name.log)"
      [ $status -eq 0 ] || { tail -n 30 $name.log; failed=$((failed + 1)); }
    done <<< "$CASES"
  done
done
echo "failed: $failed"
[ $failed -eq 0 ]
