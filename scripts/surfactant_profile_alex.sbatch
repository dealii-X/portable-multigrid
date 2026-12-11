#!/bin/bash -l
#SBATCH --job-name=surfactant-profile
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=surfactant-profile-alex-%j.out

# Follow-up of surfactant_alex.sbatch (job 5169416) on one A100 of Alex,
# newton_elasticity on the small alveolar mesh (Ogden, stretch 0.1,
# p-multigrid + MueLu, CG), one rank:
# 0. The tests of the surface tension operator (TESTS, empty: none).
# 1. Nsight Systems of the wiechert case per NSYS_DEGREES: GPU time per
#    kernel, to see where the surface tangent loses against the Ogden tangent
#    (1.49 vs 0.62 ms per CG iteration at p = 1), and the launch shapes
#    (grid, block) of the surface tension kernels; skipped if nsys is not
#    found.
# 2. Chebyshev degree of the p-multigrid smoother (--smoothing-degree) per
#    SMOOTHING_DEGREES, for AB_CASES at AB_DEGREES (job 5169416, degree 5,
#    p = 2: smoother 62 % of the CG time).
# Builds the driver first.
#
#   SOURCE=$HOME/codes/dealiiX-surfactant-profile   the checkout
#   BUILD=$SOURCE/build-a100
#   MESH=$HOME/codes/dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh
#   TESTS="surface_tension_operator|surfactant"   regular expression of ctest -R
#   NSYS_DEGREES="1 2"   (empty: no nsys pass)
#   AB_DEGREES="2"  AB_CASES="wiechert cycle"  SMOOTHING_DEGREES="3 4 5"
#   OPTIONS="--pmg --coarse=amg --outer=cg --amg-adaptive=1e9 --newton-rel=1e-6"
#   RUN_TIMEOUT=1200   seconds per program run
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced
#   OUT=$PWD/surfactant-profile-alex-$SLURM_JOB_ID   the nsys reports

SOURCE=${SOURCE:-$HOME/codes/dealiiX-surfactant-profile}
BUILD=${BUILD:-$SOURCE/build-a100}
MESH=${MESH:-$HOME/codes/dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh}
TESTS=${TESTS-"surface_tension_operator|surfactant"}
NSYS_DEGREES=${NSYS_DEGREES-"1 2"}
AB_DEGREES=${AB_DEGREES:-"2"}
AB_CASES=${AB_CASES:-"wiechert cycle"}
SMOOTHING_DEGREES=${SMOOTHING_DEGREES:-"3 4 5"}
OPTIONS=${OPTIONS:-"--pmg --coarse=amg --outer=cg --amg-adaptive=1e9 --newton-rel=1e-6"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}
OUT=${OUT:-$PWD/surfactant-profile-alex-${SLURM_JOB_ID:-local}}

source "$ENV"

hostname
echo "OMPI_CXX=$OMPI_CXX"
git -C "$SOURCE" log -1 --format='%h %s'
md5sum "$MESH"
nvidia-smi --query-gpu=name,memory.total --format=csv

cmake -S "$SOURCE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -Ddeal.II_DIR="$DX_DEALII/lib/cmake/deal.II" \
  -DPORTABLE_MULTIGRID_BENCHMARKS=OFF > /dev/null || exit 1
make -C "$BUILD" -j 4 source.newton_elasticity || exit 1

PROGRAM=$BUILD/source/newton_elasticity/program
echo "sm_80 cubins in the driver: $(cuobjdump --list-elf "$PROGRAM" | grep -c sm_80)"
mkdir -p "$OUT"

if [ -n "$TESTS" ]; then
  echo
  echo "=============== tests"
  ctest --test-dir "$BUILD" -R "$TESTS" -j 4 --output-on-failure
fi

# the arguments of a case at a degree, as in surfactant_alex.sbatch
COMMON="--mesh=$MESH --stretch=0.1,0,0 --material=ogden --macroscopic"
AMG_PARAM="smoother: params>chebyshev: degree=4"
arguments()
{
  local degree=$1 case=$2
  args=($degree 0 10 0 1e-8 0 $COMMON $OPTIONS "--amg-param=$AMG_PARAM")
  case $case in
    wiechert)
      args+=(--surface-tension=wiechert --time-step=0.1 --equilibration-time=0.5 --hold-steps=5) ;;
    cycle)
      args+=(--surface-tension=wiechert --time-step=0.1 --equilibration-time=1 --hold-steps=40
             --pressure-baseline=300 --pressure-amplitude=300 --pressure-period=4) ;;
  esac
}

# 1. GPU time per kernel
if [ -n "$NSYS_DEGREES" ]; then
  if command -v nsys > /dev/null; then
    nsys --version
    for degree in $NSYS_DEGREES; do
      rep=$OUT/nsys_wiechert_p$degree
      arguments $degree wiechert
      echo
      echo "=============== nsys: wiechert degree $degree"
      timeout $RUN_TIMEOUT nsys profile --trace=cuda --force-overwrite=true -o $rep \
        $PROGRAM "${args[@]}"
      if [ -f $rep.nsys-rep ]; then
        nsys stats --report cuda_gpu_kern_sum --format csv --output $rep $rep.nsys-rep > /dev/null
        csv=$(ls $rep*cuda_gpu_kern_sum*.csv 2>/dev/null | head -1)
        if [ -n "$csv" ]; then
          echo "kernels by total GPU time (top 25; full names in $csv):"
          python3 - "$csv" <<'EOF'
import csv, re, sys
rows = list(csv.DictReader(open(sys.argv[1])))
rows.sort(key=lambda r: -float(r["Total Time (ns)"]))
total = sum(float(r["Total Time (ns)"]) for r in rows)
def label(name):
    kind = re.search(r"Parallel(For|Reduce|Scan)", name)
    kind = kind.group(1) + " " if kind else ""
    # extended lambda: the enclosing function
    m = re.search(r"__nv_dl_tag<[^&]*&", name)
    if m:
        depth, end = 0, m.end()
        while end < len(name) and (depth > 0 or name[end] != ","):
            depth += {"<": 1, ">": -1}.get(name[end], 0)
            end += 1
        function = re.sub(r"<[^<>]*>", "", name[m.end():end])
        return kind + "lambda in " + "::".join(function.split("::")[-2:])[:60]
    # Kokkos launch: the functor is the first argument of ParallelFor/Reduce/Scan
    name = name.replace("CombinedFunctorReducer<", "")
    m = re.search(r"Parallel(?:For|Reduce|Scan)<\s*([^<,]+)", name)
    s = (m.group(1) if m else name).split("::")[-1]
    return kind + s[:70]
print(f"  {'kernel':78s} {'%':>6s} {'total ms':>10s} {'calls':>7s} {'avg us':>9s}")
for r in rows[:25]:
    t = float(r["Total Time (ns)"])
    print(f"  {label(r['Name']):78s} {100 * t / total:6.1f} {t / 1e6:10.1f} "
          f"{int(r['Instances']):7d} {float(r['Avg (ns)']) / 1e3:9.1f}")
print(f"  {'all kernels':78s} {100.0:6.1f} {total / 1e6:10.1f}")
EOF
        else
          echo "no kernel summary csv for $rep"
        fi
        # launch shapes of the surface tension kernels
        nsys stats --report cuda_gpu_trace --format csv --output $rep $rep.nsys-rep > /dev/null
        csv=$(ls $rep*cuda_gpu_trace*.csv 2>/dev/null | head -1)
        if [ -n "$csv" ]; then
          python3 - "$csv" <<'EOF'
import collections, csv, re, sys
shapes = collections.Counter()
for r in csv.DictReader(open(sys.argv[1])):
    m = re.search(r"(SurfaceTension\w*Kernel|NormalLoadKernel)", r.get("Name", ""))
    if m:
        shapes[(m.group(1), r["GrdX"], r["BlkX"], r["BlkY"], r.get("Reg/Trd", "?"))] += 1
for (kernel, grid, bx, by, regs), n in sorted(shapes.items()):
    print(f"  {kernel:32s} grid {grid:>6s}  block {bx:>3s} x {by:>3s}  registers {regs:>4s}  launches {n}")
EOF
          rm -f "$csv"
        fi
      else
        echo "no report $rep.nsys-rep"
      fi
    done
  else
    echo "nsys not found, no per-kernel times"
  fi
fi

# 2. Chebyshev degree of the smoother
summary=""
for degree in $AB_DEGREES; do
  for case in $AB_CASES; do
    for k in $SMOOTHING_DEGREES; do
      name="$case degree $degree smoothing $k"
      arguments $degree $case
      log=$OUT/ab_${case}_p${degree}_k$k.log
      echo
      echo "=============== $name"
      timeout $RUN_TIMEOUT $PROGRAM "${args[@]}" --smoothing-degree=$k | tee $log
      status=${PIPESTATUS[0]}
      summary="$summary\n$name: exit $status\n$(grep -E '^max \|u\||^time:' $log | sed 's/^/  /')"
    done
  done
done

echo
echo "=============== summary of the Chebyshev degrees"
echo -e "$summary"
