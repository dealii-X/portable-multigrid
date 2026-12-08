#!/bin/bash -l
#SBATCH --job-name=laplace-dg-vmult
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=laplace-dg-vmult-alex-%j.out

# Alex counterpart of laplace_dg_vmult_jupiter.sbatch: LaplaceOperatorDG::vmult()
# (hand-written kernels) against vmult_abstracted() (tensor-product
# primitives), performance_tests/laplace_dg_vmult, 3D, degree + 1 points per
# direction, one A100 (40 GB), double and float.
#
# 0. Build: if BIN does not exist, the driver is built here (compute node; the
#    login nodes throttle) and checked for sm_80 device code.
# 1. Timing ladder: doubling meshes from START_DOFS until a run fails (out of
#    memory) or MAX_DOFS; one size per program run, peak GPU memory sampled
#    every 0.5 s.
# 2. Nsight Systems pass at NSYS_DOFS per degree and number: GPU time per
#    kernel, old and abstracted side by side (skipped if nsys is not found).
#
#   DEGREES="1 2 3 4"  NUMBERS="d f"  START_DOFS=1e6  MAX_DOFS=1e9
#   REPS=20  RUN_TIMEOUT=1200  NSYS_DOFS=3.2e7 (empty: no nsys pass)
#   REPO=$HOME/codes/dealiiX-dg-abstracted
#   BIN=$REPO/build-laplace-dg-vmult-a100/program
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

REPO=${REPO:-$HOME/codes/dealiiX-dg-abstracted}
BIN=${BIN:-$REPO/build-laplace-dg-vmult-a100/program}
DEGREES=${DEGREES:-"1 2 3 4"}
NUMBERS=${NUMBERS:-"d f"}
START_DOFS=${START_DOFS:-1e6}
MAX_DOFS=${MAX_DOFS:-1e9}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
NSYS_DOFS=${NSYS_DOFS-3.2e7}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}
OUT=${OUT:-$PWD/laplace-dg-vmult-alex-${SLURM_JOB_ID:-local}}

source "$ENV"
hostname
git -C "$REPO" log --oneline -1

# 0. build
if [ ! -x "$BIN" ]; then
  echo "OMPI_CXX=$OMPI_CXX"
  if [ ! -x "$OMPI_CXX" ]; then
    echo "OMPI_CXX is not the nvcc_wrapper: no device code would be built" >&2
    exit 1
  fi
  build=$(dirname "$BIN")
  cmake -S "$REPO/performance_tests/laplace_dg_vmult" -B "$build" \
    -DDEAL_II_DIR=$DX_DEALII -DCMAKE_BUILD_TYPE=Release || exit 1
  cmake --build "$build" -j ${SLURM_CPUS_PER_TASK:-16} || exit 1
  obj=$(find "$build" -name 'program.cc.o' | head -1)
  if ! cuobjdump --list-elf "$obj" | grep -q sm_80; then
    echo "no sm_80 device code in $obj" >&2
    exit 1
  fi
  echo "built $BIN (sm_80 device code present)"
fi

ldd $BIN | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

mkdir -p "$OUT"
SAMPLES=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$SAMPLES" &
SAMPLER=$!

# 1. timing ladder
summary=""
for number in $NUMBERS; do
  for degree in $DEGREES; do
    dofs=$START_DOFS
    while python3 -c "import sys; sys.exit(0 if $dofs <= $MAX_DOFS else 1)"; do
      start_line=$(wc -l < "$SAMPLES")
      echo
      echo "=============== degree $degree, number $number, target $dofs DoFs"
      timeout $RUN_TIMEOUT $BIN $degree $dofs $REPS $number
      status=$?
      peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
      echo "peak GPU memory during the run: $peak MiB (of 40960)"
      summary="$summary\ndegree $degree number $number target $dofs: exit $status, peak $peak MiB"
      if [ $status -ne 0 ]; then
        echo "degree $degree, number $number: run failed or timed out at $dofs DoFs, next degree"
        break
      fi
      dofs=$(python3 -c "print(2 * $dofs)")
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary of the ladder"
echo -e "$summary"

# 2. GPU time per kernel
if [ -n "$NSYS_DOFS" ]; then
  if command -v nsys > /dev/null; then
    nsys --version
    for number in $NUMBERS; do
      for degree in $DEGREES; do
        rep=$OUT/nsys_p${degree}_${number}
        echo
        echo "=============== nsys: degree $degree, number $number, target $NSYS_DOFS DoFs"
        timeout $RUN_TIMEOUT nsys profile --trace=cuda --force-overwrite=true -o $rep \
          $BIN $degree $NSYS_DOFS $REPS $number
        if [ -f $rep.nsys-rep ]; then
          # one row per kernel: total time, instances, average, ..., name
          nsys stats --report cuda_gpu_kern_sum --format csv --output $rep $rep.nsys-rep > /dev/null
          csv=$(ls $rep*cuda_gpu_kern_sum*.csv 2>/dev/null | head -1)
          if [ -n "$csv" ]; then
            python3 - "$csv" <<'EOF'
import csv, re, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    name = r.get("Name", "")
    # both abstracted face kernels are compute_faces_abstracted<dim, nm, nq, Number, n_sides, ...>
    # nvcc may print the int arguments as (int)3
    i = r"\s*(?:\(int\))?"
    f = re.search(rf"compute_faces_abstracted<{i}\d+,{i}\d+,{i}\d+,\s*\w+,{i}(\d)", name)
    m = re.search(r"(compute_cell_abstracted|compute_cell|compute_inner_faces|compute_boundary_faces|distribute_face_to_global_abstracted|distribute_face_to_global)", name)
    kernel = ({"2": "compute_inner_faces_abstracted", "1": "compute_boundary_faces_abstracted"}[f.group(1)]
              if f else (m.group(1) if m else None))
    if kernel:
        print(f"  {kernel:36s} instances {r['Instances']:>5s}  avg {float(r['Avg (ns)']) / 1e3:10.1f} us  "
              f"median {float(r['Med (ns)']) / 1e3:10.1f} us")
EOF
          else
            echo "no kernel summary csv for $rep"
          fi
        else
          echo "no report $rep.nsys-rep"
        fi
      done
    done
  else
    echo "nsys not found, no per-kernel times"
  fi
fi
