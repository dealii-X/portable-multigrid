#!/bin/bash
#SBATCH --job-name=raviart-thomas-vmult
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --time=04:00:00
#SBATCH --output=raviart-thomas-vmult-%j.out

# Raviart-Thomas operator with SIPG face terms: the hand-written kernels of
# draft PR #37 (vendored in pr37_kernels.h) against vmult_abstracted() (the
# four kernels from the tensor-product primitives, launch bounds on the cell
# kernel): performance_tests/raviart_thomas_vmult, 3D, degree + 2 points per
# direction, one H100, double and float.
#
# 1. Timing ladder: doubling meshes from START_DOFS until a run fails (out of
#    memory) or MAX_DOFS; one size per program run, peak GPU memory sampled
#    every 2 s. Past the size where the 32-bit indices of the #37 kernels
#    overflow the program skips them and times vmult_abstracted() alone.
# 2. Nsight Systems pass at NSYS_DOFS per degree and number: GPU time per
#    kernel, #37 and abstracted side by side (skipped if nsys is not found).
#
#   DEGREES="1 2 3 4"  NUMBERS="d f"  START_DOFS=1e6  MAX_DOFS=2e9
#   REPS=20  RUN_TIMEOUT=1200  NSYS_DOFS=6.4e7 (empty: no nsys pass)
#   REPO=$HOME/codes/dealiiX-portable-multigrid  BIN=$REPO/build-raviart-thomas-vmult/program
#   BUILD=1: configure and build BIN's directory inside the job first
#
# Build (once, on a login node, or BUILD=1):
#   source scripts/jupiter/env.sh
#   cmake -S performance_tests/raviart_thomas_vmult -B build-raviart-thomas-vmult \
#     -DDEAL_II_DIR=$DEAL_II_DIR -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-raviart-thomas-vmult -j 16
# A run whose srun fails with a SLURM communication error ("Unable to confirm
# allocation", "Socket timed out") is retried up to 3 times, 60 s apart.

REPO=${REPO:-$HOME/codes/dealiiX-portable-multigrid}
BIN=${BIN:-$REPO/build-raviart-thomas-vmult/program}
DEGREES=${DEGREES:-"1 2 3 4"}
NUMBERS=${NUMBERS:-"d f"}
START_DOFS=${START_DOFS:-1e6}
MAX_DOFS=${MAX_DOFS:-2e9}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
NSYS_DOFS=${NSYS_DOFS-6.4e7}
OUT=${OUT:-$PWD/raviart-thomas-vmult-${SLURM_JOB_ID:-local}}

cd "$REPO"
source scripts/jupiter/env.sh "${DEAL_II_DIR:-$WORK/dealii/dealii-master}"

if [ "${BUILD:-0}" = 1 ]; then
  echo "=============== building $BIN"
  cmake -S performance_tests/raviart_thomas_vmult -B "$(dirname "$BIN")" \
    -DDEAL_II_DIR=$DEAL_II_DIR -DCMAKE_BUILD_TYPE=Release || exit 1
  cmake --build "$(dirname "$BIN")" -j ${SLURM_CPUS_PER_TASK:-16} || exit 1
fi

if [ ! -x "$BIN" ]; then
  echo "no executable $BIN, build performance_tests/raviart_thomas_vmult first" >&2
  exit 1
fi
ldd $BIN | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# no git on the compute nodes: read the commit from .git (clone, not worktree)
head=$(cat "$REPO/.git/HEAD" 2>/dev/null)
case $head in
  ref:*) ref=${head#ref: }
         echo "commit $(cat "$REPO/.git/$ref" 2>/dev/null || grep " $ref\$" "$REPO/.git/packed-refs" | cut -c1-40) ($ref)" ;;
  "")    echo "commit unknown ($REPO/.git is not a directory)" ;;
  *)     echo "commit $head (detached)" ;;
esac

SRUN="srun --mpi=pspmix --ntasks=1 --cpus-per-task=72 --cpu-bind=cores --gpu-bind=closest"

# srun with retries on SLURM communication errors; returns the program's status
run_srun() {
  local status
  for attempt in 1 2 3; do
    timeout $RUN_TIMEOUT $SRUN "$@" 2> "$ERRORS"
    status=$?
    cat "$ERRORS" >&2
    if [ $status -ne 0 ] && grep -q -e "Unable to confirm allocation" -e "Socket timed out" "$ERRORS"; then
      echo "SLURM communication error (attempt $attempt), retrying in 60 s"
      sleep 60
      continue
    fi
    break
  done
  return $status
}

mkdir -p "$OUT"
ERRORS=$(mktemp)
SAMPLES=$(mktemp)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > "$SAMPLES" &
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
      run_srun $BIN $degree $dofs $REPS $number
      status=$?
      peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk -F', ' '$2 > max { max = $2 } END { print max + 0 }')
      echo "peak GPU memory during the run: $peak MiB (of 97871)"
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
  module load Nsight-Systems 2>/dev/null || echo "no Nsight-Systems module, trying nsys from PATH"
  if command -v nsys > /dev/null; then
    nsys --version
    for number in $NUMBERS; do
      for degree in $DEGREES; do
        rep=$OUT/nsys_p${degree}_${number}
        echo
        echo "=============== nsys: degree $degree, number $number, target $NSYS_DOFS DoFs"
        run_srun nsys profile --trace=cuda --force-overwrite=true -o $rep \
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
    # nvcc may print the int arguments as (int)3
    i = r"\s*(?:\(int\))?"
    f = re.search(rf"compute_faces_abstracted<{i}\d+,{i}\d+,\s*\w+,{i}(\d)", name)
    m = re.search(r"(compute_cell_abstracted|distribute_face_to_global_abstracted|PR37::compute_cell|PR37::compute_inner_faces|PR37::compute_boundary_faces|PR37::distribute_face_to_global)", name)
    kernel = ({"2": "compute_inner_faces_abstracted", "1": "compute_boundary_faces_abstracted"}[f.group(1)]
              if f else (m.group(1).replace("PR37::", "pr37 ") if m else None))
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

rm -f "$ERRORS"
