#!/bin/bash
#SBATCH --job-name=hybrid
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=288
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=hybrid-jupiter-%j.out

# Hybrid CPU-GPU multigrid on the 4 GPUs (GH200) of each JUPITER node, against
# the GPU-only poisson_cube_bk3 of the same commit: scripts/hybrid_lumi.sbatch
# for JUPITER. K ranks per GPU, on the 72 cores of the Grace next to it.
#   bk3       GPU-only, 1 rank per GPU
#   one<N>    the same, mesh levels of fewer than N cells on one GPU
#   k<K>      hybrid program, one pass per pair of thresholds. Threshold 0 = all
#             levels on the GPUs: shows what K ranks per GPU cost without hybrid
#   bk3g<G>, k<K>g<G>    bk3 and the hybrid where a GPU owns at least G cells of
#             a level or none (16 in the runs above)
# SOLVER=dg: FE_DGQ level on top; bk3 is then poisson_cube_bk3_dg, without the
# runs one<N>, and bk3g<G>o, k<K>g<G>o are bk3g<G>, k<K>g<G> with overlap of
# exchange and computation (hybrid: on the GPU levels).
# Doubling mesh, 5 + 5 smoothing, float V-cycle. At the end a table of cg_time,
# best of REPS repetitions. Several nodes, with the same sizes per GPU:
#   sbatch --nodes=2 scripts/hybrid_jupiter_compare.sbatch
#
#   SRC=$SLURM_SUBMIT_DIR  COMMIT=HEAD    clone and commit
#   BUILD_ROOT=/e/scratch/dealii-x/ivan/builds
#   TEST_DIR=$BUILD_ROOT/hybrid-jupiter-<job>    sources, builds, logs; has to be new
#   DEAL_II_DIR=/e/project1/dealii-x/ivan/sw/dealii/dealii-neon
#   SOLVER=q    q: FE_Q; dg: FE_DGQ, sizes are those of the FE_Q level below
#   OVERLAP_DOFS=1000000    dg: levels with this many DoFs per rank overlap
#   DEGREE=4  N_SMOOTH=5
#   MIN_PER_GPU=30000  MAX_PER_GPU=18000000    DoFs
#   REPS=2
#   SINGLE_RANK_CELLS="40000 300000"    N of the runs one<N>; " ": none
#   GRANULARITY=16384    G of the runs bk3g<G> and k<K>g<G>; " ": none
#   K_LIST=18    K has to divide the 72 cores
#   SWITCH_DOFS="0,2000,8000"  CPU_ONLY_DOFS=0    (one for all or a list)
#     DoFs per rank, for K > 1. K = 1 runs with 0 only. Job 3237807 (K=18):
#     8000 puts a level of 275k DoFs on the CPUs, where it is no faster
#   TOP_PER_GPU=136000000    sizes above MAX_PER_GPU up to this,
#     once, with bk3, one<N> for the last N, the last G and the hybrid with
#     TOP_SWITCH=2000. 0: none
#   FULL_PER_GPU=270000000    the size above TOP_PER_GPU up to this (the full
#     GPU), each in a run of its own: after smaller sizes in the same run the
#     hybrid does not fit it. 0: none
#     The runs of both may run out of memory, which is not a failure of the job.
#     dg: default 0. 1.95 times as many DoFs on the DG level, and the size
#     above TOP_PER_GPU does not fit (job 3239336)
#   CPU_RANK_UCX_TLS=^cuda    UCX_TLS of the ranks without a GPU level (shorter
#     start-up, job of 2026-11); "": as the GPU ranks
#   RUN_TIMEOUT=2400   seconds per program run

SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-HEAD}
BUILD_ROOT=${BUILD_ROOT:-/e/scratch/dealii-x/ivan/builds}
TEST_DIR=${TEST_DIR:-$BUILD_ROOT/hybrid-jupiter-$SLURM_JOB_ID}
SOLVER=${SOLVER:-q}
OVERLAP_DOFS=${OVERLAP_DOFS:-1000000}
DEGREE=${DEGREE:-4}
N_SMOOTH=${N_SMOOTH:-5}
MIN_PER_GPU=${MIN_PER_GPU:-30000}
MAX_PER_GPU=${MAX_PER_GPU:-18000000}
REPS=${REPS:-2}
SINGLE_RANK_CELLS=${SINGLE_RANK_CELLS:-"40000 300000"}
GRANULARITY=${GRANULARITY:-16384}
K_LIST=${K_LIST:-18}
SWITCH_DOFS=${SWITCH_DOFS:-"0,2000,8000"}
CPU_ONLY_DOFS=${CPU_ONLY_DOFS:-0}
TOP_SWITCH=${TOP_SWITCH:-2000}
if [ "$SOLVER" = dg ]; then
  SINGLE_RANK_CELLS=" "
  HYBRID_OPTIONS="--dg"
  FULL_PER_GPU=${FULL_PER_GPU:-0}
else
  [ "$SOLVER" = q ] || { echo "SOLVER=$SOLVER: q or dg"; exit 1; }
  HYBRID_OPTIONS=""
fi
TOP_PER_GPU=${TOP_PER_GPU:-136000000}
FULL_PER_GPU=${FULL_PER_GPU:-270000000}
export CPU_RANK_UCX_TLS=${CPU_RANK_UCX_TLS-^cuda}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}

if [ -z "$ENV" ]; then
  source "$SRC/scripts/jupiter/env.sh" "${DEAL_II_DIR:-/e/project1/dealii-x/ivan/sw/dealii/dealii-neon}"
  # mpicxx has to call the nvcc_wrapper of the Kokkos deal.II was built with
  export OMPI_CXX=$(dirname "$kokkos_lib")/bin/nvcc_wrapper
  [ -x "$OMPI_CXX" ] || { echo "no nvcc_wrapper at $OMPI_CXX"; exit 1; }
else
  source "$ENV" # test of the script on another machine
fi
export NVCOMPILER_OMP_DISABLE_WARNINGS=true
# with 32 or more ranks per node UCX sends GPU messages through host memory
export UCX_NUM_PPN=4

NODES=${SLURM_JOB_NUM_NODES:-1}
GPUS=$((4 * NODES))
MIN=$((MIN_PER_GPU * GPUS))
MAX=$((MAX_PER_GPU * GPUS))

# srun options for $1 ranks per GPU: block placement puts ranks j*k .. j*k+k-1
# of a node on the cores of Grace j
step() {
  echo "--mpi=pspmix --nodes=$NODES --ntasks=$((GPUS * $1)) --ntasks-per-node=$((4 * $1))" \
    "--cpus-per-task=$((72 / $1)) --distribution=block:block --cpu-bind=cores" \
    "--gpu-bind=none --mem-bind=local"
}

# runs "$2 ..." with $1 ranks per GPU, each on GPU j of its Grace j.
# --gpu-bind=closest gave the GPUs in turn to the ranks (job 3237458).
launch() {
  local k=$1; shift
  RANKS_PER_GPU=$k srun $(step $k) bash -c '
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$((SLURM_LOCALID / RANKS_PER_GPU))
    if [ -n "$CPU_RANK_UCX_TLS" ] && [ $((SLURM_LOCALID % RANKS_PER_GPU)) -ne 0 ]; then
      export UCX_TLS=$CPU_RANK_UCX_TLS
    fi
    exec "$@"' bash "$@"
}

echo "$(hostname)   $(date)"
echo "DEAL_II_DIR=$DEAL_II_DIR"
env | grep -E "^(UCX_|OMPI_CXX)"
# without it deal.II sends device data through host buffers
grep "DEAL_II_MPI_WITH_DEVICE_SUPPORT" "$DEAL_II_DIR/include/deal.II/base/config.h"
nvidia-smi --query-gpu=index,name,memory.total,compute_mode --format=csv,noheader

# the pinning, before the builds
for k in $K_LIST; do
  [ $((72 % k)) -eq 0 ] || { echo "K=$k does not divide 72"; exit 1; }
  echo "node 0, $k ranks per GPU: first and last rank of every GPU, with the NUMA"
  echo "nodes of the GPU and of the cores; every rank whose GPU is on another one:"
  placement=$(launch $k bash -c '
    cores=$(taskset -cp $$ | sed "s/.*: //")
    bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $CUDA_VISIBLE_DEVICES | tr A-Z a-z)
    gpu_numa=$(cat /sys/bus/pci/devices/${bus:4}/numa_node 2> /dev/null)
    core_numa=$(basename /sys/devices/system/cpu/cpu${cores%%[-,]*}/node* 2> /dev/null)
    line="rank $SLURM_LOCALID, GPU $CUDA_VISIBLE_DEVICES (NUMA ${gpu_numa:-?}), cores $cores ($core_numa), UCX_TLS=${UCX_TLS:--}"
    if [ -n "$gpu_numa" ] && [ "$gpu_numa" != -1 ] && [ "node$gpu_numa" != "$core_numa" ]; then
      echo "  WRONG GPU: node $SLURM_NODEID $line"
    elif [ "$SLURM_NODEID" = 0 ] && [ $(((SLURM_LOCALID + 1) % RANKS_PER_GPU)) -le 1 ]; then
      echo "  $line"
    fi'; echo "srun exit $?")
  echo "$placement" | grep -v "^srun exit" | sort -V
  wrong=$(echo "$placement" | grep -c "WRONG GPU")
  echo "$placement" | grep -q "^srun exit 0$" || { echo "srun with K=$k failed"; exit 1; }
  [ $wrong -eq 0 ] || { echo "$wrong ranks with a GPU on another NUMA node"; exit 1; }
done

[ ! -e "$TEST_DIR" ] || { echo "TEST_DIR=$TEST_DIR exists, choose a new one"; exit 1; }
mkdir -p "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
# the compute nodes have no git without a module
command -v git > /dev/null || module load git 2> /dev/null
if command -v git > /dev/null; then
  git -C "$SRC" log -1 --format="commit %H %s" "$COMMIT" -- || exit 1
  git -C "$SRC" archive "$COMMIT" | tar -x -C "$TEST_DIR/src"
  [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
else
  [ "$COMMIT" = HEAD ] || { echo "no git: only COMMIT=HEAD"; exit 1; }
  head=$(sed "s/^ref: //" "$SRC/.git/HEAD")
  echo "no git: files of $SRC as they are, HEAD $head $(cat "$SRC/.git/$head" 2> /dev/null)"
  tar -C "$SRC" --exclude=.git --exclude="*.out" -c . | tar -x -C "$TEST_DIR/src"
  [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
fi
echo "sources, builds and logs: $TEST_DIR"

# name, directory below performance_tests, options
build() {
  local name=$1 source=$2; shift 2
  (cmake -S "$TEST_DIR/src/performance_tests/$source" -B "$TEST_DIR/build-$name" \
     -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_CXX_COMPILER=${CXX_COMPILER:-mpicxx} \
     -DCMAKE_BUILD_TYPE=Release "$@" &&
     cmake --build "$TEST_DIR/build-$name") > "$TEST_DIR/build-$name.log" 2>&1
}
if [ "$SOLVER" = dg ]; then
  build bk3 poisson_cube_bk3_dg &
  BK3=$TEST_DIR/build-bk3/program
else
  build bk3 poisson_cube_multigrid -DMG_VARIANTS=poisson_cube_bk3 &
  BK3=$TEST_DIR/build-bk3/poisson_cube_bk3
fi
build hybrid poisson_cube_hybrid_gpu_cpu &
wait
HYBRID=$TEST_DIR/build-hybrid/program
for name in bk3 hybrid; do
  grep -nE "error:|undefined" "$TEST_DIR/build-$name.log" | head -n 30
done
[ -x "$BK3" ] && [ -x "$HYBRID" ] || { tail -n 30 "$TEST_DIR"/build-*.log; echo "FAILED: build"; exit 1; }
ldd "$HYBRID" | grep -E "deal_II|kokkoscore|libmpi"
echo "built   $(date)"

cd "$TEST_DIR/run" || exit 1
failed=0
# log name, ranks per GPU, program and arguments
run() {
  local name=$1 k=$2 status; shift 2
  echo; echo "=============== $name: $k rank(s) per GPU, ${*:2}   $(date)"
  export HYBRID_LAUNCH_EPOCH=$(date +%s.%N)
  launch $k timeout -k 20 $RUN_TIMEOUT "$@" > $name.log 2>&1
  status=$?
  grep -E "WARNING|Start-up" $name.log
  # without a working MPI the ranks are independent programs
  if [ $status -eq 0 ] && ! grep -qE "^Number of MPI ranks: +$((GPUS * k))$" $name.log; then
    echo "$name: not on $((GPUS * k)) ranks"
    status=1
  fi
  if [ $status -ne 0 ]; then
    echo "$name: exit $status"
    grep -iE "fault|alloc|error|exception|killed" $name.log | head -n 10
    tail -n 10 $name.log
    failed=$((failed + 1))
  fi
}

smoothing="$N_SMOOTH $N_SMOOTH d"
# GPU-only run: log name, "min max", granularity, overlap 0/1 (dg), options (q)
reference() {
  local name=$1 range=$2 g=$3 overlap=$4; shift 4
  if [ "$SOLVER" = dg ]; then
    run $name 1 "$BK3" $DEGREE $range $smoothing $g $overlap $OVERLAP_DOFS
  else
    run $name 1 "$BK3" $DEGREE $range $smoothing 0 --coarse-granularity $g "$@"
  fi
}
for ((rep = 1; rep <= REPS; ++rep)); do
  reference bk3_r$rep "$MIN $MAX" 16 0
  for n in $SINGLE_RANK_CELLS; do
    reference one${n}_r$rep "$MIN $MAX" 16 0 --single-rank-cells $n
  done
  for g in $GRANULARITY; do
    reference bk3g${g}_r$rep "$MIN $MAX" $g 0
    [ "$SOLVER" != dg ] || reference bk3g${g}o_r$rep "$MIN $MAX" $g 1
  done
  for k in $K_LIST; do
    if [ $k -eq 1 ]; then thresholds="0 0"; else thresholds="$SWITCH_DOFS $CPU_ONLY_DOFS"; fi
    run k${k}_r$rep $k "$HYBRID" $k $DEGREE $MIN $MAX $smoothing $thresholds $HYBRID_OPTIONS
    [ $rep -gt 1 ] || sed -n "/^Hybrid MPI layout/,/^$/p" k${k}_r$rep.log
    for g in $GRANULARITY; do
      run k${k}g${g}_r$rep $k "$HYBRID" $k $DEGREE $MIN $MAX $smoothing $thresholds \
        --gpu-granularity $g $HYBRID_OPTIONS
      [ "$SOLVER" != dg ] ||
        run k${k}g${g}o_r$rep $k "$HYBRID" $k $DEGREE $MIN $MAX $smoothing $thresholds \
          --gpu-granularity $g $HYBRID_OPTIONS --overlap $OVERLAP_DOFS
    done
  done
done

# the runs of the sizes "$2" = "min max", log names ending in $1
large() {
  local tag=$1 range=$2 n g k
  n=$(echo $SINGLE_RANK_CELLS | awk '{ print $NF }')
  g=$(echo $GRANULARITY | awk '{ print $NF }')
  reference bk3_$tag "$range" 16 0
  [ -z "$n" ] || reference one${n}_$tag "$range" 16 0 --single-rank-cells $n
  [ -z "$g" ] || reference bk3g${g}_$tag "$range" $g 0
  [ -z "$g" ] || [ "$SOLVER" != dg ] || reference bk3g${g}o_$tag "$range" $g 1
  for k in $K_LIST; do
    [ $k -eq 1 ] && continue
    run k${k}_$tag $k "$HYBRID" $k $DEGREE $range $smoothing $TOP_SWITCH 0 $HYBRID_OPTIONS
    [ -z "$g" ] ||
      run k${k}g${g}_$tag $k "$HYBRID" $k $DEGREE $range $smoothing $TOP_SWITCH 0 \
        --gpu-granularity $g $HYBRID_OPTIONS
    [ -z "$g" ] || [ "$SOLVER" != dg ] ||
      run k${k}g${g}o_$tag $k "$HYBRID" $k $DEGREE $range $smoothing $TOP_SWITCH 0 \
        --gpu-granularity $g $HYBRID_OPTIONS --overlap $OVERLAP_DOFS
  done
}
if [ $TOP_PER_GPU -gt $MAX_PER_GPU ]; then
  before=$failed
  large top "$((MAX + 1)) $((TOP_PER_GPU * GPUS))"
  [ $FULL_PER_GPU -le $TOP_PER_GPU ] ||
    large full "$((TOP_PER_GPU * GPUS + 1)) $((FULL_PER_GPU * GPUS))"
  [ $failed -eq $before ] || echo "largest sizes: $((failed - before)) run(s) stopped early"
  failed=$before
fi
python3 "$TEST_DIR/src/scripts/parse_hybrid.py" *.log > summary.csv || failed=$((failed + 1))

echo; echo "=============== cg_time in ms and bk3 / hybrid   $(date)"
echo "k<K>/<switch>/<cpu only>: thresholds in DoFs per rank; s = switch level, c = CPU-only cycle"
python3 - << 'EOF' || failed=$((failed + 1))
import csv, sys

# runs[dofs][name] = repetitions
runs, names = {}, []
for row in csv.DictReader(open("summary.csv")):
    name = row["file"].split(".")[0].rsplit("_", 1)[0]
    if row["kind"] != "bk3":
        name += "/%s/%s" % (row["switch_dofs_per_rank"], row["cpu_only_dofs_per_rank"])
    if name not in names:
        names.append(name)
    runs.setdefault(int(row["dofs"]), {}).setdefault(name, []).append(row)

names.sort(key=lambda n: n != "bk3")  # reference first
print("%11s %3s" % ("dofs", "its") + "".join("%22s" % n for n in names))
bad = 0
spread = dict.fromkeys(names, 0.)
for dofs, rows in sorted(runs.items()):
    ref = rows.get("bk3")
    line = "%11d %3s" % (dofs, ref[0]["its"] if ref else "-")
    for name in names:
        if name not in rows:
            line += "%22s" % "-"
            continue
        times = [1e3 * float(row["cg_min"]) for row in rows[name]]
        time = min(times)
        spread[name] = max(spread[name], max(times) / time - 1)
        text = "%.1f" % time
        if rows[name] is not ref:
            if ref:
                text += " %.2fx" % (min(1e3 * float(row["cg_min"]) for row in ref) / time)
            row = rows[name][0]
            if row["kind"] != "bk3":
                text += " c" if row["kind"] == "cpu_only" else " s%s" % row["switch_level"]
        its = {row["its"] for row in rows[name] + (ref or [])}
        if len(its) > 1:
            text += " its!"
            bad += 1
        line += "%22s" % text
    print(line)
print("%15s" % "max. spread" + "".join("%21.1f%%" % (100 * spread[n]) for n in names))
print("sizes: %d, columns: %d, different iteration counts: %d" % (len(runs), len(names), bad))
sys.exit(bad > 0 or not runs)
EOF

echo; echo "failed: $failed   $(date)"
[ $failed -eq 0 ]
