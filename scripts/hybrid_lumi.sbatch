#!/bin/bash -l
#SBATCH --job-name=hybrid
#SBATCH --account=project_465002929
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=hybrid-lumi-%j.out

# Hybrid CPU-GPU multigrid on the 8 GPUs (MI250X dies) of each LUMI-G node, against
# the GPU-only poisson_cube_bk3 of the same commit. K ranks per GPU, on the 7
# cores of the L3 domain next to it (the 8th core is reserved for the system).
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
#   sbatch --partition=standard-g --nodes=2 scripts/hybrid_lumi.sbatch
#
#   SRC=$SLURM_SUBMIT_DIR  COMMIT=HEAD    clone and commit
#   TEST_DIR=$DX_BUILD/hybrid-lumi-<job>    sources, builds, logs; has to be new
#   SOLVER=q    q: FE_Q; dg: FE_DGQ, sizes are those of the FE_Q level below
#   OVERLAP_DOFS=1000000    dg: levels with this many DoFs per rank overlap
#   DEGREE=4  N_SMOOTH=5
#   MIN_PER_GPU=30000  MAX_PER_GPU=18000000    DoFs
#   REPS=2
#   SINGLE_RANK_CELLS="40000 300000"    N of the runs one<N>; " ": none
#   GRANULARITY=16384    G of the runs bk3g<G> and k<K>g<G>; " ": none
#   K_LIST=7    8 * K has to divide the 56 cores
#   SWITCH_DOFS="0,8000,16000,32000"  CPU_ONLY_DOFS=0    (one for all or a list)
#     DoFs per rank, for K > 1. K = 1 runs with 0 only.
#     Job 24590438: K_LIST="1 7" SWITCH_DOFS="0,500,2000,8000,8000"
#     CPU_ONLY_DOFS="0,0,0,0,50000" REPS=1 SINGLE_RANK_CELLS=" " TOP_PER_GPU=0
#   TOP_PER_GPU=136000000 (dg: 68000000)    sizes above MAX_PER_GPU up to this, once, with bk3,
#     one<N> for the last N and the hybrid with TOP_SWITCH=8000; they may run
#     out of memory, which is not a failure of the job. 0: none
#   SELECT_GPU=kokkos    every rank sees all GPUs, Kokkos takes the one of the
#     block; rocr: a rank sees only that one
#   IPC_CACHE=1000    MPICH_GPU_IPC_CACHE_MAX_SIZE; with the default of 50 the
#     V-cycle on 8 GPUs is much slower and some runs end in a GPU memory fault
#   RUN_TIMEOUT=2400   seconds per program run
#   ENV=/project/project_465002929/ivan/lumi-build/env-lumi.sh

source "${ENV:-/project/project_465002929/ivan/lumi-build/env-lumi.sh}"
SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-HEAD}
TEST_DIR=${TEST_DIR:-$DX_BUILD/hybrid-lumi-$SLURM_JOB_ID}
SOLVER=${SOLVER:-q}
OVERLAP_DOFS=${OVERLAP_DOFS:-1000000}
DEGREE=${DEGREE:-4}
N_SMOOTH=${N_SMOOTH:-5}
MIN_PER_GPU=${MIN_PER_GPU:-30000}
MAX_PER_GPU=${MAX_PER_GPU:-18000000}
REPS=${REPS:-2}
SINGLE_RANK_CELLS=${SINGLE_RANK_CELLS:-"40000 300000"}
GRANULARITY=${GRANULARITY:-16384}
K_LIST=${K_LIST:-7}
SWITCH_DOFS=${SWITCH_DOFS:-"0,8000,16000,32000"}
CPU_ONLY_DOFS=${CPU_ONLY_DOFS:-0}
if [ "$SOLVER" = dg ]; then
  SINGLE_RANK_CELLS=" "
  TOP_PER_GPU=${TOP_PER_GPU:-68000000}
  HYBRID_OPTIONS="--dg"
else
  [ "$SOLVER" = q ] || { echo "SOLVER=$SOLVER: q or dg"; exit 1; }
  TOP_PER_GPU=${TOP_PER_GPU:-136000000}
  HYBRID_OPTIONS=""
fi
TOP_SWITCH=${TOP_SWITCH:-8000}
export SELECT_GPU=${SELECT_GPU:-kokkos}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}

export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_IPC_CACHE_MAX_SIZE=${IPC_CACHE:-1000}
# several nodes: each rank uses the network card at its GPU; the choice is in the logs
export MPICH_OFI_NIC_POLICY=${NIC_POLICY:-GPU}
export MPICH_OFI_NIC_VERBOSE=1
# else many early messages use up the card's match entries: abort on 4 nodes
export FI_CXI_RX_MATCH_MODE=${RX_MATCH_MODE:-hybrid}
export OMP_NUM_THREADS=1

NODES=${SLURM_JOB_NUM_NODES:-1}
GPUS=$((8 * NODES))
MIN=$((MIN_PER_GPU * GPUS))
MAX=$((MAX_PER_GPU * GPUS))

# first core of the L3 domain next to GPU 0..7
L3_CORES=(48 56 16 24 0 8 32 40)

# srun options for $1 ranks per GPU: ranks j*k .. j*k+k-1 of a node share the 7
# cores next to GPU j. A step only gets the cores that it asks for.
step() {
  local k=$1 per_rank=$((7 / $1)) masks="" gpu i
  for gpu in 0 1 2 3 4 5 6 7; do
    for ((i = 0; i < k; ++i)); do
      masks+=$(printf ",0x%x" $((((1 << per_rank) - 1) << (L3_CORES[gpu] + 1 + i * per_rank))))
    done
  done
  echo "--nodes=$NODES --ntasks=$((GPUS * k)) --ntasks-per-node=$((8 * k)) --cpus-per-task=$per_rank" \
    "--distribution=block --cpu-bind=mask_cpu:${masks#,}"
}

# runs "$2 ..." with $1 ranks per GPU, each on the GPU of its block. Without this
# Kokkos takes GPU (local rank % 8), which is wrong for K > 1.
launch() {
  local k=$1; shift
  RANKS_PER_GPU=$k srun $(step $k) bash -c '
    gpu=$((SLURM_LOCALID / RANKS_PER_GPU))
    if [ "$SELECT_GPU" = rocr ]; then
      export ROCR_VISIBLE_DEVICES=$gpu
    else
      export KOKKOS_VISIBLE_DEVICES=$gpu
    fi
    exec "$@"' bash "$@"
}

echo "$(hostname)   $(date)"
env | grep -E "^(MPICH_(GPU|OFI)|FI_CXI)"
# without it deal.II sends device data through host buffers
grep "DEAL_II_MPI_WITH_DEVICE_SUPPORT" "$DX_DEALII/include/deal.II/base/config.h"

# the pinning, before the builds
for k in $K_LIST; do
  [ $((56 % (8 * k))) -eq 0 ] || { echo "K=$k: 8 * K does not divide 56"; exit 1; }
  echo "cores of the ranks of node 0, $k per GPU:"
  launch $k bash -c '[ "$SLURM_NODEID" != 0 ] ||
    echo "  rank $SLURM_LOCALID, GPU ${KOKKOS_VISIBLE_DEVICES:-$ROCR_VISIBLE_DEVICES}: $(taskset -cp $$)"' |
    sort -V || exit 1
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "srun with K=$k failed"; exit 1; }
done

[ ! -e "$TEST_DIR" ] || { echo "TEST_DIR=$TEST_DIR exists, choose a new one"; exit 1; }
mkdir -p "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" log -1 --format="commit %H %s" "$COMMIT" -- || exit 1
git -C "$SRC" archive "$COMMIT" | tar -x -C "$TEST_DIR/src"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
echo "sources, builds and logs: $TEST_DIR"

# name, directory below performance_tests, options
build() {
  local name=$1 source=$2; shift 2
  (cmake -S "$TEST_DIR/src/performance_tests/$source" -B "$TEST_DIR/build-$name" \
     -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_CXX_COMPILER=${CXX_COMPILER:-CC} \
     -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="$DX_GTL" "$@" &&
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
ldd "$HYBRID" | grep -E "deal_II|kokkoscore|mpi|amdhip"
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

if [ $TOP_PER_GPU -gt $MAX_PER_GPU ]; then
  before=$failed
  range="$((MAX + 1)) $((TOP_PER_GPU * GPUS))"
  top="$DEGREE $range $smoothing"
  reference bk3_top "$range" 16 0
  n=$(echo $SINGLE_RANK_CELLS | awk '{ print $NF }')
  [ -z "$n" ] || reference one${n}_top "$range" 16 0 --single-rank-cells $n
  g=$(echo $GRANULARITY | awk '{ print $NF }')
  [ -z "$g" ] || reference bk3g${g}_top "$range" $g 0
  [ -z "$g" ] || [ "$SOLVER" != dg ] || reference bk3g${g}o_top "$range" $g 1
  for k in $K_LIST; do
    [ $k -eq 1 ] && continue
    run k${k}_top $k "$HYBRID" $k $top $TOP_SWITCH 0 $HYBRID_OPTIONS
    [ -z "$g" ] ||
      run k${k}g${g}_top $k "$HYBRID" $k $top $TOP_SWITCH 0 --gpu-granularity $g $HYBRID_OPTIONS
    [ -z "$g" ] || [ "$SOLVER" != dg ] ||
      run k${k}g${g}o_top $k "$HYBRID" $k $top $TOP_SWITCH 0 --gpu-granularity $g \
        $HYBRID_OPTIONS --overlap $OVERLAP_DOFS
  done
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
