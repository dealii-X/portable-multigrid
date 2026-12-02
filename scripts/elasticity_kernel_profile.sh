#!/bin/bash
# Nsight Compute profile of one batched kernel of
# performance_tests/elasticity_residual, in each of the builds BUILDS, with
# the full metric set: the two are then compared side by side
# (scripts/elasticity_kernel_profile_summary.py, also run at the end).
# Run on a GPU node after sourcing the environment of the machine:
#   scripts/elasticity_kernel_profile.sh
#
#   BUILDS="build-a100 build-a100-b"   the first one is the reference
#   DEGREE=4   MATERIAL=ogden5   DOFS=5.1e7   REPS=5
#   KERNEL=linearized   linearized (the tangent), residual_linearize,
#                       vmult_batched (the non-fused kernels) or benchmark
#                       (vmult_benchmark)
#   KERNEL_REGEX=       the kernel by its demangled name, in place of KERNEL
#   LAUNCH_SKIP=2  LAUNCH_COUNT=4   matching launches skipped / profiled
#   LAUNCH=        prefix of the program, e.g. "srun -n 1 --mpi=pspmix"
#   OUT=elasticity-kernel-profile

BUILDS=${BUILDS:-"build-a100 build-a100-b"}
DEGREE=${DEGREE:-4}
MATERIAL=${MATERIAL:-ogden5}
DOFS=${DOFS:-5.1e7}
REPS=${REPS:-5}
KERNEL=${KERNEL:-linearized}
LAUNCH_SKIP=${LAUNCH_SKIP:-2}
LAUNCH_COUNT=${LAUNCH_COUNT:-4}
OUT=${OUT:-elasticity-kernel-profile}

# the last template arguments of the local operator, as ncu prints them
# ("(bool)0" or "false"): fused, linearize
no="[^,>]*(0|false)"
yes="[^,>]*(1|true)"
case $KERNEL in
  linearized)         regex="LocalElasticityLinearizationOperator<.*FEEvaluation<[^>]*>, *$no, *$yes *>" ;;
  residual_linearize) regex="LocalElasticityLinearizationOperator<.*FEEvaluation<[^>]*>, *$no, *$no *>" ;;
  # the batched ApplyKernel closes right after its functor; deal.II's has one
  # more argument
  vmult_batched)      regex="LocalElasticityOperator<.*FEEvaluation<[^>]*>, *$no *> *>" ;;
  benchmark)          regex="LinearElasticityKernel" ;;
  *) echo "KERNEL must be linearized, residual_linearize, vmult_batched or benchmark"; exit 1 ;;
esac
regex=${KERNEL_REGEX:-$regex}

command -v ncu > /dev/null || module load Nsight-Compute 2> /dev/null ||
  { echo "no ncu in PATH and no Nsight-Compute module"; exit 1; }
ncu --version | tail -n 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "degree $DEGREE, $MATERIAL, $DOFS DoFs, kernel $KERNEL, regex: $regex"
echo "launches: skip $LAUNCH_SKIP, profile $LAUNCH_COUNT; reports: $OUT"

mkdir -p "$OUT"
for build in $BUILDS; do
  label=$(basename "$build")
  rep=$OUT/$label
  echo
  echo "=============== $build"
  $LAUNCH ncu --set full --kernel-name-base demangled -k "regex:$regex" \
    --launch-skip $LAUNCH_SKIP --launch-count $LAUNCH_COUNT -o "$rep" --force-overwrite \
    "$build/performance_tests/elasticity_residual/program" $DEGREE $DOFS $REPS 0 $MATERIAL
  if [ -f "$rep.ncu-rep" ]; then
    ncu --import "$rep.ncu-rep" --csv --page raw > "$rep.csv"
    echo "ncu csv: $rep.csv ($(wc -l < "$rep.csv") lines)"
  else
    echo "no report $rep.ncu-rep: no launch matched the regex? set KERNEL_REGEX"
  fi
done

echo
python3 "$(dirname "$0")/elasticity_kernel_profile_summary.py" "$OUT" $(for b in $BUILDS; do basename "$b"; done)
