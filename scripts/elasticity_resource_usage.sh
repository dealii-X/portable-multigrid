#!/bin/bash
# Registers, stack and spill bytes of the elasticity_residual kernels, as nvcc
# reports them with --resource-usage, for the materials MATERIALS at the
# degrees DEGREES: a build of its own (BUILD), the compiler output in
# BUILD/resource-usage.log, here the kernels whose name contains FILTER.
# Run in the repository after sourcing the environment of the machine:
#   source scripts/jupiter/env.sh
#   scripts/elasticity_resource_usage.sh
#
#   MATERIALS="ogden2;ogden3"   DEGREES=2   BUILD=build-resource-usage
#   FILTER=LocalElasticityLinearizationOperator
#   EXTRA_FLAGS=   further compiler flags (with a BUILD of its own)

MATERIALS=${MATERIALS:-"ogden2;ogden3"}
DEGREES=${DEGREES:-${DEGREE:-2}}
BUILD=${BUILD:-build-resource-usage}
FILTER=${FILTER:-LocalElasticityLinearizationOperator}
LOG=$BUILD/resource-usage.log

cmake -S . -B "$BUILD" -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DPORTABLE_MULTIGRID_DRIVERS=OFF -DCMAKE_CXX_FLAGS="--resource-usage $EXTRA_FLAGS" \
  -DELASTICITY_RESIDUAL_MATERIALS="$MATERIALS" -DELASTICITY_RESIDUAL_DEGREES="$DEGREES" \
  > "$BUILD.configure.log" 2>&1 || { echo "configure failed, see $BUILD.configure.log"; exit 1; }

# one job: the report of a kernel stays in one piece
cmake --build "$BUILD" --target performance_tests.elasticity_residual -j 1 > "$LOG" 2>&1
echo "build exit $?, $(grep -c 'Compiling entry function' "$LOG") kernels in $LOG"

# per kernel: what its mangled name says, then ptxas' lines.
# OgdenLinearizationE<n>: n = level - 1; FEEvaluationILi<dim>ELi<degree>E...;
# the two Lb<0|1>E after it: fused, linearize; launch: how Kokkos passes the
# functor (local = kernel argument, constant = constant buffer, global)
python3 - "$LOG" "$FILTER" <<'EOF'
import re
import sys

log, name_filter = sys.argv[1], sys.argv[2]
report = 0
for line in open(log, errors="replace"):
    entry = re.search(r"Compiling entry function '([^']*)'", line)
    if entry:
        name = entry.group(1)
        report = 0
        if name_filter not in name:
            continue
        fields = []
        match = re.search(r"FEEvaluationILi\d+ELi(\d+)E(?:Li\d+E)+[df]EELb([01])ELb([01])E", name)
        if match:
            fields += ["degree " + match.group(1), "fused " + match.group(2), "linearize " + match.group(3)]
        match = re.search(r"OgdenLinearizationE(\d)", name)
        if match:
            fields.append("Ogden level " + str(int(match.group(1)) + 1))
        if "RecomputedLinearization" in name:
            fields.append("nothing stored")
        match = re.search(r"launch_(local|constant|global)_memory", name)
        if match:
            fields.append("launch " + match.group(1))
        print("kernel: " + ", ".join(fields))
        report = 3
    elif report > 0:
        if "Function properties" not in line:
            print("  " + " ".join(line.split()))
        report -= 1
EOF
