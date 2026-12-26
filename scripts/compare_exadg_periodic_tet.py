#!/usr/bin/env python3
"""newton_elasticity_tet --periodic against ExaDG's runs without surface tension.

  compare_exadg_periodic_tet.py REFERENCE RUNS [--tolerance 1e-7]

REFERENCE: results of tkd_campaign, extracted.
RUNS: the logs of tet_exadg_periodic_alex.sbatch, <variant>@<load case>.log,
e.g. tet_p1_nu0.45@volumetric.log. Per case, at the deformation gradients that
both have: relative differences of the averaged stress (all nine components of
P, Frobenius norm) and of the solid volume. The pure shear runs go straight to
the end and share only this state with ExaDG. Fails if a run did not reach the
end of the load path or differs by more than the tolerance. Needs numpy.
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

INDICES = [i + j for i in "123" for j in "123"]


def reference_states(file):
    """F, P, solid volume relative to the undeformed one"""
    with open(file) as stream:
        return [
            (
                np.array([float(r["F_" + ij]) for ij in INDICES]),
                np.array([float(r["P_" + ij]) for ij in INDICES]),
                float(r["V_solid"]) / float(r["V_solid_ref"]),
            )
            for r in csv.DictReader(stream)
        ]


def run_states(log):
    states = []
    with open(log) as stream:
        for line in stream:
            if "macroscopic: load" in line:
                w = line.split()
                f, p = w.index("F") + 1, w.index("P") + 1
                states.append(
                    (
                        np.array(w[f : f + 9], float),
                        np.array(w[p : p + 9], float),
                        float(w[-1]) / float(w[-3]),
                    )
                )
    return states


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference")
    parser.add_argument("runs")
    parser.add_argument("--tolerance", type=float, default=1e-7)
    args = parser.parse_args()

    logs = sorted(glob.glob(os.path.join(args.runs, "*@*.log")))
    if not logs:
        sys.exit("no logs in " + args.runs)

    failed = 0
    print(f"{'case':32s} states   max dP  dP at the end   max dV")
    for log in logs:
        case = os.path.basename(log)[: -len(".log")]
        variant, load_case = case.split("@")
        degree = variant.split("_")[1]
        reference = reference_states(
            os.path.join(args.reference, variant, "data_stage01", f"s0{degree}_ogden_{load_case}.csv")
        )

        dP, dV, end = [], [], False
        for F, P, volume in run_states(log):
            for i, (F_ref, P_ref, volume_ref) in enumerate(reference):
                # F has 10 digits; not the stress-free state
                if np.linalg.norm(F - F_ref) < 1e-8 and i > 0:
                    dP.append(np.linalg.norm(P - P_ref) / np.linalg.norm(P_ref))
                    dV.append(abs(volume / volume_ref - 1.0))
                    end = i == len(reference) - 1

        ok = end and max(dP + dV) < args.tolerance
        failed += not ok
        if end:
            print(f"{case:32s} {len(dP):6d}  {max(dP):.1e}  {dP[-1]:13.1e}  {max(dV):.1e}  {'OK' if ok else 'FAILED'}")
        else:
            print(f"{case:32s} {len(dP):6d}  FAILED: did not reach the end of the load path")
    print(f"cases: {len(logs)}, failed: {failed}")
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
