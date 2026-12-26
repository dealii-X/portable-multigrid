#!/usr/bin/env python3
"""newton_elasticity_tet --periodic against ExaDG's runs of tkd_campaign.

  compare_exadg_periodic_tet.py REFERENCE RUNS [--tolerance 1e-7]

REFERENCE: results of tkd_campaign, extracted.
RUNS: the logs <variant>@<load case>.log of
  tet_exadg_periodic_alex.sbatch           without surface tension, e.g.
                                           tet_p1_nu0.45@volumetric.log
  tet_exadg_periodic_surface_alex.sbatch   constant surface tension, e.g.
                                           tet_p1_nu0.45@s1_volumetric.log
Per case: relative differences of the averaged stress (all nine components of
P, Frobenius norm), of the solid volume and, with surface tension, of the
alveolar area. Without surface tension at the deformation gradients that both
have; the pure shear runs go straight to the end and share only this state with
ExaDG. With surface tension at the same times. Fails if a run did not reach the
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
    """t, F, P, solid volume and alveolar area relative to the undeformed ones"""
    with open(file) as stream:
        return [
            (
                float(r["t"]),
                np.array([float(r["F_" + ij]) for ij in INDICES]),
                np.array([float(r["P_" + ij]) for ij in INDICES]),
                float(r["V_solid"]) / float(r["V_solid_ref"]),
                float(r["A"]) / float(r["A_ref"]),
            )
            for r in csv.DictReader(stream)
        ]


def run_states(log):
    """the same; t and the area are None without surface tension"""
    states, t = [], None
    with open(log) as stream:
        for line in stream:
            w = line.split()
            if line.startswith("load step ") and ", t = " in line:
                t = float(w[-1])
            if "macroscopic: load" in line:
                f, p, v = w.index("F") + 1, w.index("P") + 1, w.index("volume") + 1
                a = w.index("area") + 1 if "area" in w else None
                states.append(
                    (
                        t,
                        np.array(w[f : f + 9], float),
                        np.array(w[p : p + 9], float),
                        float(w[v + 2]) / float(w[v]),
                        float(w[a + 2]) / float(w[a]) if a else None,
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
    print(f"{'case':32s} states   max dP  dP at the end  max dV, dA")
    for log in logs:
        case = os.path.basename(log)[: -len(".log")]
        variant, load_case = case.split("@")
        degree = variant.split("_")[1]
        surface = load_case.startswith("s1_")
        name = f"s1{degree}_ogden_{load_case[3:]}" if surface else f"s0{degree}_ogden_{load_case}"
        reference = reference_states(
            os.path.join(args.reference, variant, "data_stage01", name + ".csv")
        )

        dP, dV, end = [], [], False
        for t, F, P, volume, area in run_states(log):
            for i, (t_ref, F_ref, P_ref, volume_ref, area_ref) in enumerate(reference):
                # F has 10 digits; not the stress-free state
                same = i > 0 and np.linalg.norm(F - F_ref) < 1e-8
                if surface:
                    same = same and abs(t - t_ref) < 1e-6
                if same:
                    dP.append(np.linalg.norm(P - P_ref) / np.linalg.norm(P_ref))
                    dV.append(abs(volume / volume_ref - 1.0))
                    if surface:
                        dV.append(abs(area / area_ref - 1.0))
                    end = i == len(reference) - 1

        ok = end and max(dP + dV) < args.tolerance
        failed += not ok
        if end:
            print(f"{case:32s} {len(dP):6d}  {max(dP):.1e}  {dP[-1]:13.1e}  {max(dV):10.1e}  {'OK' if ok else 'FAILED'}")
        else:
            print(f"{case:32s} {len(dP):6d}  FAILED: did not reach the end of the load path")
    print(f"cases: {len(logs)}, failed: {failed}")
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
