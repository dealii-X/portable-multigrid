#!/usr/bin/env python3
"""The Newton drivers against ExaDG's results on the alveolar meshes.

  compare_exadg.py REFERENCE RUNS [--loads 1]

REFERENCE: results/symmetric of dealii-X-Lung-Meshes.zip, extracted.
RUNS/<case>: run.log, the output of newton_elasticity or newton_elasticity_tet
with --macroscopic, and solution.pvd with the .vtu files; <case> as in CASES,
e.g. tet-ogden-p2. Per case at the given load factors: relative
difference of the averaged stress (diagonal of P) and of the solid volume, and
of u node by node, relative to max |u| of ExaDG, maximum and root mean square
over the nodes. ExaDG's .vtu files are in single precision (1e-7). Needs numpy,
scipy and vtk.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

CASES = {
    f"{mesh}-{material}-p{p}": (
        f"{'tet/' if mesh == 'tet' else ''}{material}/volumetric_p{p}",
        f"s0_{material}_volumetric_symmetry_{'tet_' if mesh == 'tet' else ''}p{p}",
    )
    for mesh in ("hex", "tet")
    for material in ("svk", "ogden")
    for p in (1, 2)
}


def reference_table(directory, name):
    """load -> (diagonal of P, current solid volume, load step)"""
    data = np.loadtxt(os.path.join(directory, name + "_macroscopic_quantities.txt"))
    return {round(r[0], 8): (r[[11, 15, 19]], r[21], step) for step, r in enumerate(data)}


def run_table(log):
    result = {}
    for line in open(log):
        if "macroscopic: load" in line:
            w = line.split()
            P = np.array(w[w.index("P") + 1 : w.index("P") + 10], float)
            result[round(float(w[w.index("load") + 1]), 8)] = (P[[0, 4, 8]], float(w[-1]))
    return result


def run_step(run, load):
    """the number of the solution_<step> files of a load, from solution.pvd"""
    for t, step in re.findall(r'timestep="([^"]+)".*file="solution_(\d+)', open(os.path.join(run, "solution.pvd")).read()):
        if abs(float(t) - load) < 1e-8:
            return step
    return None


def read_field(files, name):
    """nodes and values of the pieces, sorted by position, without duplicates"""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    points, values = [], []
    for f in files:
        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(f)
        reader.Update()
        grid = reader.GetOutput()
        points.append(vtk_to_numpy(grid.GetPoints().GetData()).astype(float))
        values.append(vtk_to_numpy(grid.GetPointData().GetArray(name)).astype(float))
    points, values = np.concatenate(points), np.concatenate(values)
    # vertices copied per cell, equal up to the precision of the files
    _, index = np.unique(np.round(points, 6), axis=0, return_index=True)
    return points[index], values[index]


def compare_fields(reference_files, run_files):
    from scipy.spatial import cKDTree

    x_ref, u_ref = read_field(reference_files, "displacement")
    x_run, u_run = read_field(run_files, "u")
    distance, index = cKDTree(x_run).query(x_ref)
    if distance.max() > 1e-5:
        return f"nodes differ, distance {distance.max():.1e}"
    difference = np.linalg.norm(u_run[index] - u_ref, axis=1)
    scale = np.linalg.norm(u_ref, axis=1).max()
    return (
        f"u: max {difference.max() / scale:.1e}  rms {np.sqrt(np.mean(difference**2)) / scale:.1e}"
        f"  ({len(x_ref)} nodes, max |u| {scale:.6f})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("runs")
    parser.add_argument("--loads", default="1")
    args = parser.parse_args()

    n_found = 0
    for case, (directory, name) in CASES.items():
        run = os.path.join(args.runs, case)
        log = os.path.join(run, "run.log")
        if not os.path.exists(log):
            print(f"{case}: no {log}")
            continue
        n_found += 1
        directory = os.path.join(args.reference, directory)
        reference, result = reference_table(directory, name), run_table(log)
        text = open(log).read()
        print(case)
        for key in (r"max \|u\| = .*iterations \d+", r"time: total.*", r"peak GPU memory.*"):
            for match in re.findall(key, text)[:1]:
                print("    " + match)
        for load in (round(float(t), 8) for t in args.loads.split(",")):
            if load not in reference or load not in result:
                print(f"    load {load:g}: not in both results")
                continue
            (P_ref, volume_ref, step), (P, volume) = reference[load], result[load]
            print(
                f"    load {load:g}: P {np.abs(P / P_ref - 1).max():.1e}"
                f"  solid volume {abs(volume / volume_ref - 1):.1e}"
            )
            run_files = glob.glob(os.path.join(run, f"solution_{run_step(run, load)}.*.vtu"))
            reference_files = glob.glob(os.path.join(directory, "vtu", f"{name}_{step:04d}.*.vtu"))
            if run_files and reference_files:
                print("    " + compare_fields(reference_files, run_files))
            else:
                print(f"    no files of u ({len(run_files)} ours, {len(reference_files)} ExaDG)")
    return 0 if n_found else 1


if __name__ == "__main__":
    sys.exit(main())
