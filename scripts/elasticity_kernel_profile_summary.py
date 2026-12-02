#!/usr/bin/env python3
"""Tabulate the Nsight Compute metrics of one kernel in several builds.

Usage: python3 elasticity_kernel_profile_summary.py <directory> [<label> ...]

The directory holds <label>.csv files written by elasticity_kernel_profile.sh
(`ncu --import <rep> --csv --page raw`, one row per profiled launch). The
median over the launches of every label is printed, with the ratio to the
first label. If a report holds launches of several kernels or grid sizes
(colors), the group with the longest median duration is taken.
"""

import csv
import statistics
import sys
from pathlib import Path

# metric names of this Nsight Compute version, shared with the transfer kernels
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "performance_tests" / "mg_transfer_comparison"))
from profile_summary import METRICS, to_float  # noqa: E402

DURATION = "gpu__time_duration.sum"
TIME_SCALE = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}


def read_longest_group(path):
    """Columns, units and the rows of the longest-running kernel group."""
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        rows = list(reader)
    if not header or "Kernel Name" not in header or DURATION not in header:
        return None
    col = {name: i for i, name in enumerate(header)}
    units = rows[0] if rows and to_float(rows[0][col[DURATION]]) is None else None
    data = rows[1:] if units else rows
    if not data:
        return None

    groups = {}
    for r in data:
        key = tuple(r[col[c]] for c in ("Kernel Name", "launch__grid_size", "launch__block_size") if c in col)
        groups.setdefault(key, []).append(r)

    def median_duration(rs):
        xs = [x for x in (to_float(r[col[DURATION]]) for r in rs) if x is not None]
        return statistics.median(xs) if xs else 0.0

    key = max(groups, key=lambda k: median_duration(groups[k]))
    return col, units, groups[key], key[0], len(groups)


def median_of(col, rows, metric):
    if metric not in col:
        return None
    xs = [x for x in (to_float(r[col[metric]]) for r in rows) if x is not None]
    return statistics.median(xs) if xs else None


def main(directory, labels):
    directory = Path(directory)
    if not labels:
        labels = sorted(p.stem for p in directory.glob("*.csv"))
    reports = {}
    for label in labels:
        path = directory / f"{label}.csv"
        report = read_longest_group(path) if path.exists() else None
        if report:
            reports[label] = report
        else:
            print(f"{label}: no usable {path}")
    if not reports:
        sys.exit(f"no reports in {directory}")

    for label, (_, _, rows, name, n_groups) in reports.items():
        more = f", {n_groups} kernel groups in the report" if n_groups > 1 else ""
        print(f"{label}: {len(rows)} launches{more}\n  {name[:400]}")

    labels = list(reports)
    reference = labels[0]
    width = max(22, max(len(label) for label in labels) + 2)
    print(f"\n{'metric':<32}" + "".join(f"{label:>{width}}" for label in labels) + "".join(f"{'ratio':>9}" for _ in labels[1:]))
    for metric, text in METRICS:
        values = {}
        for label, (col, units, rows, _, _) in reports.items():
            value = median_of(col, rows, metric)
            if value is not None and metric == DURATION and units:
                value *= TIME_SCALE.get(units[col[metric]], 1.0)
            values[label] = value
        if all(value is None for value in values.values()):
            continue
        line = f"{text:<32}" + "".join(
            f"{values[label]:>{width},.2f}" if values[label] is not None else f"{'-':>{width}}" for label in labels
        )
        for label in labels[1:]:
            line += (
                f"{values[label] / values[reference]:>9.3f}"
                if values[label] is not None and values[reference]
                else f"{'-':>9}"
            )
        print(line)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
